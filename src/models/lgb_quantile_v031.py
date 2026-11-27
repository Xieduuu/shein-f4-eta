"""F4 v0.3.1：仅保留基础与路线特征，训练后复用两类校准器。"""

from __future__ import annotations

import gc
import sys
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from configs.paths import OOF_DIR, OUTPUT_DIR
from src.calibration import quantile_opt_v2 as fine
from src.calibration.quantile_opt import BASELINE, BASELINE_OOF, Targets
from src.calibration.weight_aware_opt import ConstrainedDrift, calibrate_cache, transfer_history
from src.cv import get_rolling_folds
from src.features.dynamic_features import build_route_only_features
from src.models.lgb_baseline import CARRIER, SCORE_COLUMNS, numpy_column, print_peak_memory, print_table
from src.models.lgb_quantile import CALIB_CACHE as V02_CALIB, VAL_CACHE as V02_VAL, run as train_and_cache
from src.models.lgb_quantile_v03 import (
    CALIB_CACHE as V03_CALIB, calibrate_fold, historical_scores, importance,
)

CALIB_CACHE = OOF_DIR / "lgb_q_v031_calib.parquet"
VAL_CACHE = OOF_DIR / "lgb_q_v031_val.parquet"
SUMMARY = OUTPUT_DIR / "v031_summary.txt"
STANDARD = ("v0.3.1a", "v0.3.1b", "v0.3.1c-q25", "v0.3.1d-q25")
SAFE = ConstrainedDrift(.016, Targets(.905, .028))
WEIGHTED = {.012: "s012", .016: "s016", .020: "s020", SAFE: "safe"}
LEGACY = (BASELINE, "v0.2b", "v0.2c-q25", "v0.2d-q25", "v0.3c-q25")
DIAG_HEADERS = ("fold", CARRIER, "count", "mean_y", "mean_T", "mean_diff",
                "准时率", "严重超时率", "pen_ontime", "pen_severe")


class Tee:
    """将 Python 结果及评估日志同步写到终端与报告。"""

    def __init__(self, terminal, report):
        self.terminal, self.report = terminal, report

    def write(self, text):
        self.terminal.write(text)
        self.report.write(text)
        self.flush()
        return len(text)

    def flush(self):
        self.terminal.flush()
        self.report.flush()


def print_rmse(fold):
    """三个版本用同一批已签收标签和缓存原始报价重算 RMSE。"""
    scope = [("fold", "=", fold.number)]
    sets = (("v0.2", V02_CALIB), ("v0.3", V03_CALIB), ("v0.3.1", CALIB_CACHE))
    rows = []
    reference = None
    for name, path in sets:
        table = pq.read_table(path, filters=scope, columns=["pkg_no", "y_obs", "pred_mean", "is_censored"],
                              use_threads=False)
        if reference is None:
            reference = table["pkg_no"]
        assert reference.equals(table["pkg_no"])
        signed = ~numpy_column(table, "is_censored")
        y = numpy_column(table, "y_obs")[signed]
        raw = numpy_column(table, "pred_mean")[signed]
        assert np.isfinite(y).all()
        rows.append((name, f"{len(y):,}", f"{np.sqrt(np.mean((y - raw) ** 2)):.6f}"))
    print(f"\n### Fold {fold.number} 已签收校准集均值 RMSE（小时）\n")
    print_table(("特征版本", "有效标签行数", "缓存报价 RMSE"), rows)


def weighted_quotes(fold, expected_ids):
    predictions = {}
    reference = None
    for prefix, calib, val in (("v0.2e", V02_CALIB, V02_VAL),
                               ("v0.3.1e", CALIB_CACHE, VAL_CACHE)):
        print(f"\n### Fold {fold.number} {prefix} 单量加权与 safe 对照", flush=True)
        modes = {.25: {scenario: f"{prefix}-{label}" for scenario, label in WEIGHTED.items()}}
        observed, ids, quotes = calibrate_cache(fold, calib, val, modes)
        assert ids["pkg_no"].equals(expected_ids)
        if reference is None:
            reference = observed
        else:
            assert reference.equals(observed), "加权对照的校准样本、服务商及补全值须一致"
        predictions.update(quotes)
        gc.collect()
    return predictions


def print_diagnostics(name, results):
    print(f"\n## {name} 两折逐服务商验证诊断\n")
    if name == "v0.2c-q25":
        # 该方案已在既有报告中用同一验证集评分，直接保留原服务商诊断精度。
        block = fine.PREVIOUS_REPORT.read_text(encoding="utf-8").split(
            "## v0.2c-q25 两折逐服务商诊断", 1,
        )[1]
        rows = [l for l in block.splitlines() if l.startswith(("| 1 | LSP_", "| 2 | LSP_"))]
        assert len(rows) == 16
        print_table(DIAG_HEADERS, ([x.strip() for x in row.strip("|").split("|")] for row in rows))
        return
    print_table(DIAG_HEADERS, (
        (fold, row.lgs_company_nm, f"{row.count:,}", f"{row.mean_y:.6f}", f"{row.mean_T:.6f}",
         f"{row.mean_diff:+.6f}", f"{row.ontime_rate:.6%}", f"{row.severe_rate:.6%}",
         f"{row.pen_ontime:.6f}", f"{row.pen_severe:.6f}")
        for fold, (_, diag) in enumerate(results, 1)
        for row in diag[name].itertuples(index=False)
    ))


def evaluate():
    t0 = perf_counter()
    if fine.FAST_STATS is not None:
        fine.set_num_threads(min(fine.config.NUMBA_NUM_THREADS, 8))
    prior, means = historical_scores()
    old_v03, means["v0.3c-q25"] = transfer_history()
    results = []
    for fold in get_rolling_folds():
        prior[fold.number]["v0.3c-q25"] = old_v03[fold.number]
        print_rmse(fold)
        results.append(calibrate_fold(fold, CALIB_CACHE, VAL_CACHE, prior[fold.number],
                                      methods=STANDARD, extra_quotes=weighted_quotes))
        gc.collect()

    weighted = tuple(f"{prefix}-{label}" for prefix in ("v0.2e", "v0.3.1e") for label in WEIGHTED.values())
    names = (*LEGACY, *STANDARD, *weighted)
    keys = SCORE_COLUMNS[:5]
    for name in (BASELINE, *STANDARD, *weighted):
        means[name] = {key: np.mean([score[name][key] for score, _ in results]) for key in keys}
    winner = min(names, key=lambda name: means[name]["A"])
    new = min((name for name in names if name.startswith("v0.3.1")), key=lambda name: means[name]["A"])
    print("\n## 两折总分横向比较（等权平均，越低越好）\n")
    print_table(("方案", "Fold 1 A", "Fold 2 A", *keys), (
        (name, *(f"{score[name]['A']:.6f}" for score, _ in results),
         *(f"{means[name][key]:.6f}" for key in keys)) for name in names
    ))
    print(f"\n全场平均 A 最低：{winner}。v0.3.1 内平均 A 最低：{new}。")
    for name in dict.fromkeys((winner, new)):
        print_diagnostics(name, results)
    print(f"\n校准与评分用时 {perf_counter()-t0:.1f} 秒。")


def work():
    t0 = perf_counter()
    print("# F4 v0.3.1 路线特征减法消融\n")
    print("模型输入为 25 列基础特征和 16 列五块交叉拟合路线特征，共 41 列。")
    print("两折沿用 v0.2 的早停、分位数训练和右删失补全。验证特征矩阵临时落盘并按批预测。")
    print("加权校准使用预设 0.012、0.016、0.020。safe 使用 0.016，"
          "每家服务商必须满足校准准时率 ≥90.5%、严重超时率 ≤2.8%。")
    print("全部参数仅使用 calib 拟合。三种先验与 safe 在 v0.2 缓存重复评估作控制变量对照。")
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OOF_DIR, prefix=".lgb_q_v031-") as tmp:
        temp = Path(tmp)
        calib, val = temp / CALIB_CACHE.name, temp / VAL_CACHE.name
        train_and_cache(calib, val, build_route_only_features, partial(importance, limit=20),
                        val_scratch=temp / "validation_features.parquet")
        calib.replace(CALIB_CACHE)
        val.replace(VAL_CACHE)
    evaluate()
    print()
    print_peak_memory()
    print(f"端到端用时 {perf_counter()-t0:.1f} 秒。")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    for path in (BASELINE_OOF, V02_CALIB, V02_VAL, V03_CALIB):
        if not path.is_file():
            raise FileNotFoundError(path)
    historical_scores()
    transfer_history()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT_DIR, prefix=".v031_summary-") as temp:
        stage = Path(temp) / SUMMARY.name
        with stage.open("w", encoding="utf-8") as report, redirect_stdout(Tee(sys.stdout, report)):
            work()
        stage.replace(SUMMARY)


if __name__ == "__main__":
    main()

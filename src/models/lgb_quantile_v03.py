"""F4 v0.3：动态特征消融、分位数训练、预测缓存及校准报告。"""

from __future__ import annotations

import gc
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from configs.paths import OOF_DIR, OUTPUT_DIR
from src.calibration.quantile_opt import (
    BASELINE, BASELINE_OOF, OfferGrid, Targets, fit_levels, fit_mean_shift,
    fit_multipliers, print_scores, q_matrix, quantile_quotes, rates,
)
from src.calibration.quantile_opt_v2 import (
    GRID_SIZE as FINE_GRID_SIZE, SUMMARY as V02D_REPORT, BoundarySearch, parse_previous,
)
from src.cv import get_rolling_folds
from src.features.dynamic_features import FEATURE_NAMES, build_dynamic_features
from src.metrics import compute_f4_score, per_lsp_diagnostics
from src.models.lgb_baseline import (
    CARRIER, SCORE_COLUMNS, TARGET, numpy_column, print_peak_memory, print_table, stream_run_log,
)
from src.models.lgb_quantile import CALIB_CACHE as V02_CALIB, Q_COLUMNS, run as train_and_cache

CALIB_CACHE = OOF_DIR / "lgb_q_v03_calib.parquet"
VAL_CACHE = OOF_DIR / "lgb_q_v03_val.parquet"
SUMMARY = OUTPUT_DIR / "v03_summary.txt"
NEW_METHODS = ("v0.3a", "v0.3b", "v0.3c-q25", "v0.3d-q25")
OLD_FINE = "v0.2d-q25"


def importance(model, fold, quantile, limit=25):
    names = model.feature_name()
    gain = model.feature_importance(importance_type="gain", iteration=model.best_iteration)
    total = float(gain.sum())
    top = np.argsort(-gain, kind="stable")[:limit]
    new_share = sum(value for name, value in zip(names, gain) if name in FEATURE_NAMES) / total
    print(f"\n### Fold {fold.number} {quantile} Top {limit} 特征增益（动态特征总增益占比 {new_share:.2%}）\n")
    print_table(("排名", "特征", "类型", "gain", "占总增益"), (
        (rank, names[i], "动态" if names[i] in FEATURE_NAMES else "基础",
         f"{gain[i]:.4f}", f"{gain[i]/total:.4%}") for rank, i in enumerate(top, 1)
    ))


def historical_scores():
    scores, _, _, averages = parse_previous()
    folds, summary = V02D_REPORT.read_text(encoding="utf-8").split("## 两折横向对比", 1)
    pieces = re.split(r"(?m)^## Fold ([12])(?=（|\s)", folds)
    for number, text in zip(pieces[1::2], pieces[2::2]):
        row = next(line for line in text.splitlines()
                   if line.startswith(f"| {OLD_FINE} |") and line.count("|") == 9)
        scores[int(number)][OLD_FINE] = dict(zip(SCORE_COLUMNS, map(float, row.strip("|").split("|")[1:])))
    row = next(line for line in summary.splitlines() if line.startswith(f"| {OLD_FINE} |"))
    averages[OLD_FINE] = dict(zip(SCORE_COLUMNS[:5], map(float, row.strip("|").split("|")[3:])))
    assert all(OLD_FINE in fold for fold in scores.values())
    return scores, averages


def calibrate_fold(fold, calib_path, val_path, prior, methods=NEW_METHODS, extra_quotes=None):
    scope = [("fold", "=", fold.number)]
    needed = [CARRIER, "pay_to_issue", "pred_mean", *Q_COLUMNS]
    calib = pq.read_table(calib_path, filters=scope,
                          columns=["pkg_no", "y_calib_imputed", *needed], use_threads=False)
    val = pq.read_table(val_path, filters=scope, columns=["pkg_no", *needed], use_threads=False)
    # 逐行比较标签，确保补全口径与 v0.2 完全一致。
    old = pq.read_table(V02_CALIB, filters=scope, columns=["pkg_no", "y_calib_imputed"], use_threads=False)
    assert old["pkg_no"].equals(calib["pkg_no"]) and old["y_calib_imputed"].equals(calib["y_calib_imputed"])
    del old
    c_group, v_group = (numpy_column(t, CARRIER) for t in (calib, val))
    c_mean, v_mean = (numpy_column(t, "pred_mean").astype(np.float64) for t in (calib, val))
    c_floor, v_floor = (numpy_column(t, "pay_to_issue") + np.float32(1) for t in (calib, val))
    c_q, v_q = q_matrix(calib), q_matrix(val)
    y_calib = numpy_column(calib, "y_calib_imputed")
    assert np.isfinite(y_calib).all()
    assert np.all(np.diff(c_q) >= 0) and np.all(np.diff(v_q) >= 0)
    assert np.all(c_q[:, 0] >= c_floor) and np.all(v_q[:, 0] >= v_floor)
    assert np.array_equal(np.unique(c_group), np.unique(v_group))
    a, b, c, d = methods
    quotes = {name: np.empty(len(val), dtype=np.float64) for name in methods}
    rows = []
    print(f"\n## Fold {fold.number} 校准与验证（calib {len(calib):,}，val {len(val):,}）", flush=True)
    for carrier in np.unique(c_group):
        ci, vi = c_group == carrier, v_group == carrier
        y = y_calib[ci]
        target = Targets.for_count(len(y))
        cq, vq, cf, vf = c_q[ci], v_q[vi], c_floor[ci], v_floor[vi]

        def record(name, params, calib_quote, val_quote, status):
            on, severe = rates(y, calib_quote)
            assert target.meets(on, severe) == (status == "达标")
            quotes[name][vi] = val_quote
            rows.append((carrier, name, f"{target.ontime:.4%}", f"{target.severe:.4%}",
                         ", ".join(f"{x:.6f}" for x in params), f"{on:.4%}", f"{severe:.4%}",
                         f"{calib_quote.mean(dtype=np.float64):.4f}", status))

        delta = fit_mean_shift(y, c_mean[ci], target)
        record(a, (delta,), np.maximum(c_mean[ci] + delta, cf),
               np.maximum(v_mean[vi] + delta, vf), "达标")
        levels, fitted, status = fit_levels(cq, cf, y, target)
        record(b, levels, fitted, quantile_quotes(vq, vf, *levels), status)
        for name, size in ((c, 40), (d, FINE_GRID_SIZE)):
            grid = OfferGrid(cq, cf, .25, grid_size=size)
            if size == 40:
                params, fitted, status = fit_multipliers(grid, y, target)
            else:
                search = BoundarySearch(grid, y, target)
                trial, fitted, _, _ = search.fit()
                params = (trial.lam, trial.mu)
                status = "达标" if trial.meets(target) else "搜索范围内未达标"
                del search
            del grid
            grid = OfferGrid(vq, vf, .25, grid_size=size)
            record(name, params, fitted, grid.select(*params), status)
            del grid
        gc.collect()

    print()
    print_table((CARRIER, "方案", "准时目标", "严重目标", "校准参数", "校准准时", "校准严重超时",
                 "校准均价（小时）", "状态"), rows)
    if extra_quotes is not None:
        del c_q, v_q, c_mean, v_mean, c_floor, v_floor, calib, y_calib
        val = val.select(["pkg_no"])
        quotes.update(extra_quotes(fold, val["pkg_no"]))
    # 参数全部拟合后才取外层验证标签。旧版分数沿用报告，两折 v0.1 由 OOF 复核。
    truth = pq.read_table(val_path, filters=scope, columns=["pkg_no", TARGET], use_threads=False)
    baseline = pq.read_table(BASELINE_OOF, filters=scope, columns=["pkg_no", TARGET, "pred_shift"],
                             use_threads=False)
    assert truth["pkg_no"].equals(val["pkg_no"]) and baseline["pkg_no"].equals(val["pkg_no"])
    assert truth[TARGET].equals(baseline[TARGET])
    actual = numpy_column(truth, TARGET)
    base_score = compute_f4_score(v_group, actual, numpy_column(baseline, "pred_shift"))
    assert all(abs(base_score[key] - prior[BASELINE][key]) <= 1e-6 for key in SCORE_COLUMNS)
    scores = {**prior, BASELINE: base_score}
    scores.update({name: compute_f4_score(v_group, actual, offer) for name, offer in quotes.items()})
    diagnostics = {name: per_lsp_diagnostics(v_group, actual, offer) for name, offer in quotes.items()}
    print("\n验证集总分\n")
    print_scores(scores)
    return scores, diagnostics


def evaluate(calib_path, val_path):
    start = perf_counter()
    from src.calibration import quantile_opt_v2

    if quantile_opt_v2.FAST_STATS is not None:
        quantile_opt_v2.set_num_threads(min(quantile_opt_v2.config.NUMBA_NUM_THREADS, 8))
    prior, means = historical_scores()
    results = []
    for fold in get_rolling_folds():
        results.append(calibrate_fold(fold, calib_path, val_path, prior[fold.number]))
        gc.collect()
    keys = SCORE_COLUMNS[:5]
    for method in (BASELINE, *NEW_METHODS):
        means[method] = {key: np.mean([scores[method][key] for scores, _ in results]) for key in keys}
    winner = min(NEW_METHODS, key=lambda name: means[name]["A"])
    print("\n## 两折横向对比（等权平均，越低越好）\n")
    print_table(("方案", "Fold 1 A", "Fold 2 A", *keys), (
        (name, *(f"{score[name]['A']:.6f}" for score, _ in results),
         *(f"{mean[key]:.6f}" for key in keys)) for name, mean in means.items()
    ))
    print(f"\nv0.3 中最低平均 A：{winner}。全部方案中最低平均 A：{min(means, key=lambda name: means[name]['A'])}。")
    print(f"\n## {winner} 验证集逐服务商诊断\n")
    print_table(("fold", CARRIER, "count", "mean_y", "mean_T", "mean_diff", "准时率",
                 "严重超时率", "pen_ontime", "pen_severe"), (
        (fold, row.lgs_company_nm, f"{row.count:,}", f"{row.mean_y:.6f}", f"{row.mean_T:.6f}",
         f"{row.mean_diff:+.6f}", f"{row.ontime_rate:.6%}", f"{row.severe_rate:.6%}",
         f"{row.pen_ontime:.6f}", f"{row.pen_severe:.6f}")
        for fold, (_, diagnostics) in enumerate(results, 1)
        for row in diagnostics[winner].itertuples(index=False)
    ))
    print("\nFold 2 LSP_0007 各新版验证表现\n")
    print_table(("方案", "mean_T", "准时率", "严重超时率", "pen_severe"), (
        (name, f"{row.mean_T:.6f}", f"{row.ontime_rate:.6%}",
         f"{row.severe_rate:.6%}", f"{row.pen_severe:.6f}")
        for name, diag in results[1][1].items()
        for row in diag.loc[diag[CARRIER] == "LSP_0007"].itertuples(index=False)
    ))
    print(f"校准与评分用时 {perf_counter()-start:.1f} 秒。")


def work():
    start = perf_counter()
    print("# F4 v0.3 动态特征消融\n")
    print("25 个基础特征 + 20 个进仓负载 + 30 个纯分段 + 16 个路线统计。")
    print("进仓负载只计 issue_time 严格早于查询的事件。训练支付窗切分前的进仓量用于常态基准。")
    print("分段事件仅在开头和结束均已知时参与统计。train/calib 按流入日零点查询，val 冻结在切分点。")
    print("分段训练常态用截止锚点已完成的训练支付窗事件，避免同包或较晚事件经回退和比分母进入。")
    print("路线统计按五个连续支付日块排除本块标签。其余块可包含较晚支付日，但标签都在外层切分前签收。")
    print("v0.2b/c/d 分数复用已核对报告，四个 v0.3 方案仅在同口径 calib 上选参数。")
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OOF_DIR, prefix=".lgb_q_v03-") as tmp:
        calib, val = (Path(tmp) / path.name for path in (CALIB_CACHE, VAL_CACHE))
        train_and_cache(calib, val, build_dynamic_features, importance)
        calib.replace(CALIB_CACHE)
        val.replace(VAL_CACHE)
    evaluate(CALIB_CACHE, VAL_CACHE)
    print()
    print_peak_memory()
    print(f"端到端用时 {perf_counter()-start:.1f} 秒。")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    missing = [path for path in (V02_CALIB, V02D_REPORT, BASELINE_OOF) if not path.is_file()]
    if missing:
        raise FileNotFoundError(", ".join(map(str, missing)))
    historical_scores()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT_DIR, prefix=".v03_summary-") as tmp:
        report = Path(tmp) / SUMMARY.name
        with report.open("w", encoding="utf-8") as stream:
            stream_run_log([sys.executable, "-u", "-m", "src.models.lgb_quantile_v03", "--worker"], stream)
        report.replace(SUMMARY)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        work()
    else:
        main()

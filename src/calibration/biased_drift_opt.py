"""以缓存分位数比较对称和单向拥堵漂移，使用折内 KM 校准报价。"""

from __future__ import annotations

import io
import sys
from contextlib import redirect_stdout
from dataclasses import dataclass
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq

from configs.paths import OUTPUT_DIR, TRAIN_PARQUET
from src.calibration import survival_congestion_opt as km
from src.calibration.weight_aware_opt import expected_hinge, expected_penalties
from src.cv import get_rolling_folds
from src.models import nn_quantile_v05 as nn
from src.models.lgb_baseline import CARRIER, TARGET, numpy_column, print_peak_memory, print_table

SUMMARY = OUTPUT_DIR / "v06_biased_drift_summary.txt"
BASE = km.scenario_name(True, .30)
BIAS_GRID = {
    f"bias-r{ratio_code}-k{kappa_code}": (ratio, kappa)
    for ratio_code, ratio in (("05", .5), ("10", 1.0))
    for kappa_code, kappa in (("15", .15), ("25", .25), ("35", .35))
}
SCENARIOS = (BASE, *BIAS_GRID)
FUSIONS = {
    "nn_q_v052": {"global": "v0.5.2-global", "per_quantile": "v0.5.2-pq"},
    "nn_q_v06": {"global": "v0.6-global"},
}
REFERENCES = {"v0.5.2-global": 80.858453, "v0.5.2-pq": 80.330409, "v0.6-global": 80.688523}
SCORE_KEYS = ("A", "ME", "pen_ontime", "pen_severe")
IDS = ["pkg_no", CARRIER, "pay_to_issue"]
CAL_FIELDS = [*IDS, "pay_time", "y_obs", "is_censored", "elapsed_at_split", "y_calib_imputed"]


@dataclass(frozen=True)
class Drift:
    sigma: float
    delta_on: float
    delta_sev: float


class CalibrationGrid(km.OfferGrid):
    """报价复核单独使用缓冲区，保留 KM 扫描缓存的固定 lambda 代价。"""

    def __init__(self, q, floor):
        super().__init__(q, floor, .25, grid_size=km.fine.GRID_SIZE)
        self.selection_work = np.empty_like(self.work)

    def select(self, lam, mu):
        scan_work = self.work
        self.work = self.selection_work
        try:
            return super().select(lam, mu)
        finally:
            self.work = scan_work


def scenarios(c):
    assert np.isfinite(c) and 0 <= c <= 1
    sigma = min(.060, km.SIGMA0 + .15 * c)
    return {
        BASE: Drift(min(.080, km.SIGMA0 + .30 * c), 0., 0.),
        **{
            name: Drift(sigma, min(.080, kappa * c), min(.050, ratio * kappa * c))
            for name, (ratio, kappa) in BIAS_GRID.items()
        },
    }


def drift_penalties(ontime, severe, n, drift):
    if drift.delta_on == 0 and drift.delta_sev == 0:
        return expected_penalties(ontime, severe, n, drift.sigma)
    sigma_on = np.sqrt(.90 * .10 / n + drift.sigma**2)
    sigma_sev = np.sqrt(.03 * .97 / n + drift.sigma**2)
    return (500. * expected_hinge((.90 - ontime) + drift.delta_on, sigma_on),
            500. * expected_hinge((severe - .03) + drift.delta_sev, sigma_sev))


def make_snapshots(folds):
    last = folds[-1]
    test_calib_start = last.calib_start + (km.TEST_SPLIT - last.split_time)
    columns = ["pay_time", "accept_time", "outsend_time", CARRIER]
    table = pq.read_table(TRAIN_PARQUET, columns=columns, use_threads=False)
    data = tuple(numpy_column(table, name) for name in columns)
    windows = [(f"Fold {f.number}", f.train_start, f.calib_start, f.split_time) for f in folds]
    windows.append(("test_202609", last.train_start, test_calib_start, km.TEST_SPLIT))
    snapshots = []
    for label, start, calib_start, split in windows:
        _, excess = km.congestion_snapshot(data, start, calib_start, split)
        snapshots.append(excess)
        print(f"\n## {label} 拥堵参数，截点 {split} 00:00:00，历史支付窗 [{start}, {calib_start})\n")
        print_table(("服务商", "方案", "接单积压正超额", "在途积压正超额",
                     "c_g", "sigma_g", "delta_on_g", "delta_sev_g"), (
            (carrier, name, f"{a:.6f}", f"{b:.6f}", f"{max(a, b):.6f}",
             f"{drift.sigma:.6f}", f"{drift.delta_on:.6f}", f"{drift.delta_sev:.6f}")
            for carrier, (a, b) in sorted(excess.items())
            for name, drift in scenarios(max(a, b)).items()
        ))
    return snapshots[:-1]


def select_offers(fold, fusion, calib, val, cq, vq, observed, censored, elapsed, curves, excess):
    cg, vg = (numpy_column(table, CARRIER) for table in (calib, val))
    cf, vf = (
        numpy_column(table, "pay_to_issue") + np.float32(1)
        for table in (calib, val)
    )
    assert set(np.unique(cg)) == set(np.unique(vg)) == set(curves) == set(excess)
    offers = {name: np.empty(len(val), dtype=np.float32) for name in SCENARIOS}
    edges = {name: {} for name in SCENARIOS}
    rows = []
    for carrier in sorted(excess):
        ci, vi = cg == carrier, vg == carrier
        drifts = scenarios(max(excess[carrier]))
        print(f"Fold {fold.number} {fusion} {carrier}，搜索 {ci.sum():,} 件 calib",
              file=sys.stderr, flush=True)
        grid = CalibrationGrid(cq[ci], cf[ci])
        # 在本次同步搜索内注入罚分函数，沿用原候选、硬红线、加密、并列规则和复核。
        with patch.object(km, "expected_penalties", drift_penalties):
            trials, count, error = km.search_km(
                grid, observed[ci], censored[ci], elapsed[ci], curves[carrier],
                ci.sum() / len(calib), drifts.values(),
            )
        calib_edges = {
            drift: km.price_edges(grid, grid.select(t.lam, t.mu)) for drift, t in trials.items()
        }
        del grid
        grid = km.OfferGrid(vq[vi], vf[vi], .25, grid_size=km.fine.GRID_SIZE)
        for name, drift in drifts.items():
            t = trials[drift]
            quote = grid.select(t.lam, t.mu)
            offers[name][vi] = quote
            edges[name][carrier] = km.price_edges(grid, quote)
            rows.append((carrier, name, f"{t.lam:.6f}", f"{t.mu:.6f}", f"{t.ontime:.6%}",
                         f"{t.severe:.6%}", f"{t.mean:.6f}", km.search_boundary(t),
                         *calib_edges[drift], *edges[name][carrier], count, f"{error:.3e}"))
        del grid
    print_table(("服务商", "方案", "lambda", "mu", "calib 准时率", "calib 严重超时率",
                 "calib mean_T h", "乘子边界", "calib 报价下界", "calib 报价上界",
                 "val 报价下界", "val 报价上界", "共享候选数", "最大重算误差"), rows)
    return offers, edges


def evaluate_fold(fold, excess):
    print(f"\n## Fold {fold.number} 融合、校准与评分\n")
    all_offers, all_edges = {}, {}
    aligned_calib, aligned_val = None, None
    for prefix, blends in FUSIONS.items():
        print(f"\n### {prefix} 融合权重\n")
        calib, matrices = nn.load_predictions("calib", fold, CAL_FIELDS, prefix)
        observed = numpy_column(calib, "y_obs")
        if aligned_calib is None:
            aligned_calib = calib
            curves, censored, elapsed = km.read_survival(fold, calib)
            assert np.isfinite(observed[~censored]).all() and np.isnan(observed[censored]).all()
        else:
            for field in CAL_FIELDS:
                np.testing.assert_array_equal(numpy_column(calib, field),
                                              numpy_column(aligned_calib, field), err_msg=field)
        weights = nn.select_weights(matrices, observed, ~censored, print_table)
        cq = {name: nn.blend_prediction(matrices, weights[name]) for name in blends}
        del matrices
        val, matrices = nn.load_predictions("val", fold, IDS, prefix)
        if aligned_val is None:
            aligned_val = val
        else:
            assert val.equals(aligned_val), "不同 NN 版本的验证行未对齐"
        vq = {name: nn.blend_prediction(matrices, weights[name]) for name in blends}
        del matrices
        if "per_quantile" in blends:
            nn.enforce_monotonic(cq["per_quantile"])
            nn.enforce_monotonic(vq["per_quantile"])
        for name, fusion in blends.items():
            print(f"\n### Fold {fold.number} {fusion} calib 报价选择\n")
            all_offers[fusion], all_edges[fusion] = select_offers(
                fold, fusion, calib, val, cq.pop(name), vq.pop(name),
                observed, censored, elapsed, curves, excess,
            )

    # 同一折的所有融合权重与报价已确定，随后才读取验证标签。
    truth = nn.read_cache("nn_q_v052", "val", fold, ["pkg_no", TARGET])
    other_truth = nn.read_cache("nn_q_v06", "val", fold, ["pkg_no", TARGET])
    assert truth.equals(other_truth) and truth["pkg_no"].equals(aligned_val["pkg_no"])
    y, vg = numpy_column(truth, TARGET), numpy_column(aligned_val, CARRIER)
    assert np.isfinite(y).all()
    scores, diagnostics = {}, {}
    for fusion, variants in all_offers.items():
        for name, quote in variants.items():
            assert np.isfinite(quote).all() and (quote > 0).all()
            key = (fusion, name)
            scores[key] = km.compute_f4_score(vg, y, quote)
            diagnostics[key] = km.per_lsp_diagnostics(vg, y, quote)
    return scores, diagnostics, all_edges


def summarize(results):
    first, second = (result[0] for result in results)
    means = {
        option: {key: np.mean((score[key], second[option][key])) for key in SCORE_KEYS}
        for option, score in first.items()
    }
    print("\n## 三组融合 × 七种方案，两折等权，A 越低越好\n")
    print_table(("融合", "校准", "Fold 1 A", "Fold 2 A", *(f"平均 {k}" for k in SCORE_KEYS)), (
        (*option, f"{first[option]['A']:.6f}", f"{second[option]['A']:.6f}",
         *(f"{row[k]:.6f}" for k in SCORE_KEYS))
        for option, row in means.items()
    ))
    print("\n### 基线复现断言\n")
    for fusion, reference in REFERENCES.items():
        observed = means[fusion, BASE]["A"]
        error = observed - reference
        assert abs(error) < 1e-5, (fusion, observed, reference, error)
        print(f"{fusion} 实测 {observed:.9f}，参考 {reference:.6f}，差 {error:+.3e}，通过。")
    winner = min(means, key=lambda option: means[option]["A"])
    v06_winner = min((option for option in means if option[0] == "v0.6-global"),
                     key=lambda option: means[option]["A"])
    bias_winner = min((option for option in means if option[1] != BASE),
                      key=lambda option: means[option]["A"])
    print(f"\n全场最低 A {winner[0]} / {winner[1]}，{means[winner]['A']:.6f}。")
    print(f"v0.6-global 最低 A {v06_winner[1]}，{means[v06_winner]['A']:.6f}。")
    print(f"单向方案最低 A {bias_winner[0]} / {bias_winner[1]}，{means[bias_winner]['A']:.6f}。")
    print("上述最佳方案按外层验证成绩回顾性排序。")
    for fusion, name in dict.fromkeys((winner, v06_winner, bias_winner)):
        print_diagnostics(results, fusion, name)


def print_diagnostics(results, fusion, name):
    print(f"\n## {fusion} / {name} 两折逐服务商诊断与同融合基线对照\n")
    rows = []
    for fold, (scores, diagnostics, edges) in enumerate(results, 1):
        score, baseline = scores[fusion, name], scores[fusion, BASE]
        changes = "，".join(f"{k} {score[k] - baseline[k]:+.6f}" for k in SCORE_KEYS)
        print(f"Fold {fold} 相对同融合基线变化 {changes}。\n")
        base = diagnostics[fusion, BASE].set_index(CARRIER)
        for row in diagnostics[fusion, name].itertuples(index=False):
            carrier = row.lgs_company_nm
            ref = base.loc[carrier]
            rows.append((
                fold, carrier, row.count, f"{row.mean_y:.6f}",
                f"{ref.mean_T:.6f}", f"{row.mean_T:.6f}", f"{row.mean_T - ref.mean_T:+.6f}",
                f"{ref.ontime_rate:.6%}", f"{row.ontime_rate:.6%}",
                f"{ref.severe_rate:.6%}", f"{row.severe_rate:.6%}",
                f"{ref.pen_ontime:.6f}", f"{row.pen_ontime:.6f}",
                f"{ref.pen_severe:.6f}", f"{row.pen_severe:.6f}",
                edges[fusion][BASE][carrier][1], edges[fusion][name][carrier][1],
            ))
    print_table(("Fold", "服务商", "n", "mean_y h", "基线 mean_T h", "方案 mean_T h", "报价变化 h",
                 "基线准时率", "方案准时率", "基线严重超时率", "方案严重超时率",
                 "基线准时罚分", "方案准时罚分", "基线严重罚分", "方案严重罚分",
                 "基线上界占比", "方案上界占比"), rows)


def run():
    start = perf_counter()
    if km.fine.FAST_STATS is not None:
        km.fine.set_num_threads(min(km.fine.config.NUMBA_NUM_THREADS, 8))
    report = io.StringIO()
    with redirect_stdout(nn.Tee(sys.stdout, report)):
        print("# F4 单向有偏拥堵漂移，缓存预测零重训消融\n")
        print("拥堵快照沿用原口径，支付、接单、出库及历史观察终点严格早于各自截点。")
        print("c_g 取接单积压和在途积压正超额均值中的较大值，测试历史窗沿用 Fold 2 相对截点间隔。")
        print("融合权重由已签收 calib 的 Pinball Loss 选定，KM 按截点右删失处理其余 calib 包裹。")
        print("每家服务商按 calib 件数加权报价成本，保留 KM 准时率 ≥90.5%、严重超时率 ≤2.8% 的硬红线。")
        print("sigma_g 和 delta 均为比例，0.01 等于 1 个百分点。基线 sigma 上限 0.080，"
              "单向方案 sigma、delta_on、delta_sev 上限依次为 0.060、0.080、0.050。")
        print("期望罚分中的 sigma 含原版二项抽样方差，验证 A 以真实报价和签收计算。")
        print("KM 扫描缓存和报价复算使用各自的代价缓冲区，避免复算覆盖后续方案的固定 lambda 代价。")
        folds = get_rolling_folds()
        snapshots = make_snapshots(folds)
        results = [evaluate_fold(fold, excess) for fold, excess in zip(folds, snapshots)]
        summarize(results)
        print()
        print_peak_memory()
        print(f"校准与评分耗时 {perf_counter() - start:.2f} 秒。")
    SUMMARY.write_text(report.getvalue(), encoding="utf-8")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
        sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
    run()

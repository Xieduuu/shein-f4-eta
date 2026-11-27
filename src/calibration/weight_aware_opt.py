"""F4 v0.2e：复用分位数缓存，按服务商单量加权最小化期望严格版分数。"""

from __future__ import annotations

import gc
import io
import re
import sys
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from scipy.special import ndtr

from configs.paths import OUTPUT_DIR
from src.calibration import quantile_opt_v2 as fine
from src.calibration.quantile_opt import BASELINE, BASELINE_OOF, OfferGrid, Targets, q_matrix, rates
from src.cv import get_rolling_folds
from src.metrics import compute_f4_score, per_lsp_diagnostics
from src.models.lgb_baseline import (
    CARRIER, SCORE_COLUMNS, TARGET, numpy_column, print_peak_memory, print_table,
)
from src.models.lgb_quantile import CALIB_CACHE as V02_CALIB, Q_COLUMNS, VAL_CACHE as V02_VAL
from src.models.lgb_quantile_v03 import (
    CALIB_CACHE as V03_CALIB, SUMMARY as V03_REPORT, VAL_CACHE as V03_VAL, historical_scores,
)

SUMMARY = OUTPUT_DIR / "v02e_summary.txt"
LAMBDA_GRID = np.r_[0.0, np.geomspace(16.0, 8192.0, 15)]
MU_GRID = np.r_[0.0, np.geomspace(16.0, 16384.0, 19)]
SENSITIVITY = {0.008: "v0.2e-q25-s008", 0.010: "v0.2e-q25", 0.012: "v0.2e-q25-s012"}
PRIMARY = ("v0.2e-q50", "v0.2e-q25")
TRANSFER = "v0.3e-q25"
V03_BASE = "v0.3c-q25"
MAIN_COMPARISON = (BASELINE, "v0.2b", "v0.2c-q25", "v0.2d-q25", *PRIMARY)


@dataclass(frozen=True)
class Choice:
    trial: fine.Trial
    expected_ontime_penalty: float
    expected_severe_penalty: float
    loss: float


@dataclass(frozen=True)
class ConstrainedDrift:
    """与软目标共享试算的漂移先验和硬红线。"""

    sigma: float
    targets: Targets


def expected_hinge(a, sigma):
    """正态误差下阈值罚分的期望，a > 0 表示点估计已越线。"""
    u = a / sigma
    density = np.exp(-0.5 * u**2) / np.sqrt(2.0 * np.pi)
    # 远端尾部两项都很小，截掉浮点相消下的微小负值。
    return np.maximum(0.0, sigma * (density + u * ndtr(u)))


def expected_penalties(ontime, severe, n, drift):
    sigma_on = np.sqrt(0.90 * 0.10 / n + drift**2)
    sigma_sev = np.sqrt(0.03 * 0.97 / n + drift**2)
    return 500.0 * expected_hinge(0.90 - ontime, sigma_on), 500.0 * expected_hinge(severe - 0.03, sigma_sev)


def local_axis(points, center):
    """用相邻坐标包住当前最优点，在 log(1+x/16) 尺度二等分。"""
    index = int(np.searchsorted(points, center))
    low = points[index - 1] if index else 0.0
    if index + 1 < len(points):
        high = points[index + 1]
    else:
        high = center + (center - low)
    mid = lambda edge: 16.0 * np.expm1((np.log1p(edge / 16) + np.log1p(center / 16)) / 2)
    return np.unique([low, mid(low), center, mid(high), high])


def search_grid(grid, y, weight, drifts):
    """同一报价的校准统计量由各漂移先验共享，选参过程只接触 calib 标签。"""
    trials = {}
    fixed_lambda = None

    def assess(lam, mu):
        nonlocal fixed_lambda
        key = float(lam), float(mu)
        if key not in trials:
            if fine.FAST_STATS is None:
                offers = grid.select(lam, mu)
                ontime, severe = rates(y, offers)
                average = offers.mean(dtype=np.float64)
            else:
                if lam != fixed_lambda:
                    np.multiply(grid.miss, lam, out=grid.work)
                    grid.work += grid.prices
                    fixed_lambda = lam
                ontime, severe, average = fine.FAST_STATS(
                    grid.work, grid.severe, grid.prices, y, np.float32(mu),
                )
            trials[key] = fine.Trial(*key, ontime, severe, average)
        return trials[key]

    def best(candidates, drift, targets=None):
        if targets is not None:
            candidates = [trial for trial in candidates if targets.meets(trial.ontime, trial.severe)]
            if not candidates:
                raise ValueError("当前报价和乘子网格内没有满足校准硬红线的方案")
        stats = np.array([(t.ontime, t.severe, t.mean) for t in candidates])
        on, severe = expected_penalties(stats[:, 0], stats[:, 1], len(y), drift)
        loss = weight * stats[:, 2] + on + severe
        # 目标值相同优先用更短报价，然后用更小乘子，便于复算。
        idx = int(np.lexsort((np.array([t.mu for t in candidates]),
                              np.array([t.lam for t in candidates]), stats[:, 2], loss))[0])
        return Choice(candidates[idx], on[idx], severe[idx], loss[idx])

    coarse = [assess(lam, mu) for lam in LAMBDA_GRID for mu in MU_GRID]
    winners = {}
    for scenario in drifts:
        drift, targets = ((scenario.sigma, scenario.targets)
                          if isinstance(scenario, ConstrainedDrift) else (scenario, None))
        chosen = best(coarse, drift, targets)
        lambdas, mus = LAMBDA_GRID, MU_GRID
        for _ in range(2):
            lambdas = local_axis(lambdas, chosen.trial.lam)
            mus = local_axis(mus, chosen.trial.mu)
            chosen = best([assess(lam, mu) for lam in lambdas for mu in mus], drift, targets)
        winners[scenario] = chosen

    for chosen in winners.values():
        point = chosen.trial
        offers = grid.select(point.lam, point.mu)
        np.testing.assert_allclose(
            (*rates(y, offers), offers.mean(dtype=np.float64)),
            (point.ontime, point.severe, point.mean), atol=1e-9, rtol=0,
        )
    return winners, len(trials)


def calibrate_cache(fold, calib_path, val_path, modes):
    scope = [("fold", "=", fold.number)]
    fields = ["pkg_no", CARRIER, "pay_to_issue", *Q_COLUMNS]
    calib = pq.read_table(calib_path, filters=scope, columns=[*fields, "y_calib_imputed"], use_threads=False)
    val = pq.read_table(val_path, filters=scope, columns=fields, use_threads=False)
    c_group, v_group = (numpy_column(t, CARRIER) for t in (calib, val))
    c_q, v_q = q_matrix(calib), q_matrix(val)
    c_floor, v_floor = (numpy_column(t, "pay_to_issue") + np.float32(1) for t in (calib, val))
    y = numpy_column(calib, "y_calib_imputed")
    if not np.isfinite(y).all() or not np.isfinite(c_q).all() or not np.isfinite(v_q).all():
        raise ValueError("缓存中存在无效的分位数或补全值")
    carriers = np.unique(c_group)
    if not np.array_equal(carriers, np.unique(v_group)):
        raise ValueError("校准和验证的服务商集合不一致")

    names = [name for variants in modes.values() for name in variants.values()]
    predictions = {name: np.empty(len(val), dtype=np.float32) for name in names}
    totals = {name: np.zeros(4, dtype=np.float64) for name in names}
    rows = []
    for carrier in carriers:
        ci, vi = c_group == carrier, v_group == carrier
        truth = y[ci]
        weight = len(truth) / len(calib)
        for lower, variants in modes.items():
            grid = OfferGrid(c_q[ci], c_floor[ci], lower, grid_size=fine.GRID_SIZE)
            choices, evaluations = search_grid(grid, truth, weight, variants)
            del grid
            grid = OfferGrid(v_q[vi], v_floor[vi], lower, grid_size=fine.GRID_SIZE)
            for scenario, name in variants.items():
                choice = choices[scenario]
                t = choice.trial
                drift = scenario if not isinstance(scenario, ConstrainedDrift) else scenario.sigma
                if isinstance(scenario, ConstrainedDrift):
                    assert scenario.targets.meets(t.ontime, t.severe)
                predictions[name][vi] = grid.select(t.lam, t.mu)
                totals[name] += (
                    weight * t.mean,
                    choice.expected_ontime_penalty,
                    choice.expected_severe_penalty,
                    500 * (max(0.0, 0.90 - t.ontime) + max(0.0, t.severe - 0.03)),
                )
                rows.append((carrier, name, f"{drift:.3f}", f"{len(truth):,}", f"{weight:.6%}",
                             f"{t.lam:.10f}", f"{t.mu:.10f}", f"{t.ontime:.6%}", f"{t.severe:.6%}",
                             f"{t.mean:.6f}", f"{choice.expected_ontime_penalty:.6f}",
                             f"{choice.expected_severe_penalty:.6f}", f"{choice.loss:.6f}", evaluations))
            del grid
        gc.collect()

    print(f"\n{calib_path.name}，calib {len(calib):,} 件，val {len(val):,} 件。\n")
    print_table((CARRIER, "方案", "sigma_drift", "calib 样本数", "w_g", "lambda", "mu",
                 "校准准时率", "校准严重超时率", "calib mean_T", "期望准时罚分", "期望严重罚分",
                 "E_loss_g", "共享试算次数"), rows)
    print("\n校准集全局均价与评分分解\n")
    print_table(("方案", "calib mean_y", "calib mean_T", "mean_T − mean_y", "分解条件",
                 "校准 A", "期望准时罚分", "期望严重罚分", "期望 A"), (
        (name, f"{y.mean():.6f}", f"{mean_t:.6f}", f"{mean_t-y.mean():+.6f}",
         "成立" if mean_t >= y.mean() else "不成立",
         f"{abs(mean_t-y.mean()) + point_pen:.6f}", f"{p_on:.6f}", f"{p_sev:.6f}",
         f"{abs(mean_t-y.mean()) + p_on + p_sev:.6f}")
        for name, (mean_t, p_on, p_sev, point_pen) in totals.items()
    ))
    return calib.select(["pkg_no", CARRIER, "y_calib_imputed"]), val.select(["pkg_no", CARRIER]), predictions


def transfer_history():
    """沿用 v0.3 已复核报告中的 40 点校准成绩作为换校准器的参照。"""
    folds, comparison = V03_REPORT.read_text(encoding="utf-8").split("## 两折横向对比", 1)
    pieces = re.split(r"(?m)^## Fold ([12]) ", folds)
    scores = {}
    for number, content in zip(pieces[1::2], pieces[2::2]):
        line = next(row for row in content.splitlines() if row.startswith(f"| {V03_BASE} |"))
        scores[int(number)] = dict(zip(SCORE_COLUMNS, map(float, line.strip("|").split("|")[1:])))
    line = next(row for row in comparison.splitlines() if row.startswith(f"| {V03_BASE} |"))
    average = dict(zip(SCORE_COLUMNS[:5], map(float, line.strip("|").split("|")[3:])))
    return scores, average


def evaluate_fold(fold, history):
    print(f"\n## Fold {fold.number} 校准与验证")
    c2, v2, offers = calibrate_cache(
        fold, V02_CALIB, V02_VAL, {.50: {.010: PRIMARY[0]}, .25: SENSITIVITY},
    )
    c3, v3, transfer = calibrate_cache(fold, V03_CALIB, V03_VAL, {.25: {.010: TRANSFER}})
    assert c2.equals(c3) and v2.equals(v3), "v0.2 与 v0.3 的校准标签或包裹行不一致"
    offers.update(transfer)
    # 两套缓存的全部参数选定后，才读取外层验证真值。
    scope = [("fold", "=", fold.number)]
    truth = pq.read_table(V02_VAL, filters=scope, columns=["pkg_no", TARGET], use_threads=False)
    other_truth = pq.read_table(V03_VAL, filters=scope, columns=["pkg_no", TARGET], use_threads=False)
    baseline = pq.read_table(BASELINE_OOF, filters=scope,
                             columns=["pkg_no", TARGET, "pred_shift"], use_threads=False)
    assert truth.equals(other_truth) and truth["pkg_no"].equals(v2["pkg_no"])
    assert baseline["pkg_no"].equals(truth["pkg_no"]) and baseline[TARGET].equals(truth[TARGET])
    y, carriers = numpy_column(truth, TARGET), numpy_column(v2, CARRIER)
    base = compute_f4_score(carriers, y, numpy_column(baseline, "pred_shift"))
    assert all(abs(base[key] - history[BASELINE][key]) <= 1e-6 for key in SCORE_COLUMNS)
    scores = {**history, BASELINE: base}
    scores.update({name: compute_f4_score(carriers, y, t) for name, t in offers.items()})
    diagnostics = {name: per_lsp_diagnostics(carriers, y, t) for name, t in offers.items()}
    print("\n验证集分数\n")
    print_table(("方案", *SCORE_COLUMNS), (
        (name, *(f"{score[key]:.6f}" for key in SCORE_COLUMNS)) for name, score in scores.items()
    ))
    return scores, diagnostics


def print_results(results, historical_means):
    keys = SCORE_COLUMNS[:5]
    means = dict(historical_means)
    new = (*PRIMARY, SENSITIVITY[.008], SENSITIVITY[.012], TRANSFER)
    for name in (BASELINE, *new):
        means[name] = {key: np.mean([score[name][key] for score, _ in results]) for key in keys}

    def comparison(names):
        print_table(("方案", "Fold 1 A", "Fold 2 A", *keys), (
            (name, *(f"{score[name]['A']:.6f}" for score, _ in results),
             *(f"{means[name][key]:.6f}" for key in keys)) for name in names
        ))

    print("\n## 主方案横向比较（两折等权平均，越低越好）\n")
    comparison(MAIN_COMPARISON)
    print("\n## q25 漂移先验敏感度\n")
    print_table(("sigma_drift", "Fold 1 A", "Fold 2 A", *keys), (
        (f"{drift:.3f}", *(f"{score[name]['A']:.6f}" for score, _ in results),
         *(f"{means[name][key]:.6f}" for key in keys)) for drift, name in SENSITIVITY.items()
    ))
    print("\n## v0.3 缓存对照（同用 q25、1.0 个百分点先验）\n")
    comparison((V03_BASE, PRIMARY[1], TRANSFER))

    winner = min(PRIMARY, key=lambda name: means[name]["A"])
    observed = min(new, key=lambda name: means[name]["A"])
    print(f"\n预设 0.010 主方案中平均 A 最低为 {winner}。")
    print(f"含敏感度与 v0.3 对照的新增方案中最低为 {observed}。")
    for selected in dict.fromkeys((winner, observed)):
        print(f"\n## {selected} 两折逐服务商验证诊断\n")
        print_table(("fold", CARRIER, "count", "mean_y", "mean_T", "mean_diff",
                     "准时率", "严重超时率", "pen_ontime", "pen_severe"), (
            (fold, row.lgs_company_nm, f"{row.count:,}", f"{row.mean_y:.6f}", f"{row.mean_T:.6f}",
             f"{row.mean_diff:+.6f}", f"{row.ontime_rate:.6%}", f"{row.severe_rate:.6%}",
             f"{row.pen_ontime:.6f}", f"{row.pen_severe:.6f}")
            for fold, (_, diagnostic) in enumerate(results, 1)
            for row in diagnostic[selected].itertuples(index=False)
        ))


def run():
    if fine.FAST_STATS is not None:
        fine.set_num_threads(min(fine.config.NUMBA_NUM_THREADS, 8))
    history, means = historical_scores()
    v03_history, means[V03_BASE] = transfer_history()
    for fold in get_rolling_folds():
        history[fold.number][V03_BASE] = v03_history[fold.number]
    start = perf_counter()
    header = (
        "# F4 v0.2e 按单量加权的期望严格版校准\n\n"
        "沿用缓存中的右删失补全标签与 80 点报价网格。"
        "服务商权重按完整 calib 样本量计算，每折各自拟合。\n"
        "16×20 个粗搜坐标后做两轮局部对数加密。"
        "同下界的三个漂移先验共享报价试算，分别在 calib 选参。\n"
        "期望罚分的正态漂移为预设先验。验证表使用官方实际 A，保留全局 ME 的绝对值。\n"
        "基线从 OOF 重算，其余历史方案分数沿用各原报告。\n"
        f"报价扫描使用 {'Numba' if fine.FAST_STATS is not None else 'NumPy'}。\n"
    )
    print(header, end="", flush=True)
    sections, results = [header], []
    for fold in get_rolling_folds():
        print(f"正在校准 Fold {fold.number}…", flush=True)
        block = io.StringIO()
        with redirect_stdout(block):
            results.append(evaluate_fold(fold, history[fold.number]))
        sections.append(block.getvalue())
        print(sections[-1], end="", flush=True)
        gc.collect()

    block = io.StringIO()
    with redirect_stdout(block):
        print_results(results, means)
        print()
        print_peak_memory()
        print(f"校准与评分用时 {perf_counter() - start:.1f} 秒。")
    sections.append(block.getvalue())
    print(sections[-1], end="", flush=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT_DIR, prefix=".v02e_summary-") as tmp:
        report = Path(tmp) / SUMMARY.name
        report.write_text("".join(sections), encoding="utf-8")
        report.replace(SUMMARY)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    run()

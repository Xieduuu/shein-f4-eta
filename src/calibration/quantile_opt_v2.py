"""F4 v0.2d：用既有预测缓存细化风险乘子，不训练模型。"""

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

from configs.paths import OUTPUT_DIR
from src.calibration.quantile_opt import (
    BASELINE, BASELINE_OOF, CALIB_CACHE, Q_COLUMNS, SUMMARY as PREVIOUS_REPORT, VAL_CACHE,
    OfferGrid, Targets, print_scores, q_matrix, rates,
)
from src.cv import get_rolling_folds
from src.metrics import compute_f4_score, per_lsp_diagnostics
from src.models.lgb_baseline import CARRIER, SCORE_COLUMNS, TARGET, numpy_column, print_peak_memory, print_table

try:
    from numba import config, njit, prange, set_num_threads
except ImportError:
    njit = None
    prange = range

METHODS = {"v0.2d-q50": .50, "v0.2d-q25": .25, "v0.2d-q15": .15}
HISTORY = (BASELINE, "v0.2b", "v0.2c-q25")
PREVIOUS_FLOORS = ("v0.2c-q50", "v0.2c-q25")
SUMMARY = OUTPUT_DIR / "v02d_summary.txt"
GRID_SIZE = 80
LAMBDA_GRID = (0.0, *np.geomspace(16.0, 4096.0, 15))
MAX_MULTIPLIER = 1048576.0
RELATIVE_TOLERANCE = .005


def scan_grid(base, severe, prices, y, mu):
    """一次遍历候选点求最小代价，并直接累加经验指标。"""
    ontime, late, total = 0, 0, 0.0
    for row in prange(len(y)):
        best = 0
        cost = base[row, 0] + mu * severe[row, 0]
        for i in range(1, prices.shape[1]):
            candidate = base[row, i] + mu * severe[row, i]
            if candidate < cost:
                best = i
                cost = candidate
        offer = np.float64(prices[row, best])
        ontime += y[row] <= offer
        late += y[row] - offer > 24.0
        total += offer
    return ontime / len(y), late / len(y), total / len(y)


FAST_STATS = njit(parallel=True)(scan_grid) if njit is not None else None


@dataclass(frozen=True)
class Trial:
    lam: float
    mu: float
    ontime: float
    severe: float
    mean: float

    def meets(self, target: Targets) -> bool:
        return target.meets(self.ontime, self.severe)


class BoundarySearch:
    def __init__(self, grid: OfferGrid, y: np.ndarray, target: Targets):
        self.grid, self.y, self.target = grid, y, target
        self.trials: dict[tuple[float, float], Trial] = {}
        self.fixed_lambda = None

    def assess(self, lam: float, mu: float) -> Trial:
        key = (lam, mu)
        if key in self.trials:
            return self.trials[key]
        grid = self.grid
        if FAST_STATS is None:
            offers = grid.select(lam, mu)
            ontime, severe = rates(self.y, offers)
            mean = offers.mean(dtype=np.float64)
        else:
            # 同一个 lambda 的二分只改变严重超时项，重复使用前两项。
            if lam != self.fixed_lambda:
                np.multiply(grid.miss, lam, out=grid.work)
                grid.work += grid.prices
                self.fixed_lambda = lam
            ontime, severe, mean = FAST_STATS(grid.work, grid.severe, grid.prices, self.y, np.float32(mu))
        trial = Trial(lam, mu, ontime, severe, mean)
        self.trials[key] = trial
        return trial

    def first_feasible(self, evaluate, accepts, high: float = 1024.0) -> Trial | None:
        """指数扩张包围可行边界，再二分并保留可行一侧。"""
        zero = evaluate(0.0)
        if accepts(zero):
            return zero
        low, high = 0.0, max(high, .0001)
        upper = evaluate(high)
        while not accepts(upper) and high < MAX_MULTIPLIER:
            low, high = high, min(2 * high, MAX_MULTIPLIER)
            upper = evaluate(high)
        if not accepts(upper):
            return None
        for _ in range(20):
            if high - low <= RELATIVE_TOLERANCE * high:
                break
            mid = (low + high) / 2
            trial = evaluate(mid)
            if accepts(trial):
                high, upper = mid, trial
            else:
                low = mid
        return upper

    def fit(self) -> tuple[Trial, np.ndarray, Trial | None, int]:
        joint = lambda trial: trial.meets(self.target)

        pure_severe = self.first_feasible(
            lambda mu: self.assess(0.0, mu), lambda t: t.severe <= self.target.severe,
        )
        pure_ontime = self.first_feasible(
            lambda lam: self.assess(lam, 0.0), lambda t: t.ontime >= self.target.ontime,
        )
        axis_end = (pure_ontime if pure_ontime and joint(pure_ontime) else self.first_feasible(
            lambda lam: self.assess(lam, 0.0), joint,
            high=pure_ontime.lam if pure_ontime else 1024.0,
        ))
        cap = pure_severe.mu if pure_severe else 1024.0
        if pure_severe and joint(pure_severe):
            # 纯 mu 轴严重约束的边界已经同时满足准时约束。
            cap = pure_severe.mu
        else:
            first = self.first_feasible(lambda mu: self.assess(0.0, mu), joint, high=cap)
            if first is not None:
                cap = first.mu
        coordinates = [float(lam) for lam in LAMBDA_GRID if not axis_end or lam < axis_end.lam]
        for lam in coordinates:
            if lam == 0.0:
                continue  # 上面已单独搜索纯 mu 轴。
            point = self.first_feasible(lambda mu: self.assess(lam, mu), joint, high=cap)
            if point is not None:
                cap = point.mu

        def priority(trial: Trial):
            gap = max(0.0, self.target.ontime - trial.ontime) + max(0.0, trial.severe - self.target.severe)
            return gap, trial.mean, trial.lam, trial.mu

        best = min(self.trials.values(), key=priority)
        if joint(best):
            # 在坐标最优点附近加两个 lambda，再沿两个轴收紧一次。
            neighbors = sorted({0.0, *coordinates, best.lam, axis_end.lam if axis_end else 8192.0})
            index = neighbors.index(best.lam)
            for neighbor in neighbors[max(index - 1, 0):index + 2]:
                if neighbor != best.lam:
                    mid = (np.sqrt(neighbor * best.lam) if neighbor and best.lam
                           else (neighbor + best.lam) / 2)
                    self.first_feasible(lambda mu: self.assess(mid, mu), joint, high=best.mu)
            best = min(self.trials.values(), key=priority)
            mu = best.mu
            tightened = self.first_feasible(lambda lam: self.assess(lam, mu), joint, high=best.lam)
            if tightened is not None:
                self.first_feasible(lambda mu: self.assess(tightened.lam, mu), joint, high=tightened.mu)
            best = min(self.trials.values(), key=priority)

        offers = self.grid.select(best.lam, best.mu)
        # 最终参数用公用报价与统计函数复核，避免加速路径影响达标判定。
        ontime, severe = rates(self.y, offers)
        np.testing.assert_allclose(
            (ontime, severe, offers.mean(dtype=np.float64)),
            (best.ontime, best.severe, best.mean),
            rtol=0, atol=1e-9,
        )
        return best, offers, pure_severe, len(self.trials)


def parse_previous():
    """从已独立核验的 v0.2 报告读取历史分数和逐服务商校准报价。"""
    folds_text, comparison = PREVIOUS_REPORT.read_text(encoding="utf-8").split("## 两折横向对比", 1)
    scores, quotes, means, averages = {}, {}, {}, {}
    blocks = re.split(r"(?m)^## Fold ([12])(?=（|\s)", folds_text)
    for fold_number, detail in zip(blocks[1::2], blocks[2::2]):
        fold = int(fold_number)
        scores[fold], quotes[fold], means[fold] = {}, {}, {}
        for line in detail.splitlines():
            if not line.startswith("| "):
                continue
            row = [token.strip() for token in line.strip("|").split("|")]
            if len(row) == 8 and row[0] in HISTORY:
                scores[fold][row[0]] = dict(zip(SCORE_COLUMNS, map(float, row[1:])))
            if len(row) == 11 and row[0].startswith("LSP_") and row[1] in PREVIOUS_FLOORS:
                quotes[fold][row[0], row[1]] = float(row[8])
            if len(row) == 4 and row[0] in PREVIOUS_FLOORS:
                means[fold][row[0]] = float(row[1])
        if set(scores[fold]) != set(HISTORY):
            raise ValueError(f"v0.2 历史报告缺少 Fold {fold} 的对比数据")
        if set(means[fold]) != set(PREVIOUS_FLOORS):
            raise ValueError(f"v0.2 历史报告缺少 Fold {fold} 的校准报价均值")
    if set(scores) != {fold.number for fold in get_rolling_folds()}:
        raise ValueError("v0.2 历史报告缺少滚动验证折")
    for line in comparison.split("##", 1)[0].splitlines():
        if line.startswith("| "):
            row = [token.strip() for token in line.strip("|").split("|")]
            if len(row) == 10 and row[0] in HISTORY:
                averages[row[0]] = dict(zip(SCORE_COLUMNS, map(float, row[3:])))
    if set(averages) != set(HISTORY):
        raise ValueError("v0.2 历史报告缺少两折均值")
    return scores, quotes, means, averages


def evaluate_fold(fold, history, old_quotes, old_means):
    scope = [("fold", "=", fold.number)]
    fields = [CARRIER, "pay_to_issue", *Q_COLUMNS]
    calib = pq.read_table(CALIB_CACHE, filters=scope, columns=[*fields, "y_calib_imputed"])
    val = pq.read_table(VAL_CACHE, filters=scope, columns=["pkg_no", *fields])
    c_group, v_group = numpy_column(calib, CARRIER), numpy_column(val, CARRIER)
    c_floor, v_floor = (numpy_column(t, "pay_to_issue") + np.float32(1) for t in (calib, val))
    c_q, v_q = q_matrix(calib), q_matrix(val)
    imputed = numpy_column(calib, "y_calib_imputed")
    if not np.isfinite(imputed).all():
        raise ValueError("缓存补全标签存在缺失或非有限值")
    predictions = {name: np.empty(len(val), dtype=np.float32) for name in METHODS}
    params, sums = [], dict.fromkeys(METHODS, 0.0)
    groups = np.unique(c_group)
    if not np.array_equal(groups, np.unique(v_group)):
        raise ValueError("校准和验证的服务商集合不同")

    for carrier in groups:
        ci, vi = c_group == carrier, v_group == carrier
        y = imputed[ci]
        q_calib, q_val, floor_calib, floor_val = c_q[ci], v_q[vi], c_floor[ci], v_floor[vi]
        target = Targets.for_count(len(y))
        for method, minimum in METHODS.items():
            grid = OfferGrid(q_calib, floor_calib, minimum, grid_size=GRID_SIZE)
            search = BoundarySearch(grid, y, target)
            trial, offers, mu_axis, trial_count = search.fit()
            del search, grid
            sums[method] += offers.sum(dtype=np.float64)
            old_avg = old_quotes.get((carrier, method.replace("v0.2d", "v0.2c")))
            params.append((
                carrier, method, f"{len(y):,}", f"{trial.lam:.8f}", f"{trial.mu:.8f}",
                f"{mu_axis.mu:.4f}" if mu_axis else "—", f"{target.ontime:.6%}",
                f"{trial.ontime:.6%}", f"{target.severe:.6%}", f"{trial.severe:.6%}",
                f"{(target.severe-trial.severe)*100:+.6f}", f"{trial.mean:.6f}",
                f"{trial.mean-old_avg:+.6f}" if old_avg is not None else "—",
                trial_count, "达标" if trial.meets(target) else "未达标，采用约束缺口最小解",
            ))
            val_grid = OfferGrid(q_val, floor_val, minimum, grid_size=GRID_SIZE)
            predictions[method][vi] = val_grid.select(trial.lam, trial.mu)
            del val_grid, offers
        gc.collect()

    print(f"\n## Fold {fold.number}（calib {len(calib):,} 行，val {len(val):,} 行）\n")
    print_table((CARRIER, "方案", "样本数", "lambda", "mu", "纯 mu 轴严重边界", "准时目标",
                 "校准准时", "严重目标", "校准严重超时", "严重余量（百分点）",
                 "calib mean_T", "同下界较 c 报价变化（小时）", "试算次数", "状态"), params)
    print("\n校准集平均报价按包裹计权（小时）\n")
    mean_rows = []
    for name, total in sums.items():
        mean = total / len(calib)
        reference = old_means.get(name.replace("v0.2d", "v0.2c"))
        mean_rows.append((name, f"{mean:.6f}", f"{reference:.6f}" if reference is not None else "—",
                          f"{mean-reference:+.6f}" if reference is not None else "—"))
    print_table(("方案", "calib mean_T", "同下界 v0.2c mean_T", "变化"), mean_rows)
    # 完成全部参数拟合后才读取验证真值。
    truth = pq.read_table(VAL_CACHE, filters=scope, columns=["pkg_no", TARGET])
    baseline = pq.read_table(BASELINE_OOF, filters=scope, columns=["pkg_no", "pred_shift"])
    assert truth["pkg_no"].equals(val["pkg_no"]) and baseline["pkg_no"].equals(val["pkg_no"])
    y = numpy_column(truth, TARGET)
    baseline_score = compute_f4_score(v_group, y, numpy_column(baseline, "pred_shift"))
    if any(abs(baseline_score[key] - history[BASELINE][key]) > 1e-6 for key in SCORE_COLUMNS):
        raise ValueError(f"Fold {fold.number} 的 OOF 基线分数与旧报告不一致")
    scores = {**history, BASELINE: baseline_score}
    scores.update({name: compute_f4_score(v_group, y, offers) for name, offers in predictions.items()})
    diagnostics = {name: per_lsp_diagnostics(v_group, y, offers) for name, offers in predictions.items()}
    print("\n验证集分数\n")
    print_scores(scores)
    return scores, diagnostics


def run():
    if FAST_STATS is not None:
        set_num_threads(min(config.NUMBA_NUM_THREADS, 8))
    history, old_quotes, old_means, old_averages = parse_previous()
    started = perf_counter()
    header = (
        "# F4 v0.2d 风险乘子精细搜索\n\n"
        "复用原预测缓存、右删失补全和 Targets.for_count。"
        "三种下界各自使用 80 个均匀报价点，CDF 与报价上界沿用 v0.2c。\n"
        "每个 lambda 坐标最多二分 20 步，区间宽度达到上端的 0.5% 时提前停止。"
        "在校准可行候选中选平均报价最低的乘子。\n"
        "v0.1-shift 由 OOF 重算。v0.2b、v0.2c-q25 验证分及同下界历史报价来自 v02_summary.txt。"
        "历史折均值直接沿用原表精度。\n"
        f"使用 {'Numba' if FAST_STATS is not None else 'NumPy'} 扫描候选报价。\n"
    )
    sections, results = [header], []
    print(header, end="", flush=True)
    for fold in get_rolling_folds():
        print(f"正在校准 Fold {fold.number}…", flush=True)
        block = io.StringIO()
        with redirect_stdout(block):
            results.append(evaluate_fold(fold, history[fold.number], old_quotes[fold.number],
                                         old_means[fold.number]))
        sections.append(block.getvalue())
        print(sections[-1], end="", flush=True)

    block = io.StringIO()
    with redirect_stdout(block):
        avg = dict(old_averages)
        for method in (BASELINE, *METHODS):
            avg[method] = {key: np.mean([scores[method][key] for scores, _ in results])
                           for key in SCORE_COLUMNS}
        winner = min(METHODS, key=lambda name: avg[name]["A"])
        print("\n## 两折横向对比（等权平均，分数越低越好）\n")
        keys = SCORE_COLUMNS[:5]
        print_table(("方案", "Fold 1 A", "Fold 2 A", *keys), (
            (name, *(f"{scores[name]['A']:.6f}" for scores, _ in results),
             *(f"{average[k]:.6f}" for k in keys))
            for name, average in avg.items()
        ))
        print(f"\n平均 A 最低的 v0.2d 版本为 {winner}，六个方案中最低的是 "
              f"{min(avg, key=lambda name: avg[name]['A'])}。")
        print(f"\n## {winner} 逐服务商验证诊断\n")
        print_table(("fold", CARRIER, "count", "mean_y", "mean_T", "mean_diff", "准时率",
                     "严重超时率", "pen_ontime", "pen_severe"), (
            (fold, row.lgs_company_nm, f"{row.count:,}", f"{row.mean_y:.6f}", f"{row.mean_T:.6f}",
             f"{row.mean_diff:+.6f}", f"{row.ontime_rate:.6%}", f"{row.severe_rate:.6%}",
             f"{row.pen_ontime:.6f}", f"{row.pen_severe:.6f}")
            for fold, (_, diagnostic) in enumerate(results, 1)
            for row in diagnostic[winner].itertuples(index=False)
        ))
        print()
        print_peak_memory()
        print(f"校准与评分用时 {perf_counter() - started:.1f} 秒。")
    sections.append(block.getvalue())
    print(sections[-1], end="", flush=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT_DIR, prefix=".v02d_summary-") as tmp:
        report = Path(tmp) / SUMMARY.name
        report.write_text("".join(sections), encoding="utf-8")
        report.replace(SUMMARY)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    run()

"""从预测缓存拟合四种报价方案，在完全独立的滚动验证窗评分。"""

from __future__ import annotations

import gc
import io
import sys
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from configs.paths import OOF_DIR, OUTPUT_DIR
from src.cv import get_rolling_folds
from src.metrics import compute_f4_score, per_lsp_diagnostics
from src.models.lgb_baseline import CARRIER, SCORE_COLUMNS, TARGET, numpy_column, print_table
from src.models.lgb_quantile import (
    CALIB_CACHE, CENSOR_HEADERS, QUANTILES, Q_COLUMNS, VAL_CACHE, censor_rows,
)

BASELINE = "v0.1-shift"
METHODS = ("v0.2a", "v0.2b", "v0.2c-q50", "v0.2c-q25")
BASELINE_OOF = OOF_DIR / "lgb_baseline_v01.parquet"
SUMMARY = OUTPUT_DIR / "v02_summary.txt"
GRID_SIZE = 40
MULTIPLIERS = (0.0, 16.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0, 65536.0)


@dataclass(frozen=True)
class Targets:
    ontime: float
    severe: float

    @classmethod
    def for_count(cls, count: int) -> Targets:
        on_se = np.sqrt(0.90 * 0.10 / count)
        sev_se = np.sqrt(0.03 * 0.97 / count)
        return cls(min(0.95, 0.908 + 1.5 * on_se), max(0.008, 0.022 - 1.5 * sev_se))

    def meets(self, ontime: float, severe: float) -> bool:
        return ontime >= self.ontime and severe <= self.severe


def rates(y: np.ndarray, offers: np.ndarray) -> tuple[float, float]:
    """与官方评分一致，恰好晚 24 小时不算严重超时。"""
    return np.mean(y <= offers), np.mean(y - offers > 24.0)


def fit_mean_shift(y: np.ndarray, mean: np.ndarray, target: Targets) -> float:
    residual = y - mean
    n = residual.size
    on_rank = int(np.ceil(n * target.ontime)) - 1
    sev_rank = n - int(np.floor(n * target.severe)) - 1
    residual.partition((on_rank, sev_rank))
    return float(max(residual[on_rank], residual[sev_rank] - 24.0)) + 1e-9


def q_matrix(table) -> np.ndarray:
    return np.column_stack([numpy_column(table, name) for name in Q_COLUMNS])


def left_knot(q: np.ndarray, floor: np.ndarray) -> np.ndarray:
    return np.maximum(floor, q[:, 0] - np.float32(0.8) * (q[:, 1] - q[:, 0]))


def quantile_at(q: np.ndarray, floor: np.ndarray, alpha: float) -> np.ndarray:
    """分段线性插值，尾部使用末两点斜率，左尾向 q01 延伸。"""
    if alpha < QUANTILES[0]:
        low = left_knot(q, floor)
        result = low + np.float32((alpha - .01) / .14) * (q[:, 0] - low)
        return np.maximum(result, floor)
    upper = int(np.clip(np.searchsorted(QUANTILES, alpha, side="right"), 1, len(QUANTILES) - 1))
    lower = upper - 1
    fraction = np.float32((alpha - QUANTILES[lower]) / (QUANTILES[upper] - QUANTILES[lower]))
    return np.maximum(q[:, lower] + fraction * (q[:, upper] - q[:, lower]), floor)


def min_level(check) -> float | None:
    """在 [0,1] 找最小可行分位水平，返回值始终在可行一侧。"""
    if check(0.0):
        return 0.0
    if not check(1.0):
        return None
    low, high = 0.0, 1.0
    for _ in range(24):
        middle = (low + high) / 2
        if check(middle):
            high = middle
        else:
            low = middle
    return high


def quantile_quotes(q: np.ndarray, floor: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    return np.maximum(quantile_at(q, floor, alpha), quantile_at(q, floor, beta) - 24.0)


def fit_levels(q, floor, y, target: Targets):
    alpha_on = min_level(lambda a: np.mean(y <= quantile_at(q, floor, a)) >= target.ontime)
    beta_sev = min_level(lambda b: np.mean(y - (quantile_at(q, floor, b) - 24) > 24)
                         <= target.severe)
    maximum = quantile_quotes(q, floor, 1.0, 1.0)
    if not target.meets(*rates(y, maximum)):
        return (1.0, 1.0), maximum, "最大分位报价仍不达标"

    best_params, best_quotes, best_mean = (1.0, 1.0), maximum, float(maximum.mean())
    tested = set()

    def try_alpha(alpha):
        nonlocal best_params, best_quotes, best_mean
        if alpha in tested:
            return
        tested.add(alpha)
        on_branch = quantile_at(q, floor, alpha)

        def meets(beta):
            offer = np.maximum(on_branch, quantile_at(q, floor, beta) - 24.0)
            return target.meets(*rates(y, offer))

        beta = min_level(meets)
        if beta is not None:
            offer = np.maximum(on_branch, quantile_at(q, floor, beta) - 24.0)
            average = float(offer.mean(dtype=np.float64))
            if average < best_mean:
                best_params, best_quotes, best_mean = (alpha, beta), offer, average

    for alpha in (*np.linspace(0, 1, 11), alpha_on, beta_sev):
        if alpha is not None:
            try_alpha(float(alpha))
    for width in (0.10, 0.02, 0.004):
        center = best_params[0]
        for alpha in np.linspace(max(0.0, center - width), min(1.0, center + width), 7):
            try_alpha(float(alpha))
    # 固定已选 beta，再沿 alpha 向下收紧到可行边界。
    beta = best_params[1]
    severe_branch = quantile_at(q, floor, beta) - 24.0
    alpha = min_level(lambda a: target.meets(
        *rates(y, np.maximum(quantile_at(q, floor, a), severe_branch)),
    ))
    if alpha is not None:
        best_params = (alpha, beta)
        best_quotes = quantile_quotes(q, floor, alpha, beta)
    return best_params, best_quotes, "达标"


def conditional_cdf(prices: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """累加各分位区间的概率质量。相同的分位点按点质量处理。"""
    # 延长最后一段到概率 1，使非重合的 q998 点仍对应 0.998。
    end = knots[:, -1:] + np.float32(.25) * (knots[:, -1:] - knots[:, -2:-1])
    knots = np.concatenate([knots, end], axis=1)
    levels = (.01, *QUANTILES, .998, 1.0)
    result = (prices >= knots[:, :1]).astype(np.float32) * np.float32(levels[0])
    for i, (left_p, right_p) in enumerate(zip(levels, levels[1:])):
        left, right = knots[:, i:i + 1], knots[:, i + 1:i + 2]
        width = right - left
        progress = (prices - left) / np.where(width == 0, np.float32(1.0), width)
        np.clip(progress, 0, 1, out=progress)
        np.copyto(progress, prices >= right, where=(width == 0))
        result += np.float32(right_p - left_p) * progress
    np.copyto(result, np.float32(1.0), where=(prices >= knots[:, -1:]))
    return result


class OfferGrid:
    def __init__(self, q: np.ndarray, floor: np.ndarray, minimum: float, grid_size: int = GRID_SIZE):
        low = quantile_at(q, floor, minimum)
        high = np.maximum(q[:, -1], q[:, -2] + 48.0)
        fractions = np.linspace(0, 1, grid_size, dtype=np.float32)
        self.prices = low[:, None] + (high - low)[:, None] * fractions[None, :]
        self.prices[:, -1] = high
        self.miss = np.empty_like(self.prices)
        self.severe = np.empty_like(self.prices)
        for start in range(0, len(q), 16384):
            chunk = slice(start, start + 16384)
            quantiles = q[chunk]
            rhs = quantiles[:, -1] + 1.5 * (quantiles[:, -1] - quantiles[:, -2])
            knots = np.column_stack([left_knot(quantiles, floor[chunk]), quantiles, rhs])
            offers = self.prices[chunk]
            self.miss[chunk] = 1.0 - conditional_cdf(offers, knots)
            self.severe[chunk] = 1.0 - conditional_cdf(offers + 24.0, knots)
        self.work = np.empty_like(self.prices)
        self.temp = np.empty_like(self.prices)
        self.rows = np.arange(len(q))

    def select(self, lam: float, mu: float) -> np.ndarray:
        # 加上每行共同的常数 lambda，避免大乘子时的浮点抵消。
        np.multiply(self.miss, lam, out=self.work)
        self.work += self.prices
        if mu:
            np.multiply(self.severe, mu, out=self.temp)
            self.work += self.temp
        indices = self.work.argmin(axis=1)
        return self.prices[self.rows, indices]


def fit_multipliers(grid: OfferGrid, y: np.ndarray, target: Targets):
    upper_on, upper_sev = rates(y, grid.prices[:, -1])
    upper_feasible = target.meets(upper_on, upper_sev)
    best = None
    best_params, best_quotes = (0.0, 0.0), None
    tested = set()

    def try_pair(lam, mu):
        nonlocal best, best_params, best_quotes
        if (lam, mu) in tested:
            return
        tested.add((lam, mu))
        offer = grid.select(lam, mu)
        on, sev = rates(y, offer)
        avg = offer.mean(dtype=np.float64)
        gap = max(0.0, target.ontime - on) + max(0.0, sev - target.severe)
        key = (gap, avg)
        if best is None or key < best:
            best, best_params, best_quotes = key, (lam, mu), offer

    for lam in MULTIPLIERS:
        for mu in MULTIPLIERS:
            try_pair(lam, mu)
    # 当上界可行却没有找到可行乘子时，补试更高的风险价格。
    if best[0] > 0 and upper_feasible:
        for scale in (262144.0, 1048576.0):
            for other in (*MULTIPLIERS, scale):
                try_pair(scale, other)
                try_pair(other, scale)
    for step in (.5, .25):
        lam0, mu0 = best_params
        lambdas = [lam0 * 4**shift for shift in (-step, 0, step)] if lam0 else [0.0, 16 * step]
        mus = [mu0 * 4**shift for shift in (-step, 0, step)] if mu0 else [0.0, 16 * step]
        for lam in lambdas:
            for mu in mus:
                try_pair(lam, mu)
    if best[0] == 0:
        status = "达标"
    elif upper_feasible:
        status = "搜索未找到可行乘子，采用约束缺口最小解"
    else:
        status = f"候选上界不可行（准时 {upper_on:.4%}，严重超时 {upper_sev:.4%}），采用约束缺口最小解"
    return best_params, best_quotes, status


def print_scores(results):
    print_table(("方案", *SCORE_COLUMNS), (
        (name, *(f"{score[key]:.6f}" for key in SCORE_COLUMNS))
        for name, score in results.items()
    ))


def fit_fold(calib, val):
    carriers = numpy_column(calib, CARRIER)
    censored = numpy_column(calib, "is_censored")
    observed = numpy_column(calib, "y_obs")
    imputed = numpy_column(calib, "y_calib_imputed")
    elapsed = numpy_column(calib, "elapsed_at_split")
    assert np.array_equal(np.isnan(observed), censored)
    assert np.array_equal(imputed[~censored], observed[~censored])
    assert np.all(imputed[censored] >= elapsed[censored] + 24.0)
    print("\n右删失补全对校准集分位数的影响（小时）\n")
    print_table(CENSOR_HEADERS, censor_rows(carriers, censored, observed, imputed))

    calib_q, val_q = q_matrix(calib), q_matrix(val)
    assert np.all(np.diff(calib_q, axis=1) >= 0) and np.all(np.diff(val_q, axis=1) >= 0)
    calib_floor = numpy_column(calib, "pay_to_issue") + np.float32(1)
    val_floor = numpy_column(val, "pay_to_issue") + np.float32(1)
    assert np.all(calib_q[:, 0] >= calib_floor) and np.all(val_q[:, 0] >= val_floor)
    calib_mean = numpy_column(calib, "pred_mean").astype(np.float64)
    val_mean = numpy_column(val, "pred_mean").astype(np.float64)
    val_carriers = numpy_column(val, CARRIER)
    if set(val_carriers) - set(carriers):
        raise ValueError("验证集出现校准集未覆盖的服务商")
    results = {method: np.empty(len(val), dtype=np.float64) for method in METHODS}
    info = []
    sums = dict.fromkeys(METHODS, 0.0)

    for carrier in np.unique(carriers):
        ci, vi = carriers == carrier, val_carriers == carrier
        y = imputed[ci]
        target = Targets.for_count(y.size)
        qa, qv = calib_q[ci], val_q[vi]
        fa, fv = calib_floor[ci], val_floor[vi]

        def record(method, params, a_quotes, v_quotes, status):
            on, sev = rates(y, a_quotes)
            assert (status == "达标") == target.meets(on, sev)
            avg = a_quotes.mean(dtype=np.float64)
            info.append((carrier, method, f"{y.size:,}", f"{target.ontime:.4%}",
                         f"{target.severe:.4%}", ", ".join(f"{p:.6f}" for p in params),
                         f"{on:.4%}", f"{sev:.4%}", f"{avg:.4f}", f"{avg-y.mean():+.4f}", status))
            sums[method] += a_quotes.sum(dtype=np.float64)
            results[method][vi] = v_quotes

        delta = fit_mean_shift(y, calib_mean[ci], target)
        record("v0.2a", (delta,), np.maximum(calib_mean[ci] + delta, fa),
               np.maximum(val_mean[vi] + delta, fv), "达标")
        levels, quote, status = fit_levels(qa, fa, y, target)
        record("v0.2b", levels, quote, quantile_quotes(qv, fv, *levels), status)
        for method, minimum in (("v0.2c-q50", .50), ("v0.2c-q25", .25)):
            grid = OfferGrid(qa, fa, minimum)
            multipliers, quote, status = fit_multipliers(grid, y, target)
            del grid
            val_grid = OfferGrid(qv, fv, minimum)
            val_quote = val_grid.select(*multipliers)
            del val_grid
            record(method, multipliers, quote, val_quote, status)
        gc.collect()

    print("\n校准集拟合参数与可行性\n")
    print_table((CARRIER, "方案", "样本数", "目标准时", "目标严重超时", "拟合参数", "校准准时",
                 "校准严重超时", "calib mean_T", "calib mean_T − mean_y", "状态"), info)
    print("\n全局校准平均报价与补全标签均值的差（小时）\n")
    print_table(("方案", "calib mean_T", "calib mean_y", "差值"), (
        (method, f"{total/len(calib):.6f}", f"{imputed.mean():.6f}",
         f"{total/len(calib)-imputed.mean():+.6f}") for method, total in sums.items()
    ))
    return results


def evaluate_fold(fold):
    scope = [("fold", "=", fold.number)]
    calib = pq.read_table(CALIB_CACHE, filters=scope)
    val = pq.read_table(VAL_CACHE, filters=scope, columns=["pkg_no", CARRIER, "pay_to_issue",
                                                       "pred_mean", *Q_COLUMNS])
    print(f"\n## Fold {fold.number}（切分 {fold.split_time}，val {len(val):,} 行）")
    predictions = fit_fold(calib, val)
    del calib
    # 校准完成后才加载 val 真值和 v0.1 报价。
    truth = pq.read_table(VAL_CACHE, filters=scope, columns=["pkg_no", TARGET])
    baseline = pq.read_table(BASELINE_OOF, filters=scope, columns=["pkg_no", "pred_raw", "pred_shift"])
    assert truth["pkg_no"].equals(val["pkg_no"]) and baseline["pkg_no"].equals(val["pkg_no"])
    y, carriers = numpy_column(truth, TARGET), numpy_column(val, CARRIER)
    mean_error = np.max(np.abs(numpy_column(val, "pred_mean") - numpy_column(baseline, "pred_raw")))
    if mean_error > 0.0001:
        raise ValueError(f"Fold {fold.number} 均值模型偏离 v0.1，最大差 {mean_error:.6g} 小时")
    print(f"\n缓存 pred_mean 与 v0.1 raw 最大差 {mean_error:.8f} 小时（float32 缓存舍入）。")
    offers = {BASELINE: numpy_column(baseline, "pred_shift"), **predictions}
    scores = {name: compute_f4_score(carriers, y, offer) for name, offer in offers.items()}
    diagnostics = {name: per_lsp_diagnostics(carriers, y, offer) for name, offer in offers.items()}
    print("\n验证集总分\n")
    print_scores(scores)
    return scores, diagnostics


def run() -> None:
    args = (CALIB_CACHE, VAL_CACHE, BASELINE_OOF)
    for path in args:
        if not path.is_file():
            raise FileNotFoundError(path)
    started = perf_counter()
    sections, fold_results = ["# F4 v0.2 条件分布与校准消融\n"], []
    sections.append(
        "\n各折复用 v0.1 的 25 维特征和切分。分位数模型只用切分前已签收标签训练与早停。"
        "\n右删失补全只使用同折训练集历史尾部及校准样本在切分时的已耗时下界。"
        "\n拟合参数依次为 delta、(alpha, beta)、(lambda, mu)。c 方案使用 40 点报价网格。"
        "\n如报价或乘子搜索无可行解，保留并标记当前方法约束缺口最小的搜索结果。\n"
    )
    print("".join(sections), end="", flush=True)
    for fold in get_rolling_folds():
        print(f"正在拟合 Fold {fold.number} 的四种校准方案。", flush=True)
        block = io.StringIO()
        with redirect_stdout(block):
            fold_results.append(evaluate_fold(fold))
        sections.append(block.getvalue())
        print(sections[-1], end="", flush=True)
        gc.collect()

    block = io.StringIO()
    with redirect_stdout(block):
        avg = {
            method: {key: float(np.mean([scores[method][key] for scores, _ in fold_results]))
                     for key in SCORE_COLUMNS}
            for method in (BASELINE, *METHODS)
        }
        winner = min(METHODS, key=lambda method: avg[method]["A"])
        overall = min(avg, key=lambda method: avg[method]["A"])
        print("\n## 两折横向对比\n")
        print_table(("方案", "Fold 1 A", "Fold 2 A", *SCORE_COLUMNS), (
            (name, *(f"{score[name]['A']:.6f}" for score, _ in fold_results),
             *(f"{averages[key]:.6f}" for key in SCORE_COLUMNS))
            for name, averages in avg.items()
        ))
        print(f"\nv0.2 中两折平均严格版 A 最低：{winner}。含 v0.1 的比较中最低：{overall}。")
        print(f"\n## {winner} 两折逐服务商诊断\n")
        headers = ("fold", CARRIER, "count", "mean_y", "mean_T", "mean_diff", "准时率", "严重超时率",
                   "pen_ontime", "pen_severe")
        rows = []
        for fold, (_, diagnostics) in enumerate(fold_results, 1):
            for row in diagnostics[winner].itertuples(index=False):
                rows.append((fold, row.lgs_company_nm, f"{row.count:,}", f"{row.mean_y:.6f}",
                             f"{row.mean_T:.6f}", f"{row.mean_diff:+.6f}", f"{row.ontime_rate:.4%}",
                             f"{row.severe_rate:.4%}", f"{row.pen_ontime:.6f}", f"{row.pen_severe:.6f}"))
        print_table(headers, rows)
        print(f"\n校准与评分用时 {perf_counter() - started:.1f} 秒。")
    sections.append(block.getvalue())
    print(sections[-1], end="", flush=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT_DIR, prefix=".v02_summary-") as tmp:
        stage = Path(tmp) / SUMMARY.name
        stage.write_text("".join(sections), encoding="utf-8")
        stage.replace(SUMMARY)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    run()

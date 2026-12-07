"""用 v0.4 的缓存预测检验生存校准和拥堵漂移先验。"""

from __future__ import annotations

import io
import sys
from contextlib import redirect_stdout
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from configs.paths import OUTPUT_DIR, TRAIN_PARQUET
from src.calibration import quantile_opt_v2 as fine
from src.calibration.quantile_opt import OfferGrid, Targets, q_matrix, rates
from src.calibration.weight_aware_opt import (
    LAMBDA_GRID, MU_GRID, ConstrainedDrift, expected_penalties, local_axis, search_grid,
)
from src.cv import get_rolling_folds
from src.metrics import compute_f4_score, per_lsp_diagnostics
from src.models.cb_quantile_v04 import (
    CB_CALIB, CB_VAL, LGB_CALIB, LGB_VAL, Q_COLUMNS, blend, choose_weight, read_cache,
)
from src.models.lgb_baseline import (
    CARRIER, ONE_HOUR, SCORE_COLUMNS, TARGET, numpy_column, print_peak_memory, print_table,
)

SUMMARY = OUTPUT_DIR / "v041_summary.txt"
SIGMA0 = 0.016
GAMMAS = (0.0, 0.10, 0.20, 0.30)
SAFE = Targets(ontime=0.905, severe=0.028)
REFERENCE = (80.317284, 89.826012, 85.071648)
EPSILON = 1e-9
TEST_SPLIT = np.datetime64("2026-09-21")


def scenario_name(km, gamma):
    name = "v0.4.1-km" if km else "v0.4.1"
    return f"{name}-cong-g{round(gamma * 100):02d}" if gamma else (
        name if km else "v0.4-base"
    )


@dataclass(frozen=True)
class SurvivalCurve:
    times: np.ndarray
    survival: np.ndarray

    @classmethod
    def fit(cls, duration, event):
        assert np.isfinite(duration).all() and len(duration)
        times, first = np.unique(duration, return_inverse=True)
        counts = np.bincount(first)
        deaths = np.bincount(first[event], minlength=len(times))
        at_risk = len(duration) - np.r_[0, np.cumsum(counts[:-1])]
        # 并列的签收和删失同时进入该时点的风险集，乘积只在签收时下降。
        steps = deaths > 0
        return cls(times[steps], np.r_[1.0, np.cumprod(1.0 - deaths[steps] / at_risk[steps])])

    def at(self, t):
        return self.survival[np.searchsorted(self.times, t, side="right")]

    def quantile(self, probability):
        hits = np.flatnonzero(self.survival[1:] <= 1.0 - probability)
        return f"{self.times[hits[0]]:.6f}" if hits.size else "未达到"

    def conditional(self, elapsed, offer):
        se = self.at(elapsed)
        valid = se > EPSILON
        denominator = np.where(valid, se, 1.0)
        severe_limit = offer + 24.0
        # 条件分布不可识别时保留最保守的准时与严重超时概率。
        on = np.where(valid & (offer > elapsed), 1.0 - self.at(offer) / denominator, 0.0)
        severe = np.where(valid & (severe_limit > elapsed),
                          self.at(severe_limit) / denominator, 1.0)
        return np.clip(on, 0.0, 1.0), np.clip(severe, 0.0, 1.0)


def read_survival(fold, calib):
    history = pq.read_table(
        TRAIN_PARQUET, columns=["pkg_no", CARRIER, "pay_time", "sign_time"],
        filters=[("pay_time", ">=", fold.train_start.astype("datetime64[ms]").item()),
                 ("pay_time", "<", fold.calib_end.astype("datetime64[ms]").item())],
        use_threads=False,
    )
    pay = numpy_column(history, "pay_time")
    sign = numpy_column(history, "sign_time")
    event = sign < fold.split_time
    elapsed = (fold.split_time - pay) / ONE_HOUR
    duration = np.where(event, (sign - pay) / ONE_HOUR, elapsed)
    carrier = numpy_column(history, CARRIER)
    calib_mask = pay >= fold.calib_start
    assert history.filter(calib_mask).select(["pkg_no", CARRIER, "pay_time"]).equals(
        calib.select(["pkg_no", CARRIER, "pay_time"])
    ), "原始校准包裹与缓存行序不一致"
    censored = ~event[calib_mask]
    np.testing.assert_array_equal(censored, numpy_column(calib, "is_censored"))
    np.testing.assert_array_equal(elapsed[calib_mask], numpy_column(calib, "elapsed_at_split"))
    return ({g: SurvivalCurve.fit(duration[carrier == g], event[carrier == g])
             for g in np.unique(carrier)}, censored, elapsed[calib_mask])


def congestion_snapshot(data, train_start, calib_start, split):
    pay, accept, outsend, carrier = data
    allowed = (pay >= train_start) & (pay < split)
    train = allowed & (pay < calib_start)
    day = pay.astype("datetime64[D]")
    # 截点前可见的支付前异常从对应指标分母剔除；缺失事件仍保留在分母。
    bad_accept = accept < pay
    bad_outsend = outsend < pay
    accept_known = (accept < split) & ~bad_accept
    outsend_known = (outsend < split) & ~bad_outsend
    groups = {g: carrier == g for g in np.unique(carrier[allowed])}
    assert len(groups) == 8
    counts = {}
    for metric, days, valid in (
        ("not_acc", range(3, 8), ~bad_accept),
        ("in_transit", range(5, 9), ~(bad_accept | bad_outsend)),
    ):
        for k in days:
            horizon = pay + np.timedelta64(k, "D")
            past = train & valid & (horizon < split)
            recent = allowed & valid & (day == split - np.timedelta64(k, "D"))
            accepted_by_age = accept_known & (accept <= horizon)
            if metric == "not_acc":
                past_state = ~accepted_by_age
                recent_state = ~accept_known
            else:
                past_state = accepted_by_age & ~(outsend_known & (outsend <= horizon))
                recent_state = accept_known & ~outsend_known
            for g, group in groups.items():
                bp, cp = past & group, recent & group
                nb, nc = int(bp.sum()), int(cp.sum())
                assert nb > 0 and nc > 0, (split, metric, g, k, nb, nc)
                base = np.count_nonzero(bp & past_state) / nb
                curr = np.count_nonzero(cp & recent_state) / nc
                counts[g, metric, k] = (nb, nc, base, curr, max(0.0, curr - base))
    excess = {
        g: tuple(np.mean([row[-1] for (carrier_id, metric_id, _), row in counts.items()
                         if carrier_id == g and metric_id == metric])
                 for metric in ("not_acc", "in_transit"))
        for g in groups
    }
    return counts, excess


def print_snapshot(label, train_start, calib_start, split, snapshot):
    counts, excess = snapshot
    print(f"\n## {label} 拥堵快照 {split} 00:00:00，历史支付窗 [{train_start}, {calib_start})\n")
    print_table((CARRIER, "指标", "k", "base n", "curr n", "base", "curr", "正部"), (
        (*key, *row[:2], *(f"{value:.6%}" for value in row[2:]))
        for key, row in sorted(counts.items())
    ))
    print()
    print_table((CARRIER, "excess_not_acc", "excess_in_transit", "c_g", "σ g10", "σ g20", "σ g30"), (
        (g, f"{a:.6%}", f"{b:.6%}", f"{max(a, b):.6f}",
         *(f"{min(0.080, SIGMA0 + gamma * max(a, b)):.6f}" for gamma in GAMMAS[1:]))
        for g, (a, b) in excess.items()
    ))


def km_scan(base, miss_severe, prices, y, censored_index, on, severe, mu):
    """报价仍取原网格代价最小点，只替换校准集概率。"""
    sum_on, sum_severe, total = 0.0, 0.0, 0.0
    for row in fine.prange(len(y)):
        best = 0
        cost = base[row, 0] + mu * miss_severe[row, 0]
        for i in range(1, prices.shape[1]):
            candidate = base[row, i] + mu * miss_severe[row, i]
            if candidate < cost:
                best, cost = i, candidate
        offer = np.float64(prices[row, best])
        total += offer
        index = censored_index[row]
        if index >= 0:
            sum_on += on[index, best]
            sum_severe += severe[index, best]
        else:
            sum_on += y[row] <= offer
            sum_severe += y[row] - offer > 24.0
    return sum_on / len(y), sum_severe / len(y), total / len(y)


KM_SCAN = fine.njit(parallel=True)(km_scan) if fine.FAST_STATS is not None else km_scan


def km_rates(y, censored, elapsed, curve, offers):
    p_on, p_sev = curve.conditional(elapsed[censored], offers[censored].astype(np.float64))
    signed = ~censored
    return ((np.count_nonzero(y[signed] <= offers[signed]) + p_on.sum()) / len(y),
            (np.count_nonzero(y[signed] - offers[signed] > 24.0) + p_sev.sum()) / len(y))


def search_km(grid, y, censored, elapsed, curve, weight, drifts):
    index = np.full(len(y), -1, dtype=np.int32)
    index[censored] = np.arange(censored.sum(), dtype=np.int32)
    on, severe = curve.conditional(elapsed[censored, None], grid.prices[censored].astype(np.float64))
    trials = {}
    fixed_lambda = None

    def assess(lam, mu):
        nonlocal fixed_lambda
        key = float(lam), float(mu)
        if key not in trials:
            if lam != fixed_lambda:
                np.multiply(grid.miss, lam, out=grid.work)
                grid.work += grid.prices
                fixed_lambda = lam
            stats = KM_SCAN(grid.work, grid.severe, grid.prices, y, index, on, severe, np.float32(mu))
            trials[key] = fine.Trial(*key, *stats)
        return trials[key]

    def best(candidates, drift):
        feasible = [t for t in candidates if t.meets(SAFE)]
        if not feasible:
            upper = km_rates(y, censored, elapsed, curve, grid.prices[:, -1])
            raise ValueError(f"KM 网格内无满足硬红线的候选，全取报价上界的指标={upper}")
        stats = np.array([(t.ontime, t.severe, t.mean) for t in feasible])
        penalties = expected_penalties(stats[:, 0], stats[:, 1], len(y), drift)
        loss = weight * stats[:, 2] + penalties[0] + penalties[1]
        return min(zip(loss, feasible), key=lambda item: (
            item[0], item[1].mean, item[1].lam, item[1].mu
        ))[1]

    coarse = [assess(lam, mu) for lam in LAMBDA_GRID for mu in MU_GRID]
    winners, error = {}, 0.0
    for drift in set(drifts):
        chosen = best(coarse, drift)
        lambdas, mus = LAMBDA_GRID, MU_GRID
        for _ in range(2):
            lambdas = local_axis(lambdas, chosen.lam)
            mus = local_axis(mus, chosen.mu)
            chosen = best([assess(lam, mu) for lam in lambdas for mu in mus], drift)
        offers = grid.select(chosen.lam, chosen.mu)
        direct = (*km_rates(y, censored, elapsed, curve, offers), offers.mean(dtype=np.float64))
        diff = np.max(np.abs(np.asarray(direct) - (chosen.ontime, chosen.severe, chosen.mean)))
        assert diff <= EPSILON and chosen.meets(SAFE), (chosen, direct, diff)
        error = max(error, diff)
        winners[drift] = chosen
    return winners, len(trials), error


def search_boundary(trial):
    flags = []
    for name, value, initial in (("λ", trial.lam, LAMBDA_GRID), ("μ", trial.mu, MU_GRID)):
        if value == initial[0]:
            flags.append(f"{name}=0")
        if value >= initial[-1]:
            flags.append(f"{name}≥粗网格上界")
    return "、".join(flags) or "内部"


def price_edges(grid, offers):
    return tuple(f"{np.mean(offers == grid.prices[:, j]):.6%}" for j in (0, -1))


def evaluate_fold(fold, snapshot):
    weight = choose_weight(fold)
    assert weight == (0.6, 0.4)[fold.number - 1]
    ids = ["pkg_no", CARRIER, "pay_to_issue"]
    cal_fields = [*ids, "pay_time", "y_calib_imputed", "y_obs", "is_censored", "elapsed_at_split"]
    calib = read_cache(CB_CALIB, fold, [*cal_fields, *Q_COLUMNS])
    val = read_cache(CB_VAL, fold, [*ids, *Q_COLUMNS])
    lgb_cal = read_cache(LGB_CALIB, fold, [*cal_fields, *Q_COLUMNS])
    lgb_val = read_cache(LGB_VAL, fold, [*ids, *Q_COLUMNS])
    assert calib.select([*ids, "pay_time"]).equals(lgb_cal.select([*ids, "pay_time"]))
    for field in ("y_calib_imputed", "y_obs", "is_censored", "elapsed_at_split"):
        np.testing.assert_array_equal(numpy_column(calib, field), numpy_column(lgb_cal, field),
                                      err_msg=f"缓存校准字段 {field} 不一致")
    assert val.select(ids).equals(lgb_val.select(ids))
    cq, vq = (blend(q_matrix(lgb), q_matrix(cb), weight)
              for lgb, cb in ((lgb_cal, calib), (lgb_val, val)))
    del lgb_cal, lgb_val
    curves, censored, elapsed = read_survival(fold, calib)
    observed = numpy_column(calib, "y_obs")
    imputed = numpy_column(calib, "y_calib_imputed")
    assert np.isfinite(observed[~censored]).all()
    assert np.isnan(observed[censored]).all() and np.isfinite(imputed).all()
    np.testing.assert_array_equal(observed[~censored], imputed[~censored])
    cg, vg = (numpy_column(table, CARRIER) for table in (calib, val))
    cf, vf = (numpy_column(table, "pay_to_issue") + np.float32(1.0) for table in (calib, val))
    excess = snapshot[1]
    groups = np.unique(cg)
    np.testing.assert_array_equal(groups, np.unique(vg))
    assert set(groups) == set(excess)
    offers = {scenario_name(km, gamma): np.empty(len(val), dtype=np.float32)
              for km in (False, True) for gamma in GAMMAS}
    km_rows, calibration_rows = [], []
    for g in groups:
        ci, vi = cg == g, vg == g
        curve, c, e, y = curves[g], censored[ci], elapsed[ci], observed[ci]
        drifts = {gamma: min(0.080, SIGMA0 + gamma * max(excess[g])) for gamma in GAMMAS}
        constrained = {d: ConstrainedDrift(d, SAFE) for d in drifts.values()}
        grid = OfferGrid(cq[ci], cf[ci], 0.25, grid_size=fine.GRID_SIZE)
        carrier_weight = ci.sum() / len(calib)
        print(f"Fold {fold.number} {g} 搜索，calib {ci.sum():,} 件", file=sys.stderr, flush=True)
        original, base_count = search_grid(grid, imputed[ci], carrier_weight, constrained.values())
        km, km_count, diff = search_km(grid, y, c, e, curve, carrier_weight, drifts.values())
        upper = grid.prices[:, -1]
        km_rows.append((
            g, ci.sum(), c.sum(), f"{c.mean():.6%}", np.count_nonzero(curve.at(e[c]) <= EPSILON),
            curve.quantile(.90), curve.quantile(.97), f"{np.quantile(imputed[ci], .97):.6f}",
            *(f"{v:.6%}" for v in (*rates(imputed[ci], upper), *km_rates(y, c, e, curve, upper))),
            base_count, km_count, f"{diff:.3e}",
        ))
        trials = {(use_km, gamma): km[d] if use_km else original[constrained[d]].trial
                  for use_km in (False, True) for gamma, d in drifts.items()}
        calib_edges = {key: price_edges(grid, grid.select(t.lam, t.mu)) for key, t in trials.items()}
        del grid
        grid = OfferGrid(vq[vi], vf[vi], 0.25, grid_size=fine.GRID_SIZE)
        for (use_km, gamma), t in trials.items():
            name = scenario_name(use_km, gamma)
            assert t.meets(SAFE)
            quote = grid.select(t.lam, t.mu)
            offers[name][vi] = quote
            calibration_rows.append((
                name, g, f"{drifts[gamma]:.6f}", f"{t.lam:.6f}", f"{t.mu:.6f}",
                f"{t.ontime:.6%}", f"{t.severe:.6%}", f"{t.mean:.6f}", search_boundary(t),
                *calib_edges[use_km, gamma], *price_edges(grid, quote),
            ))
        del grid
    print("\n### KM 拟合及网格复核\n")
    print_table((CARRIER, "calib n", "删失 n", "删失率", "回退 n", "KM P90 h", "KM P97 h",
                 "原补全 calib P97 h", "上界原准时", "上界原严重", "上界 KM 准时", "上界 KM 严重",
                 "原候选数", "KM 候选数", "KM 直接重算最大误差"), km_rows)
    print("\n### 全部方案校准选择与报价边界\n")
    print_table(("方案", CARRIER, "σ", "λ", "μ", "calib 准时", "calib 严重", "calib mean_T",
                 "乘子边界", "calib 下界", "calib 上界", "val 下界", "val 上界"), calibration_rows)
    # 外层真值只在所有候选已定后读入。
    truth = read_cache(CB_VAL, fold, ["pkg_no", TARGET])
    assert val["pkg_no"].equals(truth["pkg_no"])
    y = numpy_column(truth, TARGET)
    scores = {name: compute_f4_score(vg, y, quote) for name, quote in offers.items()}
    diagnostics = {name: per_lsp_diagnostics(vg, y, quote) for name, quote in offers.items()}
    error = scores["v0.4-base"]["A"] - REFERENCE[fold.number - 1]
    assert abs(error) < 1e-5, (fold.number, error, scores["v0.4-base"])
    print(f"\nFold {fold.number} v0.4-base 复现误差（实测 − 参考） {error:+.9g}。")
    print_table(("方案", *SCORE_COLUMNS), (
        (name, *(f"{score[key]:.6f}" for key in SCORE_COLUMNS)) for name, score in scores.items()
    ))
    return scores, diagnostics


def summarize(results):
    score_keys = ("A", "ME", "pen_ontime", "pen_severe", "B")
    scores = [score for score, _ in results]
    means = {name: {key: np.mean([fold[name][key] for fold in scores]) for key in score_keys}
             for name in scores[0]}
    error = means["v0.4-base"]["A"] - REFERENCE[2]
    assert abs(error) < 1e-5, error
    winner = min(means, key=lambda name: means[name]["A"])
    print("\n## 两折等权均值，A 越低越好\n")
    print_table(("方案", "Fold 1 A", "Fold 2 A", *(f"均值 {key}" for key in score_keys)), (
        (name, *(f"{fold[name]['A']:.6f}" for fold in scores),
         *(f"{row[key]:.6f}" for key in score_keys))
        for name, row in means.items()
    ))
    print(f"\n基线均值复现误差（实测 − 参考） {error:+.9g}。")
    print(f"双折验证中均值 A 最低为 {winner}，该排序为本次消融的观察结果。")
    for name in dict.fromkeys(("v0.4-base", "v0.4.1-km", winner)):
        print(f"\n## {name} 两折逐服务商验证诊断\n")
        print_table(("Fold", CARRIER, "n", "mean_y h", "mean_T h", "mean_diff h",
                     "准时率", "严重超时率", "pen_ontime", "pen_severe"), (
            (fold, row.lgs_company_nm, row.count, f"{row.mean_y:.6f}", f"{row.mean_T:.6f}",
             f"{row.mean_diff:+.6f}", f"{row.ontime_rate:.6%}", f"{row.severe_rate:.6%}",
             f"{row.pen_ontime:.6f}", f"{row.pen_severe:.6f}")
            for fold, (_, diagnostic) in enumerate(results, 1)
            for row in diagnostic[name].itertuples(index=False)
        ))


def run():
    start = perf_counter()
    if fine.FAST_STATS is not None:
        fine.set_num_threads(min(fine.config.NUMBA_NUM_THREADS, 8))
    report = io.StringIO()
    with redirect_stdout(report):
        print("# F4 v0.4.1 零重训消融\n")
        print("预测仅取缓存。报价沿用 v0.4 的 80 点网格和乘子搜索，按服务商份额加权。")
        print("历史状态按支付后 k×24 小时计算，要求观察终点严格早于截点；"
              "实时状态按截点前 k 天的自然日支付批次计算。")
        print("在途未派送以批次全部有效支付件为分母。相关支付前异常时间戳剔除，"
              "事件缺失保留；各 k 先取超额正部，再等权求均值。")
        print("测试历史支付窗按 Fold 2 的 calib_start 相对截点间隔向前滚动 9 天，"
              "沿用 8 月 1 日作为起点。")
        print("KM 采用右连续阶梯，已签收使用缓存真值，极低条件生存概率回退为准时 0、严重 1；"
              "KM 分位数仅在生存曲线达到相应水平时报告。")
        print("原补全 P97 是校准包裹标签的经验分位数，KM P97 来自 train+calib 支付窗；"
              "两者覆盖的支付窗口见表头和折配置。")
        print("乘子边界按粗网格标注，局部加密允许越过粗上界；"
              "报价边界列为选中首末报价点的包裹比例。")
        folds = get_rolling_folds()
        last = folds[-1]
        test_calib_start = last.calib_start + (TEST_SPLIT - last.split_time)
        cols = ["pay_time", "accept_time", "outsend_time", CARRIER]
        table = pq.read_table(TRAIN_PARQUET, columns=cols, use_threads=False)
        data = tuple(numpy_column(table, name) for name in cols)
        del table
        snapshots = [
            congestion_snapshot(data, fold.train_start, fold.calib_start, fold.split_time)
            for fold in folds
        ]
        test_snapshot = congestion_snapshot(data, last.train_start, test_calib_start, TEST_SPLIT)
        del data
        results = []
        for fold, snapshot in zip(folds, snapshots):
            print_snapshot(f"Fold {fold.number}", fold.train_start, fold.calib_start,
                           fold.split_time, snapshot)
            print(f"\n## Fold {fold.number} KM 支付窗 [{fold.train_start}, {fold.calib_end})")
            results.append(evaluate_fold(fold, snapshot))
        print_snapshot("test_202609", last.train_start, test_calib_start, TEST_SPLIT, test_snapshot)
        summarize(results)
        print()
        print_peak_memory()
        print(f"总耗时 {perf_counter() - start:.2f} 秒。")
    SUMMARY.write_text(report.getvalue(), encoding="utf-8")
    print(report.getvalue(), end="")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
        sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
    run()

"""Evaluate exponential quote tails on cached champion predictions."""

from __future__ import annotations

import io
import sys
from contextlib import redirect_stdout
from time import perf_counter
from unittest.mock import patch

import numpy as np

from src.calibration import biased_drift_opt as bias
from src.calibration.quantile_opt import conditional_cdf, left_knot, quantile_at
from src.models import lgb_quantile_v06 as champion


km, nn = bias.km, bias.nn
SUMMARY = bias.OUTPUT_DIR / "v06_upper_bound_summary.txt"
EXTENSIONS = (0.0, 0.5, 1.0, 1.5, 2.0)
WEIGHTS = ((.30, .20, .50), (.25, .30, .45))
REFERENCE = (77.538934, 81.669139, 79.604036)
PLAIN = km.scenario_name(True, 0.)
TAIL_POINTS = 16
FOCUS = ("LSP_0004", "LSP_0008", "LSP_0001", "LSP_0005")


def original_high(q):
    return np.maximum(q[:, -1], q[:, -2] + 48.)


def tail_survival(times, knots, q99, width):
    in_tail = times > q99
    survival = 1.0 - conditional_cdf(times, knots)
    tail = .01 * np.exp(-np.log(3) * np.maximum(times - q99, 0) / width)
    np.copyto(survival, tail, where=in_tail)
    return survival


class ExtendedGrid(bias.CalibrationGrid):
    def __init__(self, q, floor, ext):
        low = quantile_at(q, floor, .25)
        q99 = q[:, -1]
        width = np.maximum(q99 - q[:, -2], 1.)
        high = q99 + ext * width
        assert np.all(low <= q99) and np.all(high > q99)

        # Keep the full baseline point count below or at q99, then add tail points.
        body = np.linspace(0, 1, km.fine.GRID_SIZE, dtype=np.float32)
        tail = np.linspace(0, 1, TAIL_POINTS + 1, dtype=np.float32)[1:]
        self.prices = np.empty((len(q), len(body) + len(tail)), dtype=np.float32)
        self.prices[:, :len(body)] = low[:, None] + (q99 - low)[:, None] * body
        self.prices[:, len(body) - 1] = q99
        self.prices[:, len(body):] = q99[:, None] + (high - q99)[:, None] * tail
        self.prices[:, -1] = high
        self.miss = np.empty_like(self.prices)
        self.severe = np.empty_like(self.prices)
        for start in range(0, len(q), 16384):
            chunk = slice(start, start + 16384)
            quantiles = q[chunk]
            rhs = quantiles[:, -1] + 1.5 * (quantiles[:, -1] - quantiles[:, -2])
            knots = np.column_stack((left_knot(quantiles, floor[chunk]), quantiles, rhs))
            prices = self.prices[chunk]
            args = (knots, q99[chunk, None], width[chunk, None])
            self.miss[chunk] = tail_survival(prices, *args)
            self.severe[chunk] = tail_survival(prices + 24., *args)
        self.work = np.empty_like(self.prices)
        self.temp = np.empty_like(self.prices)
        self.selection_work = np.empty_like(self.prices)
        self.rows = np.arange(len(q))


def select_quotes(fold, ext, calib, val, cq, vq, observed, censored, elapsed, curves, excess):
    cg, vg = (champion.as_numpy(table, bias.CARRIER) for table in (calib, val))
    cf, vf = (
        champion.as_numpy(table, "pay_to_issue") + np.float32(1)
        for table in (calib, val)
    )
    assert set(np.unique(cg)) == set(np.unique(vg)) == set(curves) == set(excess)
    modes = (champion.BIAS, PLAIN) if ext == 0.0 else (champion.BIAS,)
    offers = {mode: np.empty(len(val), dtype=np.float32) for mode in modes}
    details = {}
    for carrier in sorted(excess):
        ci, vi = cg == carrier, vg == carrier
        c = max(excess[carrier])
        drifts = {champion.BIAS: bias.scenarios(c)[champion.BIAS]}
        if ext == 0.0:
            drifts[PLAIN] = bias.Drift(km.SIGMA0, 0., 0.)
            grid = bias.CalibrationGrid(cq[ci], cf[ci])
        else:
            grid = ExtendedGrid(cq[ci], cf[ci], ext)
        print(f"Fold {fold.number} ext={ext:.1f} {carrier} calib={ci.sum():,}",
              file=sys.stderr, flush=True)
        with patch.object(km, "expected_penalties", bias.drift_penalties):
            trials, count, error = km.search_km(
                grid, observed[ci], censored[ci], elapsed[ci], curves[carrier],
                ci.sum() / len(calib), drifts.values(),
            )
        trial = trials[drifts[champion.BIAS]]
        calib_top = np.mean(grid.select(trial.lam, trial.mu) == grid.prices[:, -1])
        del grid

        quantiles = vq[vi]
        if ext == 0.0:
            grid = km.OfferGrid(quantiles, vf[vi], .25, grid_size=km.fine.GRID_SIZE)
        else:
            grid = ExtendedGrid(quantiles, vf[vi], ext)
        for mode, drift in drifts.items():
            chosen = trials[drift]
            offers[mode][vi] = grid.select(chosen.lam, chosen.mu)
        quote = offers[champion.BIAS][vi]
        top = grid.prices[:, -1]
        old_top = original_high(quantiles)
        details[carrier] = (
            trial, count, error, calib_top, np.mean(quote == top),
            np.mean(quote > quantiles[:, -1]), np.mean(quote > old_top),
            np.mean(top > old_top), np.mean(top < old_top),
        )
        del grid
    return offers, details


def evaluate_fold(fold, excess):
    weights = WEIGHTS[fold.number - 1]
    print(f"Fold {fold.number} Global Blend (LGB/CB/NN) {weights}")
    calib, matrices = champion.load_ensemble("calib", fold, bias.CAL_FIELDS, "nn_q_v06", nn.Q_COLUMNS)
    cq = nn.blend_prediction(matrices, weights)
    del matrices
    observed = champion.as_numpy(calib, "y_obs")
    curves, censored, elapsed = km.read_survival(fold, calib)
    assert np.isfinite(observed[~censored]).all() and np.isnan(observed[censored]).all()
    val, matrices = champion.load_ensemble("val", fold, bias.IDS, "nn_q_v06", nn.Q_COLUMNS)
    vq = nn.blend_prediction(matrices, weights)
    del matrices
    groups = champion.as_numpy(val, bias.CARRIER)
    quotes = {
        ext: select_quotes(fold, ext, calib, val, cq, vq, observed, censored, elapsed, curves, excess)
        for ext in EXTENSIONS
    }

    truth = champion.read_cache(champion.PREFIX, "val", fold, ["pkg_no", bias.TARGET])
    assert truth["pkg_no"].equals(val["pkg_no"])
    target = champion.as_numpy(truth, bias.TARGET)
    assert np.isfinite(target).all()
    results = {}
    for ext, (offers, details) in quotes.items():
        quote = offers[champion.BIAS]
        assert np.isfinite(quote).all() and (quote > 0).all()
        score = km.compute_f4_score(groups, target, quote)
        diagnostics = km.per_lsp_diagnostics(groups, target, quote).set_index(bias.CARRIER)
        results[ext] = score, diagnostics, details
    plain = km.compute_f4_score(groups, target, quotes[0.0][0][PLAIN])
    return results, plain


def report_results(folds, plain):
    actual = [fold[0.0][0]["A"] for fold in folds]
    actual.append(np.mean(actual))
    print("\n## 冠军基线复现\n")
    for label, value, ref in zip(("Fold 1", "Fold 2", "两折均值"), actual, REFERENCE):
        error = value - ref
        assert abs(error) < 1e-5, (label, value, ref, error)
        print(f"{label} 实测 {value:.9f}，参考 {ref:.6f}，误差 {error:+.3e}，通过。")
    print(f"同融合的 {PLAIN}（ext=0）A 为 {plain[0]['A']:.6f} / {plain[1]['A']:.6f}，"
          f"均值 {np.mean([row['A'] for row in plain]):.6f}。")

    means = {
        ext: {k: np.mean([fold[ext][0][k] for fold in folds]) for k in bias.SCORE_KEYS}
        for ext in EXTENSIONS
    }
    print("\n## 两折验证总表（等权平均，A 越低越好）\n")
    bias.print_table(
        ("ext", "Fold 1 A", "Fold 2 A", "均值 A", "均值 ME", "均值 pen_ontime",
         "均值 pen_severe", "Δ A vs 79.604036"),
        ((f"{ext:.1f}", *(f"{fold[ext][0]['A']:.6f}" for fold in folds),
          *(f"{mean[k]:.6f}" for k in bias.SCORE_KEYS), f"{mean['A'] - REFERENCE[2]:+.6f}")
         for ext, mean in means.items()),
    )
    best = min(EXTENSIONS, key=lambda ext: means[ext]["A"])
    best_positive = min(EXTENSIONS[1:], key=lambda ext: means[ext]["A"])
    for label, ext in (("五档最优", best), ("正档最优", best_positive)):
        mean = means[ext]
        print(f"{label} ext={ext:.1f}，均值 A {mean['A']:.6f}，"
              f"Δ A {mean['A'] - actual[-1]:+.6f}，Δ ME {mean['ME'] - means[0.0]['ME']:+.6f}。")

    print("\n## 逐服务商验证诊断\n")
    print("分组 ME = |该服务商 mean_T − mean_y|。报价对总 ME 的作用需结合该组件数和全折有符号均值差。")
    print("撞顶按报价精确等于当档最后一格统计。表中同时保留原冠军上界作为参照。")
    for ext in dict.fromkeys((best, best_positive)):
        print(f"\n### ext=0.0 → ext={ext:.1f}\n")
        rows = []
        for number, fold in enumerate(folds, 1):
            base_score, base, base_details = fold[0.0]
            score, diag, details = fold[ext]
            print(f"Fold {number} ME {base_score['ME']:.6f} → {score['ME']:.6f}，"
                  f"Δ ME {score['ME'] - base_score['ME']:+.6f}，"
                  f"Δ pen_severe {score['pen_severe'] - base_score['pen_severe']:+.6f}。")
            for carrier in (*FOCUS, *sorted(set(diag.index) - set(FOCUS))):
                a, b = base.loc[carrier], diag.loc[carrier]
                _, _, _, _, top, beyond_q99, beyond_old, higher, lower = details[carrier]
                rows.append((
                    number, carrier, int(b["count"]), f"{b.mean_y:.6f}",
                    f"{a.mean_T:.6f} → {b.mean_T:.6f}",
                    f"{a.severe_rate:.6%} → {b.severe_rate:.6%}",
                    f"{a.pen_severe:.6f} → {b.pen_severe:.6f}",
                    f"{base_details[carrier][4]:.6%} → {top:.6%}",
                    f"{abs(b.mean_diff) - abs(a.mean_diff):+.6f}",
                    f"{b['count'] / diag['count'].sum() * (b.mean_T - a.mean_T):+.6f}",
                    f"{beyond_q99:.6%}", f"{beyond_old:.6%}", f"{higher:.6%}", f"{lower:.6%}",
                ))
        bias.print_table(
            ("Fold", "服务商", "n", "mean_y h", "mean_T h", "severe_rate", "pen_severe",
             "撞顶比例", "Δ 分组 ME", "对全折 mean_T 变化的贡献 h",
             "报价 > q99", "报价 > 原上界", "上界抬高比例", "上界降低比例"), rows,
        )

    print("\n## 各档逐服务商乘子与边界\n")
    rows = []
    for number, fold in enumerate(folds, 1):
        for ext, (_, _, details) in fold.items():
            for carrier, row in details.items():
                trial, count, error, calib_top, val_top, *_, higher, lower = row
                rows.append((number, f"{ext:.1f}", carrier, f"{trial.lam:.6f}", f"{trial.mu:.6f}",
                             km.search_boundary(trial), f"{trial.ontime:.6%}", f"{trial.severe:.6%}",
                             f"{calib_top:.6%}", f"{val_top:.6%}", f"{higher:.6%}", f"{lower:.6%}",
                             count, f"{error:.3e}"))
    bias.print_table(
        ("Fold", "ext", "服务商", "lambda", "mu", "乘子边界", "calib 准时率", "calib severe_rate",
         "calib 撞顶", "val 撞顶", "val 上界抬高", "val 上界降低", "候选数", "最大复核误差"), rows,
    )


def run():
    start = perf_counter()
    if km.fine.FAST_STATS is not None:
        km.fine.set_num_threads(min(km.fine.config.NUMBA_NUM_THREADS, 8))
    report = io.StringIO()
    with redirect_stdout(report):
        print("# F4 冠军报价上界与指数尾消融\n")
        print("使用 lgb_q_v06 + cb_q_v04 + nn_q_v06 缓存与固定冠军融合权重，零重训。")
        print("各档均按 bias-r10-k35 重做折内 KM 乘子搜索，复用拥堵先验、硬红线和乘子搜索规则。")
        print(f"ext=0 完整复用原 {km.fine.GRID_SIZE} 点网格与原 CDF，原上界 max(q99, q97 + 48h)。")
        print(f"正档用 {km.fine.GRID_SIZE} 点覆盖 q25 至 q99，再接 {TAIL_POINTS} 个尾部点，"
              "上界 q99 + ext × max(q99 − q97, 1h)。")
        print("T 和 T+24h 分别求生存概率。≤q99 复用原 CDF，>q99 用指定指数尾。")
        print("指数尾在 q99 接到约 1% 生存率，且以约 3%→1% 的指数变化率定标，"
              "与原线性 CDF 在拼接点的一阶导数一般不同。")
        print("由于冠军另有 q97+48h 的上界规则，正档同时改变尾部分布和候选上界，"
              "对部分样本会降低实际报价上界。")
        folds = bias.get_rolling_folds()
        with redirect_stdout(io.StringIO()):
            snapshots = bias.make_snapshots(folds)
        results, plain = zip(*(evaluate_fold(fold, excess) for fold, excess in zip(folds, snapshots)))
        report_results(results, plain)
        print()
        bias.print_peak_memory()
        print(f"校准与评分耗时 {perf_counter() - start:.2f} 秒。")
    SUMMARY.write_text(report.getvalue(), encoding="utf-8")
    print(f"基线复现断言通过，报告已生成 {SUMMARY}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    run()

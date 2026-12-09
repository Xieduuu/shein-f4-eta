"""融合正式预测、拟合单向拥堵校准并审计提交文件。"""

import argparse
import sys
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from configs.paths import SUBMISSION_DIR, TRAIN_PARQUET
from src.calibration import biased_drift_opt as bias
from src.calibration import quantile_opt as optics
from src.calibration import survival_congestion_opt as km
from src.cv import get_rolling_folds
from src.metrics import compute_f4_score
from src.submission import (
    CALIB_START, CARRIER, MODELS, Q_COLUMNS, QUANTILES, ROWS, column, hours,
    observed, pinball, prediction_path, read_inference, read_prediction, validate_quantiles,
)

BIAS_NAME = "bias-r10-k35"
CSV_NAME = "submission_v06.csv"
AUDIT_NAME = "submission_v06_audit.txt"
CSV_SCALE = 10_000


def blend(matrices, weights):
    return bias.nn.blend_prediction(matrices, weights)


def search_weights(matrices, y):
    # 整数格点避免浮点误差影响 0.15 和 0.50 两个边界。
    constrained = unrestricted = None
    for i in range(3, 15):
        for j in range(3, 18 - i):
            ticks = (i, j, 20 - i - j)
            weights = tuple(tick / 20 for tick in ticks)
            losses = pinball(blend(matrices, weights), y)
            candidate = (float(losses.mean()), weights, losses)
            if unrestricted is None or candidate[:2] < unrestricted[:2]:
                unrestricted = candidate
            if max(ticks) <= 10 and (constrained is None or candidate[:2] < constrained[:2]):
                constrained = candidate
    return constrained, unrestricted


def floor_hours(table):
    pti = hours(table, "issue_time")
    if not np.isfinite(pti).all() or np.any(pti < 0):
        raise ValueError("支付至流入时长包含缺失、无穷或负值")
    return pti + 1.


def snapshot():
    fields = ["pay_time", "accept_time", "outsend_time", CARRIER]
    history = pq.read_table(TRAIN_PARQUET, columns=fields, use_threads=False)
    fold = get_rolling_folds()[-1]
    history_end = fold.calib_start + (km.TEST_SPLIT - fold.split_time)
    _, excess = km.congestion_snapshot(tuple(column(history, name) for name in fields),
                                        fold.train_start, history_end, km.TEST_SPLIT)
    print(f"拥堵快照截点 {km.TEST_SPLIT} 00:00:00，"
          f"历史基准支付窗 [{fold.train_start}, {history_end})", flush=True)
    return excess


def left_knot(q, floor):
    # 新首档到 q01 的跨度为 0.49，按前两档的斜率向左延伸。
    slope = (QUANTILES[0] - .01) / (QUANTILES[1] - QUANTILES[0])
    return np.maximum(floor, q[:, 0] - np.float32(slope) * (q[:, 1] - q[:, 0]))


def offer_quantile(q, floor, alpha):
    if alpha < QUANTILES[0]:
        low = left_knot(q, floor)
        t = np.float32((alpha - .01) / (QUANTILES[0] - .01))
        return np.maximum(floor, low + t * (q[:, 0] - low))
    return ORIGINAL_QUANTILE_AT(q, floor, alpha)


ORIGINAL_QUANTILE_AT = optics.quantile_at


def empirical_scan(base_cost, severe_cost, prices, y, _index, _on, _severe, mu):
    if km.fine.FAST_STATS is not None:
        return km.fine.FAST_STATS(base_cost, severe_cost, prices, y, mu)
    indices = (base_cost + mu * severe_cost).argmin(axis=1)
    quotes = prices[np.arange(len(y)), indices]
    ontime, severe = optics.rates(y, quotes)
    return ontime, severe, quotes.mean(dtype=np.float64)


def csv_hours(offers, floor):
    # 在十进制精度下向上保护下限，避免格式化后低于精确的支付至流入时长。
    return np.maximum(np.round(offers.astype(np.float64), 4),
                      np.ceil(floor * CSV_SCALE) / CSV_SCALE)


def choose_offers(calib_q, test_q, calib, test, y, cal_floor, test_floor, excess):
    calib_group, test_group = column(calib, CARRIER), column(test, CARRIER)
    if set(calib_group) != set(test_group) or set(test_group) != set(excess) or len(excess) != 8:
        raise ValueError("校准、正式测试和拥堵快照的八家服务商集合不一致")
    cal_offers, test_offers = np.empty(len(calib)), np.empty(len(test))
    records = {}
    if km.fine.FAST_STATS is not None:
        km.fine.set_num_threads(min(km.fine.config.NUMBA_NUM_THREADS, 8))
    else:
        print("Numba 不可用，校准搜索使用 NumPy，耗时可能增加。", flush=True)

    # 校准窗有最终签收真值。复用冠军的候选、硬红线、细搜及平局规则。
    # 无删失行时条件生存曲线只会收到空数组。
    empty_curve = km.SurvivalCurve(np.empty(0), np.ones(1))
    with ExitStack() as changes:
        changes.enter_context(patch.object(optics, "QUANTILES", QUANTILES))
        changes.enter_context(patch.object(optics, "left_knot", left_knot))
        changes.enter_context(patch.object(optics, "quantile_at", offer_quantile))
        changes.enter_context(patch.object(km, "expected_penalties", bias.drift_penalties))
        changes.enter_context(patch.object(km, "KM_SCAN", empirical_scan))
        for carrier, (accept, transit) in sorted(excess.items()):
            ci, ti = calib_group == carrier, test_group == carrier
            count = int(ci.sum())
            c = max(accept, transit)
            drift = bias.scenarios(c)[BIAS_NAME]
            print(f"{carrier} 搜索 {count:,} 条零删失校准记录，c_g={c:.6f}", flush=True)
            grid = bias.CalibrationGrid(calib_q[ci], cal_floor[ci].astype(np.float32))
            try:
                trials, evaluated, error = km.search_km(
                    grid, y[ci], np.zeros(count, dtype=bool), np.zeros(count),
                    empty_curve, count / len(calib), (drift,),
                )
            except ValueError as exc:
                raise ValueError(f"{carrier} 校准搜索失败，{exc}") from exc
            trial = trials[drift]
            cal_offers[ci] = csv_hours(grid.select(trial.lam, trial.mu), cal_floor[ci])
            del grid
            # 应用阶段只需报价，逐批构造网格以控制本机内存。
            rows = np.flatnonzero(ti)
            for start in range(0, len(rows), 32768):
                batch = rows[start:start + 32768]
                grid = km.OfferGrid(test_q[batch], test_floor[batch].astype(np.float32),
                                    .25, grid_size=km.fine.GRID_SIZE)
                test_offers[batch] = csv_hours(grid.select(trial.lam, trial.mu), test_floor[batch])
                del grid
            records[carrier] = (c, accept, transit, drift, trial, evaluated, error)
    return cal_offers, test_offers, records


def check_quotes(quotes, floor, label):
    if (quotes.shape != floor.shape or not np.isfinite(quotes).all()
            or np.any(quotes <= 0) or np.any(quotes < floor)):
        raise ValueError(f"{label} 报价行数、有限性、正值或支付至流入加一小时下限检查失败")


def verify_csv(path, test, floor):
    with path.open("rb") as stream:
        if stream.readline().rstrip(b"\r\n") != b"pkg_no,pred_hours":
            raise ValueError("CSV 必须为 UTF-8 无 BOM 且只有 pkg_no,pred_hours 两列")
    frame = pd.read_csv(path, encoding="utf-8", dtype={"pkg_no": str},
                        keep_default_na=False, float_precision="round_trip")
    if (list(frame.columns) != ["pkg_no", "pred_hours"] or not np.array_equal(
            frame["pkg_no"].to_numpy(), column(test, "pkg_no"))):
        raise ValueError("CSV 两列或主键原始顺序检查失败")
    quotes = frame["pred_hours"].to_numpy(dtype=np.float64)
    check_quotes(quotes, floor, "回读 CSV")
    return quotes


def audit_carriers(calib, test, y, cal_offers, test_offers, records):
    cg, tg = column(calib, CARRIER), column(test, CARRIER)
    print("\n服务商拥堵、单向漂移与搜索参数")
    optics.print_table(("服务商", "c_g", "接单超额", "在途超额", "sigma_g", "delta_on",
                        "delta_sev", "lambda", "mu", "候选数", "复算误差", "搜索边界"), (
        (g, *(f"{x:.6f}" for x in (c, accept, transit, drift.sigma, drift.delta_on,
                                  drift.delta_sev, trial.lam, trial.mu)),
         evaluated, f"{error:.3e}", km.search_boundary(trial))
        for g, (c, accept, transit, drift, trial, evaluated, error) in records.items()
    ))
    print("\n服务商报价与校准真值对照（小时）")
    print("安全垫 = 正式提交报价均值 − 校准真值均值。模拟 A 使用同一校准窗拟合并复算。")
    results = []
    for g in records:
        ci, ti = cg == g, tg == g
        truth, quote = y[ci], test_offers[ti]
        score = compute_f4_score(cg[ci], truth, cal_offers[ci])
        ontime, severe = optics.rates(truth, cal_offers[ci])
        result = (g, len(quote), f"{ti.mean():.4%}", len(truth),
                  *(f"{x:.6f}" for x in (quote.mean(), *np.quantile(quote, (.50, .90, .97)),
                                        truth.mean(), *np.quantile(truth, (.90, .97)),
                                        quote.mean() - truth.mean())),
                  f"{ontime:.6%}", f"{severe:.6%}", f"{score['A']:.6f}")
        results.append(result)
    optics.print_table(("服务商", "测试件数", "测试占比", "校准件数", "报价均值", "报价 P50",
                        "报价 P90", "报价 P97", "真值均值", "真值 P90", "真值 P97",
                        "安全垫", "校准准时率", "校准严重超时率", "校准模拟 A"), results)
    overall = compute_f4_score(cg, y, cal_offers)
    print("\n全量校准模拟 " + " ".join(f"{key}={overall[key]:.6f}"
                                    for key in ("A", "ME", "pen_ontime", "pen_severe")))


def run(csv_path):
    start = perf_counter()
    calib = read_inference("calib", (CARRIER, "issue_time"), labels=True)
    test = read_inference("test", (CARRIER, "issue_time"))
    matrices = tuple(read_prediction(prediction_path(model, "calib"), calib["pkg_no"])
                     for model in MODELS)
    test_matrices = tuple(read_prediction(prediction_path(model, "test"), test["pkg_no"])
                          for model in MODELS)
    y = observed(calib)
    print("F4 正式提交 v06 审计")
    print(f"校准 {CALIB_START:%Y-%m-%d} 至 {km.TEST_SPLIT} 前，{ROWS['calib']:,} 条最终真值。")
    print(f"{BIAS_NAME} 搜索硬线，校准准时率 ≥ {km.SAFE.ontime:.1%}、"
          f"严重超时率 ≤ {km.SAFE.severe:.1%}。")
    print(f"正式测试 {ROWS['test']:,} 条。六份预测与原始 Parquet 主键及全量行序一致。")
    print(f"分位数 {'、'.join(Q_COLUMNS)}。融合格距 0.05，单项下限 0.15，上限 0.50。")
    (_, weights, selected), (_, other_weights, unconstrained) = search_weights(matrices, y)
    print(f"选定权重 LGB/CB/NN {weights}。取消单项上限、保留下限时的最优权重 {other_weights}。")
    rows = [(model, pinball(matrix, y)) for model, matrix in zip(MODELS, matrices)]
    rows.extend((("融合（选定）", selected), ("融合（取消上限）", unconstrained)))
    optics.print_table(("校准 Pinball Loss", *Q_COLUMNS, "均值"), (
        (model, *(f"{x:.6f}" for x in (*losses, losses.mean()))) for model, losses in rows
    ))
    cq, tq = blend(matrices, weights), blend(test_matrices, weights)
    validate_quantiles(cq, len(calib), "校准融合")
    validate_quantiles(tq, len(test), "正式融合")
    del matrices, test_matrices
    cal_floor, test_floor = floor_hours(calib), floor_hours(test)
    co, to, records = choose_offers(cq, tq, calib, test, y, cal_floor, test_floor, snapshot())
    check_quotes(co, cal_floor, "校准")
    check_quotes(to, test_floor, "测试")
    pd.DataFrame({"pkg_no": column(test, "pkg_no"), "pred_hours": to}).to_csv(
        csv_path, index=False, encoding="utf-8", float_format="%.4f", lineterminator="\n",
    )
    roundtrip = verify_csv(csv_path, test, test_floor)
    print(f"CSV 回读通过，{len(roundtrip):,} 行，UTF-8 无 BOM，仅 pkg_no,pred_hours。")
    print("pkg_no 与原始正式测试集逐行一致，无空值或重复。pred_hours 无 NaN/Inf、全部为正。")
    print(f"全部满足 pred_hours >= pay_to_issue + 1.0，最小下限裕量 "
          f"{np.min(roundtrip - test_floor):.8f} 小时。")
    audit_carriers(calib, test, y, co, roundtrip, records)
    print(f"体检完成，耗时 {perf_counter() - start:.1f} 秒。")


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".v06-", dir=SUBMISSION_DIR) as scratch:
        csv_path, audit = Path(scratch) / CSV_NAME, Path(scratch) / AUDIT_NAME
        with audit.open("w", encoding="utf-8", newline="\n") as stream:
            with redirect_stdout(bias.nn.Tee(sys.stdout, stream)):
                run(csv_path)
        csv_path.replace(SUBMISSION_DIR / CSV_NAME)
        audit.replace(SUBMISSION_DIR / AUDIT_NAME)
    print(f"提交文件与审计报告已写入 {SUBMISSION_DIR}")


if __name__ == "__main__":
    main()

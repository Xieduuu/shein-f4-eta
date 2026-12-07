"""从本地 Parquet 复算 F4 服务商漂移、删失偏差和罚分。"""

from __future__ import annotations

import ast
import io
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from configs.paths import OOF_DIR, OUTPUT_DIR, PROJECT_ROOT, TEST_PARQUET, TRAIN_PARQUET
from src.calibration.quantile_opt import OfferGrid
from src.calibration.quantile_opt_v2 import GRID_SIZE
from src.cv import get_rolling_folds
from src.metrics import per_lsp_diagnostics
from src.models.lgb_quantile import Q_COLUMNS

CARRIER = "lgs_company_nm"
Y = "y_total_hours"
ID = "pkg_no"
SEVEN, FOUR = "LSP_0007", "LSP_0004"
FOLD1, FOLD2 = get_rolling_folds()
PAY = "pay_time"
EVENTS = (PAY, "issue_time", "goods_send_time", "accept_time", "outsend_time", "sign_time")
STAGES = ("pay_issue", "issue_send", "send_accept", "accept_outsend", "outsend_sign")
DIMS = ["stk_cate_tp_nm", "shpp_prvn_nm", "shpp_chnl", "mode_category"]
ROUTE = DIMS[:3]
BATCH = 16384
SUMMARY = OUTPUT_DIR / "v04_summary.txt"
REPORT = OUTPUT_DIR / "diag_lsp0007_0004.txt"
CACHES = {
    part: [OOF_DIR / f"{model}_{part}.parquet" for model in ("lgb_q_v031", "cb_q_v04")]
    for part in ("calib", "val")
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(path, columns, filters=None):
    """只投影所需列，用过滤条件和小批次保留目标记录。"""
    return pq.read_table(path, columns=columns, filters=filters, use_threads=False).to_pandas()


def window(data, start, end):
    return data.loc[data[PAY].ge(pd.Timestamp(start)) & data[PAY].lt(pd.Timestamp(end))]


def hours(start, end):
    return (end - start).dt.total_seconds().div(3600)


def stats(values, levels):
    return {f"P{level}": values.quantile(level / 100) for level in levels}


def table(out, title, data):
    print(f"\n{title}", file=out)
    print(data.to_string(na_rep="NA", float_format=lambda x: f"{x:.6f}"), file=out)


def describe_stages(data):
    result = {"n": len(data), "y_valid_n": data[Y].count(),
              "y_mean": data[Y].mean(), **stats(data[Y], (50, 90, 97))}
    for stage in STAGES:
        values = data[stage]
        result.update({f"{stage}_mean": values.mean(), f"{stage}_n": values.count(),
                       f"{stage}_coverage%": values.count() * 100 / len(data) if len(data) else np.nan})
        if stage != STAGES[0]:
            result[f"{stage}_P90"] = values.quantile(.90)
    return result


def analyze_a(out, seven, periods):
    print("\nA. LSP_0007 逐支付日履约", file=out)
    print("时效单位为小时，分位数用线性插值。各阶段剔除空值和负耗时，覆盖率分母为当日全部支付件。", file=out)
    daily = seven.groupby("pay_day", sort=True)
    days = pd.date_range(FOLD1.train_start, pd.Timestamp(FOLD2.val_end) - pd.Timedelta(days=1))
    rows = {date: describe_stages(frame) for date, frame in daily}
    day_table = pd.DataFrame.from_dict(rows, orient="index").reindex(days)
    table(out, "A1. 逐支付日总时效",
          day_table[["n", "y_valid_n", "y_mean", "P50", "P90", "P97"]].fillna({"n": 0, "y_valid_n": 0}))
    for stage in STAGES:
        table(out, f"A1. {stage}", day_table.filter(regex=f"^{stage}_"))

    comparison = pd.DataFrame({name: describe_stages(frame) for name, frame in periods.items()}).T
    delta = comparison.loc["F2_val"] - comparison.loc["F1_val"]
    table(out, "A2. 各期时效与 F2_val - F1_val 差值", comparison.T.assign(F2_minus_F1=delta))

    complete = {}
    for name, frame in periods.items():
        valid = frame.dropna(subset=[*STAGES, Y])
        residual = valid[Y] - valid[list(STAGES)].sum(axis=1)
        complete[name] = {"n": len(valid), "coverage%": 100 * len(valid) / len(frame),
                          **valid[[Y, *STAGES]].mean().to_dict(), "residual_mean": residual.mean(),
                          "abs_residual_max": residual.abs().max()}
    matrix = pd.DataFrame(complete)
    table(out, "A3. 同一批五段齐全样本的可加分解（残差=标签减五段之和）",
          matrix.assign(F2_minus_F1=matrix.F2_val - matrix.F1_val))
    onset = day_table.loc[pd.Timestamp(FOLD1.split_time):, ["n", "y_mean", "P90", "P97"]].copy()
    onset["mean_vs_F1_val"] = onset.y_mean - comparison.loc["F1_val", "y_mean"]
    onset["mean_vs_previous_day"] = onset.y_mean.diff()
    table(out, "A4. 两折相邻验证期定位拐点", onset)
    first_day = pd.Timestamp(FOLD2.split_time)
    later = onset.loc[first_day:]
    print(f"F2 首日 {first_day.date()} 较前一日增加 {onset.loc[first_day, 'mean_vs_previous_day']:.6f}h；"
          f"F2 验证期 {later.mean_vs_F1_val.gt(0).sum()}/{len(later)} 天高于 F1 验证期均值，"
          f"峰值 {later.y_mean.idxmax().date()} 为 {later.y_mean.max():.6f}h。", file=out)
    stage_delta = (matrix.F2_val - matrix.F1_val).loc[list(STAGES)].sort_values(ascending=False)
    print("五段齐全样本的环节增量按大小排序：" +
          "，".join(f"{name} {value:+.6f}h" for name, value in stage_delta.items()) + "。", file=out)


def visible_pair(data, start, end, cutoff):
    """阶段两端都要在截点前已知，并满足支付后的时间顺序。"""
    return data[start].lt(cutoff) & data[end].lt(cutoff) & data[start].ge(data[PAY]) & data[end].ge(data[start])


def snapshot(data, fold, days):
    cutoff = pd.Timestamp(fold.split_time)
    frame = window(data, cutoff - pd.Timedelta(days=days), cutoff).copy()
    known = {
        name: frame[name].lt(cutoff) & frame[name].ge(frame[PAY])
        for name in ("goods_send_time", "accept_time", "outsend_time", "sign_time")
    }
    sent, accepted, dispatched, signed = known.values()
    frame["not_sent"] = ~sent
    frame["not_accepted"] = ~accepted
    frame["sent_not_accepted"] = sent & ~accepted
    frame["in_transit"] = accepted & ~signed
    frame["accepted_not_dispatched"] = accepted & ~dispatched
    frame["signed"] = signed
    frame["status_conflict"] = (
        (sent & accepted & frame.accept_time.lt(frame.goods_send_time))
        | (accepted & signed & frame.sign_time.lt(frame.accept_time))
        | (accepted & ~sent) | (signed & ~accepted)
    )
    indicators = ["not_sent", "not_accepted", "sent_not_accepted", "in_transit",
                  "accepted_not_dispatched", "signed", "status_conflict"]
    grouped = frame.groupby("pay_day")
    result = grouped[indicators].sum().join(grouped.size().rename("n")).reset_index()
    result["lead_days"] = (cutoff - result.pay_day).dt.days
    return result.set_index("lead_days").sort_index(ascending=False)


def analyze_b(out, seven):
    print("\nB. 严格截点前可观测信号", file=out)
    print("比较相同提前天数的支付批次。未揽收含未出库，另列已出库未揽收。在途指已揽收且签收尚不可见。"
          "各比例均除以整批支付件。排除支付前事件；异常顺序或上游缺失另报件数。", file=out)
    days = int((FOLD2.split_time - FOLD2.calib_end) / np.timedelta64(1, "D"))
    first, second = (snapshot(seven, fold, days) for fold in (FOLD1, FOLD2))
    for metric in first.columns.drop(["pay_day", "n"]):
        pair = first[["pay_day", "n", metric]].add_prefix("F1_").join(
            second[["pay_day", "n", metric]].add_prefix("F2_"), how="outer"
        )
        for f in ("F1", "F2"):
            pair[f"{f}_pct"] = 100 * pair[f"{f}_{metric}"] / pair[f"{f}_n"]
        pair["F2_minus_F1_pp"] = pair.F2_pct - pair.F1_pct
        table(out, f"B1. 同提前天数快照 {metric}", pair)

    print("\n按完成日允许较早支付订单进入，以反映当天真正看到的事件。"
          "按支付日仅纳入窗口支付订单，阶段已完成样本存在截点选择效应。", file=out)
    for start, end in zip(EVENTS[1:4], EVENTS[2:5]):
        for by in (PAY, end):
            results = []
            for fold in (FOLD1, FOLD2):
                cutoff = pd.Timestamp(fold.split_time)
                day = seven[by].dt.normalize()
                scope = day.ge(cutoff - pd.Timedelta(days=days)) & day.lt(cutoff) & seven[PAY].lt(cutoff)
                valid = visible_pair(seven, start, end, cutoff) & scope
                # 完成日统计仅从截点前已知事件构造分母。
                cohort = pd.DataFrame({"lead_days": (cutoff - day[scope]).dt.days,
                                       "hours": hours(seven.loc[valid, start], seven.loc[valid, end])})
                group = cohort.groupby("lead_days").hours
                result = group.agg(n_cohort="size", n_valid="count", mean="mean")
                result["coverage%"] = 100 * result.n_valid / result.n_cohort
                result["P90"] = group.quantile(.90)
                result.insert(0, "date", cutoff - pd.to_timedelta(result.index, unit="D"))
                results.append(result.add_prefix(f"F{fold.number}_"))
            paired = results[0].join(results[1], how="outer").sort_index(ascending=False)
            paired["mean_delta_h"] = paired.F2_mean - paired.F1_mean
            paired["P90_delta_h"] = paired.F2_P90 - paired.F1_P90
            table(out, f"B2. {start} -> {end}，按 {by} 对齐", paired)


def summary_parameters():
    """读取已保存的 safe 乘子和参考结果，报价在本次运行重新生成。"""
    source = SUMMARY.read_text(encoding="utf-8")
    weights = dict((int(f), float(w)) for f, w in re.findall(r"Fold ([12]) .*?w\*=([\d.]+?)。", source))
    params = {}
    for fold, section in re.findall(r"## Fold ([12]) v0\.4-blend-auto 校准[^\n]*\n(.*?)(?=\n## |\Z)", source, re.S):
        for line in section.splitlines():
            fields = [s.strip() for s in line.strip("|").split("|")]
            if len(fields) > 6 and fields[0] in (SEVEN, FOUR) and fields[1] == "v0.4-blend-auto-safe":
                params[int(fold), fields[0]] = tuple(map(float, fields[5:7]))
    reference = {}
    for line in source.split("## v0.4-blend-auto-safe 两折逐服务商验证诊断", 1)[1].splitlines():
        fields = [s.strip() for s in line.strip("|").split("|")]
        if len(fields) == 10 and fields[0] in ("1", "2") and fields[1] in (SEVEN, FOUR):
            reference[int(fields[0]), fields[1]] = (int(fields[2].replace(",", "")), float(fields[4]),
                                                    float(fields[8]), float(fields[9]))
    check(weights == {1: .6, 2: .4} and len(params) == len(reference) == 4, "缺少 v0.4 safe 参数或参考行")
    return weights, params, reference


def cache_pair(part, fold, carrier, metadata):
    filters = [("fold", "=", fold.number), (CARRIER, "=", carrier)]
    lgb, cb = (load(path, [ID, *metadata, *Q_COLUMNS], filters).sort_values(ID).set_index(ID)
               for path in CACHES[part])
    check(lgb.index.is_unique and lgb.index.equals(cb.index), f"{part} 两类缓存包裹键不一致")
    pd.testing.assert_frame_equal(lgb[metadata], cb[metadata])
    return lgb, cb


def blend(lgb, cb, w):
    weighted = w * lgb[list(Q_COLUMNS)].to_numpy() + (1 - w) * cb[list(Q_COLUMNS)].to_numpy()
    check(np.isfinite(weighted).all(), "融合分位数有无效值")
    return np.maximum.accumulate(weighted, axis=1)


def offers(q, elapsed, parameters):
    floor = elapsed.to_numpy() + np.float32(1)
    return np.concatenate([
        OfferGrid(q[i:i+BATCH], floor[i:i+BATCH], .25, grid_size=GRID_SIZE).select(*parameters)
        for i in range(0, len(q), BATCH)
    ])


def validation(data, fold, carrier, parameters, weight, expected):
    lgb, cb = cache_pair("val", fold, carrier, [Y, "pay_to_issue"])
    frame = window(data, fold.split_time, fold.val_end).set_index(ID).sort_index()
    check(frame.index.is_unique and frame.index.equals(cb.index), "验证集原表和缓存的包裹键不一致")
    np.testing.assert_allclose(frame[Y], cb[Y], atol=1e-9, rtol=0)
    q = blend(lgb, cb, weight)
    frame[["q50", "q93", "q97"]] = q[:, [list(Q_COLUMNS).index(col) for col in ("q50", "q93", "q97")]]
    frame["quote"] = offers(q, cb.pay_to_issue, parameters).astype(np.float64)
    frame["late_h"] = frame[Y] - frame.quote
    frame["severe"] = frame.late_h.gt(24)
    diag = per_lsp_diagnostics(frame[CARRIER], frame[Y], frame.quote).iloc[0]
    np.testing.assert_allclose([len(frame), diag.mean_T, diag.pen_ontime, diag.pen_severe],
                               expected, rtol=0, atol=1e-6)
    return frame, diag


def mix_shift(out, before, after):
    """用共同分组均值及占比的对称分解，另列非共同分组的净贡献。"""
    for keys in ([DIMS[0]], ROUTE):
        left, right = (frame.groupby(keys, dropna=False)[Y].agg(["mean", "count"])
                       for frame in (before, after))
        left["share"] = left["count"] / left["count"].sum()
        right["share"] = right["count"] / right["count"].sum()
        paired = left.join(right, lsuffix="_1", rsuffix="_2", how="inner")
        within = ((paired.mean_2 - paired.mean_1) * (paired.share_1 + paired.share_2) / 2).sum()
        mix = ((paired.share_2 - paired.share_1) * (paired.mean_1 + paired.mean_2) / 2).sum()
        exclusive = sum((frame.loc[~frame.index.isin(paired.index), "share"] *
                         frame.loc[~frame.index.isin(paired.index), "mean"]).sum() * sign
                        for frame, sign in ((left, -1), (right, 1)))
        total = after[Y].mean() - before[Y].mean()
        np.testing.assert_allclose(within + mix + exclusive, total, atol=1e-9, rtol=0)
        table(out, f"C2. F1_val -> F2_val 均值分解，分组 {' × '.join(keys)}",
              pd.DataFrame([{"shared_groups": len(paired), "shared_F1%": 100 * paired.share_1.sum(),
                             "shared_F2%": 100 * paired.share_2.sum(), "within_h": within,
                             "mix_h": mix, "exclusive_h": exclusive, "total_h": total}]))
        top = right.nlargest(10, "count").index
        detail = right.loc[top].add_suffix("_2").join(left.add_suffix("_1"))
        detail["delta_h"] = detail.mean_2 - detail.mean_1
        table(out, "F2_val 单量前十组的跨期对照（share 为小数）", detail)
        daily = after.groupby([*keys, "pay_day"], dropna=False)[Y].agg(n="size", mean="mean", P90=lambda y: y.quantile(.9))
        table(out, "同一批前十组在 F2_val 内逐日时效", daily.loc[daily.index.droplevel("pay_day").isin(top)])


def analyze_c(out, periods, test, val):
    print("\nC. 结构漂移与每日预测误差", file=out)
    print("仓维度采用 stk_cate_tp_nm（仓型）。Parquet 无实体仓 ID。"
          "路线用仓型×目的州×渠道代理。类别空值作为独立组。", file=out)
    sections = {**periods, "test": test}
    for dim in DIMS:
        counts = {k: frame[dim].value_counts() for k, frame in sections.items()}
        top = sorted(set().union(*(series.head(5).index for series in counts.values())))
        columns = {}
        for name, values in counts.items():
            n = values.reindex(top, fill_value=0)
            n.loc["[其他类别]"] = len(sections[name]) - n.sum()
            columns[f"{name}_n"] = n
            columns[f"{name}_pct"] = 100 * n / len(sections[name])
        table(out, f"C1. {dim}，取各期 Top 5 的并集", pd.DataFrame(columns))
    mix_shift(out, periods["F1_val"], periods["F2_val"])
    grouped = val.groupby("pay_day")
    daily = grouped.agg(n=(Y, "size"), y_mean=(Y, "mean"), y_P90=(Y, lambda y: y.quantile(.90)),
                        y_P97=(Y, lambda y: y.quantile(.97)), q50_mean=("q50", "mean"),
                        q93_mean=("q93", "mean"), q97_mean=("q97", "mean"),
                        quote_mean=("quote", "mean"), severe_n=("severe", "sum"))
    daily["y_mean_minus_q50"] = daily.y_mean - daily.q50_mean
    daily["y_P97_minus_q97"] = daily.y_P97 - daily.q97_mean
    for q in ("q50", "q93", "q97"):
        daily[f"{q}_exceed%"] = 100 * (val[Y] > val[q]).groupby(val.pay_day).mean()
    daily["late%"] = 100 * val.late_h.gt(0).groupby(val.pay_day).mean()
    daily["severe%"] = 100 * daily.severe_n / daily.n
    daily["severe_share%"] = 100 * daily.severe_n / daily.severe_n.sum()
    table(out, "C3. F2_val LSP_0007 逐日真实、融合与报价（w=0.4）", daily)
    peak = daily["severe%"]
    print(f"九天逐日实际超过各自 q97 的比例为 {daily['q97_exceed%'].min():.6f}%"
          f" 至 {daily['q97_exceed%'].max():.6f}%；实际报价严重超时率最高日 "
          f"{peak.idxmax().date()} 为 {peak.max():.6f}%。", file=out)


def calibration_profile(out, four, fold, weight, parameters):
    cols = [PAY, "is_censored", "y_obs", "elapsed_at_split", "y_calib_imputed", "pay_to_issue"]
    lgb, cb = cache_pair("calib", fold, FOUR, cols)
    full = window(four, fold.calib_start, fold.calib_end).set_index(ID).sort_index()
    check(full.index.is_unique and full.index.equals(cb.index), "校准集原表和缓存的包裹键不一致")
    pd.testing.assert_series_equal(full[PAY], cb[PAY], check_dtype=False)
    signed = full.sign_time.lt(pd.Timestamp(fold.split_time))
    check(signed.eq(~cb.is_censored).all() and cb.loc[~signed, "y_obs"].isna().all(), "签收掩码不一致")
    np.testing.assert_allclose(full.loc[signed, Y], cb.loc[signed, "y_obs"], atol=1e-9, rtol=0)
    np.testing.assert_allclose(cb.loc[signed, "y_calib_imputed"], cb.loc[signed, "y_obs"], atol=1e-9, rtol=0)
    found = {"calib_observed": cb.loc[signed, "y_obs"], "calib_imputed_all": cb.y_calib_imputed,
             "calib_true_all": full[Y], "censored_imputed": cb.loc[~signed, "y_calib_imputed"],
             "censored_true": full.loc[~signed, Y],
             "val_true": window(four, fold.split_time, fold.val_end)[Y]}
    rows = pd.DataFrame({name: {"n": len(y), "mean": y.mean(), **stats(y, (90, 95, 97, 99))}
                         for name, y in found.items()}).T
    rows.loc["imputed_minus_true_all"] = rows.loc["calib_imputed_all"] - rows.loc["calib_true_all"]
    rows.loc["imputed_minus_true_censored"] = rows.loc["censored_imputed"] - rows.loc["censored_true"]
    table(out, f"D1. Fold {fold.number} 删失与长尾，删失 {int((~signed).sum())}/{len(full)}"
          f" = {100 * (~signed).mean():.6f}%", rows)
    quote = offers(blend(lgb, cb, weight), cb.pay_to_issue, parameters).astype(np.float64)
    for name in ["calib_imputed_all", "calib_true_all"]:
        diff = found[name] - quote
        print(f"同一 safe 报价 / {name}: mean_T={quote.mean():.6f}, "
              f"准时率={100 * diff.le(0).mean():.6f}%, 严重超时率={100 * diff.gt(24).mean():.6f}%", file=out)


def tail_profile(out, val, fold):
    threshold = val[Y].quantile(.97)
    val = val.assign(tail=val[Y].gt(threshold))
    print(f"\nD2. Fold {fold.number} LSP_0004 全量 P97={threshold:.6f}h；"
          f"绝对长尾 y>P97 共 {val['tail'].sum()} 件，评分严重超时 y−T>24h 共 {val.severe.sum()} 件。", file=out)
    for keys in ([dim] for dim in DIMS):
        tail_groups(out, val, keys)
    tail_groups(out, val, ROUTE)
    table(out, "严重超时与其余包裹的时效阶段画像",
          pd.DataFrame({str(key): {**describe_stages(frame), "quote_mean": frame.quote.mean(),
                                  "late_mean": frame.late_h.mean(), "late_P90": frame.late_h.quantile(.9)}
                        for key, frame in val.groupby("severe")}).T)
    table(out, "严重超时逐支付日",
          val.groupby("pay_day").agg(n=(Y, "size"), severe_n=("severe", "sum"),
                                     severe_rate=("severe", "mean"), tail_n=("tail", "sum")))


def tail_groups(out, val, keys):
    grouped = val.groupby(keys, dropna=False)
    rows = grouped.agg(n=(Y, "size"), P97=(Y, lambda y: y.quantile(.97)),
                       severe_n=("severe", "sum"), tail_n=("tail", "sum"))
    rows["volume_share%"] = 100 * rows.n / len(val)
    rows["severe_rate%"] = 100 * rows.severe_n / rows.n
    for kind in ("severe", "tail"):
        rows[f"{kind}_share%"] = 100 * rows[f"{kind}_n"] / rows[f"{kind}_n"].sum()
    title = " × ".join(keys)
    print(f"\n{title}：{rows.severe_n.gt(0).sum()}/{len(rows)} 组有严重超时，"
          f"{rows.tail_n.gt(0).sum()}/{len(rows)} 组有绝对长尾。", file=out)
    ordered = rows.sort_values(["severe_n", "n"], ascending=False, kind="stable")
    table(out, f"{title}，按严重超时件数排序（共 {len(ordered)} 组，全量）", ordered)
    concentration = []
    for kind in ("severe", "tail"):
        ranked = rows.sort_values([f"{kind}_n", "n"], ascending=False, kind="stable")
        for top in sorted({min(n, len(ranked)) for n in (1, 3, 5, 10)}):
            head = ranked.head(top)
            concentration.append({"kind": kind, "top": len(head), "events": head[f"{kind}_n"].sum(),
                                  "event_share%": head[f"{kind}_share%"].sum(),
                                  "volume_share%": head["volume_share%"].sum()})
    table(out, f"{title} 集中度，按各事件件数分别排名", pd.DataFrame(concentration))


def main():
    source = ast.parse((PROJECT_ROOT / "src/models/lgb_baseline.py").read_text(encoding="utf-8"))
    declaration = next(node for node in source.body if isinstance(node, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == "CAT_FEATURES" for t in node.targets))
    check(set(DIMS).issubset({node.value for node in declaration.value.elts if isinstance(node, ast.Constant)}),
          "诊断维度不在 CAT_FEATURES")
    inputs = [TRAIN_PARQUET, TEST_PARQUET, *CACHES["calib"], *CACHES["val"]]
    out = io.StringIO()
    print("F4 v0.4-blend-auto-safe 服务商诊断 | LSP_0007 / LSP_0004", file=out)
    for path in inputs:
        parquet = pq.ParquetFile(path)
        print(f"{path} | rows={parquet.metadata.num_rows} | bytes={path.stat().st_size}", file=out)
    schema = pq.ParquetFile(TRAIN_PARQUET).schema_arrow
    print("已核查实际时间戳字段 " + ", ".join(f"{name}={schema.field(name).type}" for name in EVENTS), file=out)
    train = load(TRAIN_PARQUET, [ID, CARRIER, Y, *EVENTS, *DIMS], [(CARRIER, "in", [SEVEN, FOUR])])
    check(np.isfinite(train[Y]).all() and train[Y].ge(0).all(), "目标服务商训练表标签含无效数据")
    train["pay_day"] = train[PAY].dt.normalize()
    for name, start, end in zip(STAGES, EVENTS, EVENTS[1:]):
        raw = hours(train[start], train[end])
        train[name] = raw.where(raw.ge(0))
        print(f"{name}: 缺失 {raw.isna().sum()}，负值 {raw.lt(0).sum()}，有效 {raw.ge(0).sum()}（两服务商）", file=out)
    for dim in DIMS:
        train[dim] = train[dim].fillna("[缺失]")
    seven = train.loc[train[CARRIER].eq(SEVEN)].copy()
    four = train.loc[train[CARRIER].eq(FOUR)].copy()
    del train

    periods = {"F2_calib": window(seven, FOLD2.calib_start, FOLD2.calib_end),
               "F1_val": window(seven, FOLD1.split_time, FOLD1.val_end),
               "F2_val": window(seven, FOLD2.split_time, FOLD2.val_end)}
    test_seven = load(TEST_PARQUET, DIMS, [(CARRIER, "=", SEVEN)]).fillna("[缺失]")
    analyze_a(out, seven, periods)
    analyze_b(out, seven)
    weights, parameters, refs = summary_parameters()
    print(f"\n参考校准参数 {SUMMARY}；报价网格下界分位 0.25，网格点数 {GRID_SIZE}。", file=out)
    scores = []
    four_val = {}
    for fold in (FOLD1, FOLD2):
        for carrier, data in ((SEVEN, seven), (FOUR, four)):
            key = (fold.number, carrier)
            val, diag = validation(data, fold, carrier, parameters[key], weights[fold.number], refs[key])
            scores.append({"fold": fold.number, "w": weights[fold.number], "lambda": parameters[key][0],
                           "mu": parameters[key][1], **diag.to_dict()})
            if key == (2, SEVEN):
                analyze_c(out, periods, test_seven, val)
            if carrier == FOUR:
                four_val[fold.number] = val
    print("\nD. LSP_0004 删失补全与严重超时诊断", file=out)
    for fold in (FOLD1, FOLD2):
        key = (fold.number, FOUR)
        calibration_profile(out, four, fold, weights[fold.number], parameters[key])
        tail_profile(out, four_val[fold.number], fold)
    scores = pd.DataFrame(scores)
    scores["pen_total"] = scores.pen_ontime + scores.pen_severe
    table(out, "验证罚分复算（均价、件数和两种罚分均与 v04_summary.txt 对齐）", scores)
    print(f"Fold 2 LSP_0007 罚分={scores.loc[(scores.fold == 2) & scores[CARRIER].eq(SEVEN), 'pen_total'].sum():.6f}；"
          f"LSP_0004 两折罚分之和={scores.loc[scores[CARRIER].eq(FOUR), 'pen_total'].sum():.6f}。", file=out)

    test = load(TEST_PARQUET, [PAY, CARRIER])
    by_carrier = test.groupby(CARRIER, dropna=False).agg(n=(PAY, "size"), min_pay=(PAY, "min"), max_pay=(PAY, "max"))
    by_carrier["share%"] = 100 * by_carrier.n / len(test)
    check(len(by_carrier) == 8 and by_carrier.n.sum() == len(test), "测试集服务商统计校验失败")
    table(out, f"D3. 测试集共 {len(test)} 件，支付时间 {test[PAY].min()} 至 {test[PAY].max()}，"
          f"空支付时间 {test[PAY].isna().sum()} 件", by_carrier)
    print("\n完成：A、B、C、D 四项均已计算并通过键、标签、分解和报价参考值校验。", file=out)
    REPORT.write_text(out.getvalue(), encoding="utf-8")
    print(f"Report written: {REPORT}")


if __name__ == "__main__":
    main()

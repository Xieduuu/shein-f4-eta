"""Probe residuals of the v0.5.2 global blend without modifying inputs."""

from __future__ import annotations

import ast
from io import StringIO
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

from src.cv import get_rolling_folds, get_split_indices

DATA = ROOT / "F4" / "data"
OUTPUT = ROOT / "outputs"
TRAIN = DATA / "train_202608_0920.parquet"
TEST = DATA / "test_202609.parquet"
REPORT = OUTPUT / "probe_features_v06.txt"
OOF = ("lgb_q_v031", "cb_q_v04", "nn_q_v052")
CARRIER = "lgs_company_nm"
PROVINCE = "shpp_prvn_nm"
POST = "shpp_post_no"
ID = "pkg_no"
Y = "y_total_hours"
HOUR = np.timedelta64(1, "h")
SUPPORT = 50
PRIOR_N = 50
MISSING = "<missing>"
OTHER = "<other observed>"
HIST = ("mean", "p90", "p97")


def read(path, cols, filters=None):
    return pq.read_table(path, columns=cols, filters=filters, use_threads=False,
                         pre_buffer=False)


def source_columns(file, name):
    """Read literal feature specifications without importing the model packages."""
    tree = ast.parse((ROOT / "src" / "models" / file).read_text(encoding="utf-8"))
    assignments = {node.targets[0].id: node.value for node in tree.body
                   if isinstance(node, ast.Assign) and len(node.targets) == 1
                   and isinstance(node.targets[0], ast.Name)}

    def expand(value):
        if isinstance(value, ast.Name):
            return expand(assignments[value.id])
        if isinstance(value, ast.Tuple):
            return tuple(item for elt in value.elts for item in expand(elt))
        if isinstance(value, ast.Starred):
            return expand(value.value)
        return (ast.literal_eval(value),)

    return set(expand(assignments[name]))


def blend_weights():
    report = (OUTPUT / "v052_summary.txt").read_text(encoding="utf-8-sig")
    matches = re.findall(r"^\| 网格最优 \| ([.\d]+/[.\d]+/[.\d]+) \|", report, re.M)
    weights = [tuple(map(float, match.split("/"))) for match in matches]
    if len(weights) != len(get_rolling_folds()) or not all(np.isclose(sum(w), 1) for w in weights):
        raise ValueError("Invalid v0.5.2 Global blend weights")
    return weights


def pct(value):
    return f"{value:.4%}"


def inventory(out, sources):
    train = pq.ParquetFile(TRAIN)
    test = pq.ParquetFile(TEST)
    common = [c for c in test.schema_arrow.names if c in train.schema_arrow.names]
    print(f"## A. 原始列盘点 | train={train.metadata.num_rows:,} test={test.metadata.num_rows:,}"
          f" 交集={len(common)} train 独有={len(set(train.schema_arrow.names) - set(common))}", file=out)
    print("非空唯一值数不含空值。未见率分母为全部 test 行，缺失单列统计。", file=out)
    print("字段 | train/test 类型 | train/test 缺失率 | train/test 非空唯一值 | test 未见率/未见值数 | 用途", file=out)
    candidates = []
    constants = []
    ids = []
    for name in common:
        a = train.read(columns=[name], use_threads=False)[name]
        b = test.read(columns=[name], use_threads=False)[name]
        av = pc.drop_null(pc.unique(a))
        bv = pc.drop_null(pc.unique(b))
        na, nb = len(av), len(bv)
        constant = na == nb == 0 or (na == nb == 1 and av.equals(bv)
                                     and a.null_count == b.null_count == 0)
        novel = pc.filter(bv, pc.invert(pc.is_in(bv, value_set=av)))
        unseen_rows = (pc.sum(pc.cast(pc.is_in(b, value_set=novel), pa.int64())).as_py()
                       if len(novel) else 0)
        if name in sources:
            state = "已用（仅缺失指示）" if name == "send_country_nm" else "已用（含派生列）"
        elif constant:
            state = "常数"
            constants.append(name)
        elif name == ID and na == len(a) and nb == len(b):
            state = "唯一标识，仅用于 OOF 对齐；D 节检验跨表复用"
            ids.append(name)
        else:
            state = "未用非平凡候选"
            candidates.append(name)
        print(f"{name} | {a.type}/{b.type} | {pct(a.null_count/len(a))}/{pct(b.null_count/len(b))} | "
              f"{na:,}/{nb:,} | {pct(unseen_rows/len(b))}/{len(novel):,} | {state}", file=out)
    missing = sources - set(common)
    if missing:
        raise ValueError(f"Baseline source columns absent from intersection: {missing}")
    print(f"汇总：已用 {len(sources)}；常数 {constants}；标识 {ids}；可复用候选 {candidates}。\n", file=out)
    return candidates, ids


def build_baseline(fold, raw, weights):
    meta = [ID, CARRIER, Y, "pay_to_issue"]
    cols = [*meta, "q50", "q97"]
    total = np.zeros((raw.num_rows, 2), dtype=np.float32)
    for name, weight in zip(OOF, weights, strict=True):
        cache = read(OUTPUT / "oof" / f"{name}_val.parquet", cols,
                     [("fold", "=", fold.number)])
        if not cache[ID].equals(raw[ID]):
            row = pc.index_in(raw[ID], value_set=cache[ID].combine_chunks())
            if row.null_count or cache.num_rows != raw.num_rows:
                raise ValueError(f"{name} fold {fold.number}: package keys differ")
            cache = cache.take(row)
        for col in (ID, Y, CARRIER):
            if not cache[col].equals(raw[col]):
                raise ValueError(f"{name} fold {fold.number}: {col} does not match")
        np.testing.assert_array_equal(cache["pay_to_issue"].to_numpy(),
                                      elapsed(raw).astype(np.float32))
        pred = np.column_stack([cache[q].to_numpy() for q in ("q50", "q97")])
        if not np.isfinite(pred).all() or (pred[:, 0] > pred[:, 1]).any():
            raise ValueError(f"{name} fold {fold.number}: invalid quantiles")
        total += np.float32(weight) * pred
    frame = pd.DataFrame({"y": raw[Y].to_numpy(), "q50": total[:, 0], "q97": total[:, 1]})
    if not np.isfinite(frame["y"]).all():
        raise ValueError("OOF validation labels must be finite")
    frame["r50"] = frame["y"] - frame["q50"]
    frame["r97"] = frame["y"] - frame["q97"]
    frame["hit97"] = frame["r97"] > 0
    return frame


def elapsed(table):
    return (table["issue_time"].to_numpy() - table["pay_time"].to_numpy()) / HOUR


def postal(table):
    cleaned = pc.utf8_upper(pc.utf8_trim_whitespace(table[POST]))
    cleaned = pc.if_else(pc.equal(cleaned, ""), pa.scalar(None, pa.string()), cleaned)
    coded = pc.fill_null(pc.match_substring_regex(cleaned, r"^PC_[0-9]+$"), False)
    tail = pc.if_else(coded, pc.utf8_slice_codeunits(cleaned, 3), cleaned)
    fmt = pc.if_else(coded, "PC_digits",
                     pc.if_else(pc.match_substring_regex(cleaned, r"^[0-9]+$"), "digits",
                                pc.if_else(pc.match_substring_regex(cleaned, r"^[A-Z0-9]+$"),
                                           "alphanumeric", "other")))
    return {"post_clean": cleaned, "post_format": fmt, "post_len": pc.utf8_length(cleaned),
            **{f"post{k}": pc.utf8_slice_codeunits(cleaned, 0, k) for k in (2, 3, 4)},
            **{f"code{k}": pc.utf8_slice_codeunits(tail, 0, k) for k in (2, 3, 4)}}


def text_group(array):
    return pd.Series(array.to_numpy(zero_copy_only=False), dtype="string").fillna(MISSING)


def post_coverage(out, history, test):
    print("类别 | history 非空唯一 | test 非空唯一 | test 行覆盖 | history n>=50 test 行覆盖", file=out)
    for name, a in history.items():
        b = test[name]
        counts = pc.value_counts(pc.drop_null(a))
        common = pc.filter(counts.field("values"), pc.greater_equal(counts.field("counts"), SUPPORT))
        covered = pc.sum(pc.cast(pc.is_in(b, value_set=counts.field("values")), pa.int64())).as_py()
        supported = pc.sum(pc.cast(pc.is_in(b, value_set=common), pa.int64())).as_py()
        print(f"{name} | {len(counts):,} | {pc.count_distinct(b).as_py():,} | "
              f"{pct(covered/len(b))} | {pct(supported/len(b))}", file=out)
    for split, arrays in (("history", history), ("test", test)):
        counts = pc.value_counts(arrays["post_format"])
        print(f"{split} format: " + ", ".join(f"{row['values']}={row['counts']:,}"
                                              for row in counts.to_pylist()), file=out)


def top_groups(history, values, limit=10):
    if isinstance(history, (pa.Array, pa.ChunkedArray)):
        counts = pc.value_counts(pc.drop_null(history))
        order = pc.sort_indices(counts, sort_keys=[("counts", "descending"), ("values", "ascending")])
        top = counts.field("values").take(order[:limit])
        grouped = pc.if_else(pc.is_in(values, value_set=top), values, OTHER)
        grouped = pc.if_else(pc.is_null(values), MISSING, grouped)
        return text_group(grouped)
    top = history.value_counts(dropna=True).head(limit).index
    return values.astype("string").where(values.isin(top), OTHER).where(values.notna(), MISSING)


def deciles(values):
    values = pd.Series(values).replace([np.inf, -np.inf], np.nan)
    cut = pd.qcut(values, 10, duplicates="drop")
    codes = cut.cat.codes
    if not (codes >= 0).any() and values.notna().any():
        codes = codes.where(values.isna(), 0)
    present = pd.DataFrame({"code": codes, "value": values}).dropna()
    bounds = present.groupby("code")["value"].agg(["min", "max"])
    names = codes.map(lambda i: MISSING if i < 0 else f"B{i+1:02d}")
    bounds.index = [f"B{i+1:02d}" for i in bounds.index]
    return names, bounds


def corr(a, b, method="pearson"):
    if len(a) < 3 or a.nunique() < 2 or b.nunique() < 2:
        return np.nan
    if method == "spearman":
        a, b = a.rank(), b.rank()
    return a.corr(b)


def pinball(residual, q):
    return np.mean(np.maximum(q * residual, (q - 1) * residual))


def diagnose(out, stats, name, frame, groups, values=None, bounds=None):
    data = frame.assign(bucket=groups)
    grouped = data.groupby("bucket", sort=True, observed=True, dropna=False)
    table = grouped.agg(n=("r50", "size"), y=("y", "mean"), q50=("q50", "mean"),
                        r50=("r50", "mean"), hit97=("hit97", "mean"))
    frequent = table.loc[table["n"] >= SUPPORT]
    selected = frequent.loc[~frequent.index.isin([MISSING, OTHER])]
    total_var = frame["r50"].var(ddof=0)
    between_var = np.average((table["r50"] - frame["r50"].mean()) ** 2, weights=table["n"])
    r2 = between_var / total_var
    sd_drop = np.sqrt(total_var) - np.sqrt(max(0, total_var - between_var))
    tail_gap = (frequent["hit97"].max() - frequent["hit97"].min()) * 100
    r_gap = frequent["r50"].max() - frequent["r50"].min()
    top_gap = selected["r50"].max() - selected["r50"].min()
    tail_r2 = np.average((table["hit97"] - frame["hit97"].mean()) ** 2,
                         weights=table["n"]) / frame["hit97"].var(ddof=0)
    print(f"\n{name} | R²(r50)={pct(r2)} ΔSD={sd_drop:.5f}h | r50 range(n>=50)={r_gap:.4f}h "
          f"top named range={top_gap:.4f}h | hit97 range(n>=50)={tail_gap:.4f}pp "
          f"| Brier 方差占比={pct(tail_r2)}", file=out)

    if values is not None:
        sample = pd.DataFrame({"x": values, "r50": frame["r50"]}).replace(
            [np.inf, -np.inf], np.nan).dropna()
        rho = corr(sample["x"], sample["r50"], "spearman")
        pearson = corr(sample["x"], sample["r50"])
        ordered = selected.loc[selected.index.str.startswith("B"), "r50"]
        trend = corr(pd.Series(np.arange(len(ordered)), index=ordered.index), ordered, "spearman")
        print(f"行级 r50: Pearson={pearson:+.5f}, Spearman={rho:+.5f}; "
              f"桶序 vs mean(r50) Spearman={trend:+.5f} | 有效配对={len(sample):,}", file=out)

    gains = []
    for col, q in (("r50", .5), ("r97", .97)):
        residual = frame[col].to_numpy()
        correction = data["bucket"].map(grouped[col].quantile(q)).to_numpy()
        base_loss = pinball(residual, q)
        global_loss = pinball(residual - np.quantile(residual, q), q)
        group_loss = pinball(residual - correction, q)
        gains.append(global_loss - group_loss)
        print(f"q{round(q*100)} Pinball(h) raw={base_loss:.6f} 全局偏移后={global_loss:.6f} "
              f"分桶偏移后={group_loss:.6f} 桶增量={global_loss-group_loss:+.6f}", file=out)
    display = table.assign(hit97_pct=table["hit97"] * 100).drop(columns="hit97")
    if bounds is not None:
        display = display.join(bounds[["min", "max"]])
    print(display.to_string(float_format=lambda v: f"{v:.5f}"), file=out)
    stats[name] = (table, r2, tail_r2, r_gap, tail_gap, *gains)


def ordered_probe(out, stats, name, frame, values):
    groups, bounds = deciles(values)
    diagnose(out, stats, name, frame, groups, values, bounds)


def group_arrays(hist, keys, target):
    return {key: np.sort(group.to_numpy()) for key, group in
            hist.groupby(keys, observed=True, sort=False, dropna=False)[target]}


def mixture_quantile(group, prior, q):
    """Left inverse of the empirical CDF with PRIOR_N prior pseudo-observations."""
    threshold = q * (len(group) + PRIOR_N)

    def first_crossing(sorted_values):
        lo, hi = 0, len(sorted_values)
        while lo < hi:
            mid = (lo + hi) // 2
            x = sorted_values[mid]
            count = np.searchsorted(group, x, side="right")
            count += PRIOR_N * np.searchsorted(prior, x, side="right") / len(prior)
            if count >= threshold:
                hi = mid
            else:
                lo = mid + 1
        return sorted_values[lo] if lo < len(sorted_values) else np.inf

    return min(first_crossing(group), first_crossing(prior))


def encode_post(history, valid, key, parent, interacted, quantiles):
    all_values = np.sort(history["remaining"].to_numpy())
    prior_groups = group_arrays(history, parent, "remaining")
    prior_means = {key: values.mean() for key, values in prior_groups.items()}
    global_mean = all_values.mean()
    group_keys = [parent, key] if interacted else [key]
    known = history.loc[history[key] != MISSING]
    groups = group_arrays(known, group_keys, "remaining")
    if len(group_keys) == 1:
        counts = known.groupby([key, parent], sort=False).size().rename("n").reset_index()
        mode = (counts.sort_values(["n", parent], ascending=[False, True])
                .drop_duplicates(key).set_index(key)[parent].to_dict())

    def summarize(values, prior_key):
        prior = prior_groups.get(prior_key, all_values)
        mean = (values.sum() + PRIOR_N * prior_means.get(prior_key, global_mean)) / (len(values) + PRIOR_N)
        if quantiles:
            return mean, *(mixture_quantile(values, prior, q) for q in (.90, .97))
        return (mean,)

    features = HIST if quantiles else HIST[:1]
    empty = np.empty(0)
    mapping = {}
    for group, values in groups.items():
        if len(group_keys) == 1:
            parent_key = mode[group[0]]
        else:
            parent_key = group[0]
        mapping[group] = summarize(values, parent_key)
    index = pd.MultiIndex.from_frame(valid[group_keys])
    fit = pd.DataFrame.from_dict(mapping, orient="index", columns=features)
    fit.index = pd.MultiIndex.from_tuples(fit.index, names=group_keys)
    mapped = fit.reindex(index).reset_index(drop=True)
    needs_prior = mapped["mean"].isna()
    fallback = {key: summarize(empty, key) for key in prior_groups}
    default = summarize(empty, None)
    controls = pd.DataFrame(index=valid.index)
    for i, name in enumerate(features):
        parents = {key: value[i] for key, value in fallback.items()}
        controls[name] = valid[parent].map(parents).fillna(default[i])
        mapped.loc[needs_prior, name] = controls.loc[needs_prior, name]
    return mapped, controls, needs_prior.mean()


def geo_check(out, hist, val, key, target):
    supported = hist[key].map(hist[key].value_counts()) >= SUPPORT
    counts = (hist.loc[supported & (hist[key] != MISSING)]
              .groupby([key, target], observed=True, sort=False).size().rename("n").reset_index())
    modal = (counts.sort_values(["n", target], ascending=[False, True])
             .drop_duplicates(key).set_index(key)[target])
    guess = val[key].map(modal)
    mask = guess.notna()
    overall = hist[target].mode().iloc[0]
    print(f"{key} → {target} 历史众数在 val: 覆盖={pct(mask.mean())} "
          f"命中={pct((guess[mask] == val.loc[mask, target]).mean())} "
          f"同批全局众数命中={pct((val.loc[mask, target] == overall).mean())}", file=out)


def pti_probe(out, stats, frame, hist, val):
    keys = ["stk_cate_tp_nm", CARRIER, "shpp_chnl"]
    columns = ["median", "p90"]
    fitted = pd.DataFrame(index=val.index, columns=columns, dtype=float)
    for level in (keys, keys[:2], [CARRIER]):
        grouped = hist.groupby(level, observed=True, sort=False)["pti"]
        summary = grouped.quantile([.5, .9]).unstack()
        summary.columns = columns
        summary = summary.loc[grouped.count() >= SUPPORT]
        idx = pd.MultiIndex.from_frame(val[level]) if len(level) > 1 else val[level[0]]
        mapped = summary.reindex(idx).reset_index(drop=True)
        fill = fitted["median"].isna() & mapped["median"].notna()
        fitted.loc[fill] = mapped.loc[fill]
        print(f"PTI {'×'.join(level)} n>=50: {len(summary):,} 个历史组，"
              f"分配 val {fill.sum():,} 行", file=out)
    remaining = fitted["median"].isna()
    fitted.loc[remaining, columns] = hist["pti"].quantile([.5, .9]).to_numpy()
    print(f"PTI 全局回退 {remaining.sum():,} 行；历史中位数 <=0 的 val 行 "
          f"{(fitted['median'] <= 0).sum():,}。", file=out)
    ordered_probe(out, stats, "control:pay_to_issue", frame, val["pti"])
    ordered_probe(out, stats, "pti_ratio", frame, val["pti"] / fitted["median"].where(fitted["median"] > 0))
    ordered_probe(out, stats, "pti_diff", frame, val["pti"] - fitted["median"])
    ordered_probe(out, stats, "pti_minus_p90", frame, val["pti"] - fitted["p90"])


def within_carrier(out, stats, frame, carriers, cutoff):
    """Measure what the five cutoff groups add beyond each carrier's own bias."""
    name = "carrier×weekend_cutoff（扣除服务商）"
    data = frame.assign(carrier=carriers, cutoff=cutoff)
    parent = data.groupby("carrier", observed=True)
    child = data.groupby(["carrier", "cutoff"], observed=True)
    table = child.agg(n=("r50", "size"))
    for col in ("r50", "hit97"):
        table[col] = child[col].mean() - parent[col].mean().reindex(table.index, level="carrier")
    variance = [(table["n"] * table[col] ** 2).sum() / len(frame) / frame[col].var(ddof=0)
                for col in ("r50", "hit97")]
    supported = table.loc[table["n"] >= SUPPORT]
    r_gap = supported["r50"].max() - supported["r50"].min()
    tail_gap = 100 * (supported["hit97"].max() - supported["hit97"].min())
    gains = []
    for col, q in (("r50", .5), ("r97", .97)):
        by_carrier = pinball(data[col] - parent[col].transform("quantile", q=q), q)
        by_cutoff = pinball(data[col] - child[col].transform("quantile", q=q), q)
        gains.append(by_carrier - by_cutoff)
    print(f"\n{name} | 对同服务商的增量 R²={pct(variance[0])} "
          f"Brier 方差占比={pct(variance[1])} | q50/q97 Pinball 增量={gains[0]:+.6f}/{gains[1]:+.6f}h",
          file=out)
    print(table.assign(hit97_pp=table["hit97"] * 100).drop(columns="hit97").to_string(
        float_format=lambda v: f"{v:.5f}"), file=out)
    table.index = [f"{carrier} | {block}" for carrier, block in table.index]
    stats[name] = (table, *variance, r_gap, tail_gap, *gains)


def calendar_probe(out, stats, frame, raw, val):
    time = pd.Series(raw["issue_time"].to_numpy())
    weekday = time.dt.dayofweek.map(dict(enumerate(("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"))))
    block = (time.dt.hour // 6 * 6).astype("Int64").astype("string").str.zfill(2)
    calendar = (weekday + " " + block + ":00").fillna(MISSING)
    cutoff = pd.Series(np.select([time.dt.dayofweek <= 3,
                                  (time.dt.dayofweek == 4) & (time.dt.hour < 18)],
                                  ["Mon-Thu", "Fri before 18:00"], default="Fri since 18:00"),
                       dtype="string")
    cutoff = cutoff.mask(time.dt.dayofweek == 5, "Sat").mask(time.dt.dayofweek == 6, "Sun")
    cutoff = cutoff.mask(time.isna(), MISSING)
    diagnose(out, stats, "issue_weekday×6h", frame, calendar)
    diagnose(out, stats, "weekend_cutoff", frame, cutoff)
    diagnose(out, stats, "carrier×weekend_cutoff", frame, val[CARRIER] + " | " + cutoff)
    within_carrier(out, stats, frame, val[CARRIER], cutoff)


def raw_probe(out, stats, frame, history, valid, candidates, ids):
    for col in candidates:
        a, b = history[col], valid[col]
        if pa.types.is_string(a.type):
            diagnose(out, stats, f"raw:{col}", frame, top_groups(a, b))
            seen = pc.is_in(b, value_set=pc.drop_null(pc.unique(a)))
            labels = pc.if_else(pc.is_null(b), MISSING, pc.if_else(seen, "seen", "unseen"))
            diagnose(out, stats, f"raw_seen:{col}", frame, text_group(labels))
        else:
            numeric = pd.Series(b.to_numpy())
            if pa.types.is_temporal(b.type):
                numeric = numeric.astype("int64").where(numeric.notna())
            ordered_probe(out, stats, f"raw:{col}", frame, numeric)
    for col in ids:
        seen = pc.is_in(valid[col], value_set=history[col].combine_chunks())
        diagnose(out, stats, f"id_seen:{col}", frame,
                 text_group(pc.if_else(seen, "seen", "unseen")))


def analyze_fold(out, raw, test_post, fold, weights, candidates, ids):
    idx = get_split_indices(raw["pay_time"].to_numpy(), raw["sign_time"].to_numpy(), fold)
    hist, val = (raw.take(pa.array(idx[name])) for name in ("train", "val"))
    sign_max = hist["sign_time"].to_numpy().max()
    if sign_max >= fold.split_time:
        raise ValueError("Historical labels cross fold cutoff")
    result = build_baseline(fold, val, weights)
    h, v = (pd.DataFrame({key: text_group(t[key]) for key in
                          (PROVINCE, CARRIER, "stk_cate_tp_nm", "shpp_chnl")})
            for t in (hist, val))
    h["pti"], v["pti"] = elapsed(hist), elapsed(val)
    h["remaining"] = hist[Y].to_numpy() - h["pti"]
    if not np.isfinite(h[["pti", "remaining"]].to_numpy()).all():
        raise ValueError("Invalid historical duration")

    print(f"\n# Fold {fold.number} | train={hist.num_rows:,} val={val.num_rows:,} "
          f"| LGB/CB/NN={'/'.join(f'{w:.2f}' for w in weights)}", file=out)
    print(f"history pay=[{fold.train_start},{fold.calib_start}) sign max={sign_max}; "
          f"val pay=[{fold.split_time},{fold.val_end})", file=out)
    print(f"OOF 已逐包裹核对键、服务商、y、pay_to_issue。基线 mean(y)={result['y'].mean():.5f}h "
          f"mean(q50)={result['q50'].mean():.5f}h mean(r50)={result['r50'].mean():+.5f}h "
          f"SD(r50)={result['r50'].std(ddof=0):.5f}h hit97={pct(result['hit97'].mean())}", file=out)

    stats = {}
    print("\n## B. 邮编前缀、覆盖与严格历史编码", file=out)
    hp, vp = postal(hist), postal(val)
    post_coverage(out, hp, test_post)
    for key in ("post2", "post3", "post4", "post_len", "post_format", "code2", "code3", "code4"):
        a, b = hp[key], vp[key]
        if not pa.types.is_string(a.type):
            a, b = (pd.Series(x.to_numpy(zero_copy_only=False)) for x in (a, b))
        elif key in ("post3", "code2", "code3", "code4"):
            h[key], v[key] = text_group(a), text_group(b)
        diagnose(out, stats, key, result, top_groups(a, b))
    h["city"], v["city"] = (text_group(t["shpp_city_nm"]) for t in (hist, val))
    for key in ("post3", "code2", "code3", "code4"):
        for target in (PROVINCE, "city"):
            geo_check(out, h, v, key, target)
    for key in ("post3", "code2", "code3", "code4"):
        use_quantiles = key in ("post3", "code3")
        scopes = ((PROVINCE, False), (CARRIER, True), (PROVINCE, True)) if use_quantiles else ((PROVINCE, False),)
        for parent, interacted in scopes:
            mapped, control, fallback_rate = encode_post(h, v, key, parent, interacted, use_quantiles)
            label = f"{parent}×{key}" if interacted else key
            print(f"history {label} | val 全退回比例={pct(fallback_rate)}", file=out)
            for feature in mapped:
                ordered_probe(out, stats, f"{label}_hist_{feature}", result, mapped[feature])
                if key == "post3" and interacted:
                    ordered_probe(out, stats, f"control:{parent}_hist_{feature}", result, control[feature])
                if key == "code3" and interacted:
                    ordered_probe(out, stats, f"{label}_delta_{feature}", result,
                                  mapped[feature] - control[feature])

    print("\n## C. 仓内异常与履约日历", file=out)
    pti_probe(out, stats, result, h, v)
    calendar_probe(out, stats, result, val, v)
    print("\n## D. 所有未用原始列的残差分组", file=out)
    raw_probe(out, stats, result, hist, val, candidates, ids)
    return stats


def compare_folds(out, first, second):
    print("\n## 跨折诊断及入选排序", file=out)
    print("相关性采用两折都 n>=50 的同名桶，剔除缺失与 OTHER；分位桶比较相对排序。"
          "Pinball 为验证集同桶最优偏移，桶增量相对本折全局最优偏移。", file=out)
    print("筛选标准：同一目标的桶型 Pearson >=0.50，且两折 r50 R² 均 >=0.10% "
          "或 hit97 Brier 方差占比均 >=0.05%。按通过目标的最小两折方差占比排序。"
          "规则用于确定消融优先级。", file=out)
    summary = []
    for name, (a, *m1) in first.items():
        b, *m2 = second[name]
        common = a.join(b, lsuffix="_1", rsuffix="_2", how="inner")
        common = common.loc[(common["n_1"] >= SUPPORT) & (common["n_2"] >= SUPPORT)
                            & ~common.index.isin([MISSING, OTHER])]
        r, h = (corr(common[f"{key}_1"], common[f"{key}_2"]) for key in ("r50", "hit97"))
        rs, hs = (corr(common[f"{key}_1"], common[f"{key}_2"], "spearman")
                  for key in ("r50", "hit97"))
        mid = min(m1[0], m2[0]) if r >= .5 and min(m1[0], m2[0]) >= .001 else 0.
        tail = min(m1[1], m2[1]) if h >= .5 and min(m1[1], m2[1]) >= .0005 else 0.
        score = max(mid, tail)
        decision = ("推荐入选" if score else "不推荐入选")
        if name.startswith("id_seen:"):
            score, decision = 0., "不推荐入选（标识）"
        if name in ("post2", "post3", "post_format") or name.startswith("post3_hist_"):
            if len(common) <= 1:
                score, decision = 0., "不推荐入选（常量/单桶）"
        if name.startswith("control:") or "×post3_hist_" in name:
            score, decision = 0., "对照项"
        if "×code3_hist_" in name or name == "carrier×weekend_cutoff":
            score, decision = 0., "联合信号，入选看扣除父组后的增量"
        summary.append((score, name, len(common), r, h, rs, hs, m1, m2, decision))
    print("名称 | 共同桶 | Pearson r50/hit97 | Spearman r50/hit97 | r50 R² F1/F2 | "
          "r50极差h F1/F2 | hit97极差pp F1/F2 | hit97 Brier F1/F2 | "
          "q50/q97桶 Pinball 增量h F1/F2 | 建议", file=out)
    for _, name, n, r, h, rs, hs, m1, m2, decision in sorted(summary, reverse=True):
        print(f"{name} | {n} | {r:+.4f}/{h:+.4f} | {rs:+.4f}/{hs:+.4f} | "
              f"{pct(m1[0])}/{pct(m2[0])} | {m1[2]:.4f}/{m2[2]:.4f} | "
              f"{m1[3]:.4f}/{m2[3]:.4f} | {pct(m1[1])}/{pct(m2[1])} | "
              f"{m1[4]:+.5f}/{m2[4]:+.5f}, {m1[5]:+.5f}/{m2[5]:+.5f} | {decision}", file=out)


def peak_gib():
    if sys.platform == "win32":
        import psutil
        peak = psutil.Process().memory_info().peak_wset
    else:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak *= 1024
    return peak / 1024**3


def main():
    start = perf_counter()
    out = StringIO()
    print("# F4 v0.5.2 Global 两折验证残差探测\n"
          "y、q50/q97 为支付至签收总小时。r50=y-q50，hit97=1[y>q97]。"
          "Global 由 OOF 原始分位按报告权重重算。\n"
          "历史剩余小时=y-pay_to_issue。先验经验分布以 50 个等权伪样本的总权重"
          "与组内经验分布混合，取混合分布的均值、P90、P97。单字段已见组用该组"
          "历史众数省份作先验，未见组用该行省份；交互按该行省份或服务商回退，再退全局。\n"
          "post2/3/4 为清洗后字面前缀，code2/3/4 为移除 PC_ 后的前缀。"
          "数值分桶取 val 分位点，重复边界合并，缺失单列；类别组由历史频数 Top 10 决定。"
          "组内均值、方差解释度与 Pinball 潜力均描述该批 OOF 残差，实际收益需独立重训评估。"
          "n>=50 的极差含 OTHER 与缺失，top named range 仅含有名称的常见组。\n", file=out)
    sources = source_columns("lgb_baseline.py", "SOURCE_FEATURES")
    if sources != source_columns("nn_quantile_v05.py", "SOURCE"):
        raise ValueError("Tree and NN source feature lists differ")
    candidates, ids = inventory(out, sources)
    needed = {ID, Y, "sign_time", "pay_time", "issue_time", POST, CARRIER, PROVINCE,
              "shpp_city_nm", "stk_cate_tp_nm", "shpp_chnl", *candidates, *ids}
    raw = read(TRAIN, sorted(needed))
    test_post = postal(read(TEST, [POST]))
    metrics = []
    for fold, weights in zip(get_rolling_folds(), blend_weights(), strict=True):
        print(f"Fold {fold.number}: aligning OOF and probing features...", flush=True)
        metrics.append(analyze_fold(out, raw, test_post, fold, weights, candidates, ids))
    compare_folds(out, *metrics)
    print(f"\n完成 | 耗时 {perf_counter()-start:.2f} s | 进程峰值驻留内存 {peak_gib():.3f} GiB",
          file=out)
    REPORT.write_text(out.getvalue(), encoding="utf-8")
    print(f"Report written: {REPORT.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()

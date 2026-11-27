"""按折构造进仓压力、历史分段耗时和交叉拟合路线特征。"""

from __future__ import annotations

import gc
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from src.cv import RollingFold
from src.models.lgb_baseline import ONE_HOUR, numpy_column

LOAD_GROUPS = ("stk_cate_tp_nm", "shpp_chnl", "lgs_company_nm", "start_airport_cd")
SEGMENTS = (
    ("wh", "issue_time", "goods_send_time", ("stk_cate_tp_nm", "lgs_company_nm")),
    ("air", "goods_send_time", "takeoff_time", ("start_airport_cd", "shpp_chnl")),
    ("customs", "takeoff_time", "customs_clear_time", ("end_airport_cd", "shpp_chnl")),
    ("mid", "goods_send_time", "accept_time", ("shpp_chnl", "lgs_company_nm")),
    ("last", "accept_time", "sign_time", ("lgs_company_nm", "shpp_prvn_nm")),
)
ROUTES = (
    ("channel_state", ("shpp_chnl", "shpp_prvn_nm")),
    ("carrier_state", ("lgs_company_nm", "shpp_prvn_nm")),
    ("warehouse_airports", ("stk_cate_tp_nm", "start_airport_cd", "end_airport_cd")),
    ("channel_business", ("shpp_chnl", "business_tp")),
)
VOLUME_NAMES = tuple(f"load_{key}_{stat}" for key in LOAD_GROUPS
                     for stat in ("vol_24h", "vol_72h", "vol_168h", "ratio_24h", "ratio_72h"))
SEGMENT_NAMES = tuple(f"seg_{segment}_{key}_{stat}" for segment, _, _, keys in SEGMENTS
                      for key in keys for stat in ("p50_3d", "p90_7d", "ratio_3d"))
ROUTE_NAMES = tuple(f"route_{route}_{stat}" for route, _ in ROUTES
                    for stat in ("p50", "p90", "p97", "spread"))
FEATURE_NAMES = (*VOLUME_NAMES, *SEGMENT_NAMES, *ROUTE_NAMES)
WINDOWS = np.array([24, 72, 168], dtype="timedelta64[h]")


def vocabulary(column):
    return pc.drop_null(pc.unique(column))


def group_codes(column, values) -> np.ndarray:
    matched = pc.index_in(column, value_set=values)
    return pc.fill_null(matched, -1).to_numpy(zero_copy_only=False)


def sorted_groups(codes: np.ndarray, times: np.ndarray | None = None):
    """返回有效行排序后的索引和各组的连续切片。"""
    rows = np.flatnonzero(codes >= 0)
    order = np.argsort(codes[rows], kind="stable") if times is None else np.lexsort(
        (times[rows], codes[rows]),
    )
    rows = rows[order]
    groups, starts = np.unique(codes[rows], return_index=True)
    ends = np.r_[starts[1:], len(rows)]
    return rows, {int(group): slice(first, last) for group, first, last in zip(groups, starts, ends)}


def event_counts(history: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """统计 [查询时间-窗口, 查询时间)，同一时刻的订单互不计数。"""
    upper = np.searchsorted(history, queries, side="left")
    lower = np.searchsorted(history, queries[:, None] - WINDOWS[None, :], side="left")
    return (upper[:, None] - lower).astype(np.float32)


def volume_features(dataset, fold, tables, issue_times, features):
    issue = ds.field("issue_time")
    latest = max(times.max() for times in issue_times).astype("datetime64[ms]").item()
    days = int((fold.calib_start - fold.train_start) / np.timedelta64(1, "D"))
    for key in LOAD_GROUPS:
        # 进仓事件在发生时可见。只用训练支付窗口中切分前的进仓量作常态基准。
        history = dataset.to_table(columns=[key, "issue_time", "pay_time"], filter=issue <= latest,
                                   use_threads=False)
        times = numpy_column(history, "issue_time")
        pay = numpy_column(history, "pay_time")
        values = vocabulary(history[key])
        codes = group_codes(history[key], values)
        in_base = ((pay >= fold.train_start) & (pay < fold.calib_start)
                   & (times < fold.split_time) & (codes >= 0))
        daily = np.bincount(codes[in_base], minlength=len(values)).astype(np.float64) / days
        order, groups = sorted_groups(codes, times)
        ordered_times = times[order]
        del history, times, pay, codes, order, in_base
        for table, query_times, output in zip(tables, issue_times, features):
            code = group_codes(table[key], values)
            query_order, queries = sorted_groups(code)
            out = [np.full(len(table), np.nan, dtype=np.float32) for _ in range(5)]
            for group, span in queries.items():
                rows = query_order[span]
                count = event_counts(ordered_times[groups[group]], query_times[rows])
                for i in range(3):
                    out[i][rows] = count[:, i]
                if daily[group] > 0:
                    out[3][rows] = count[:, 0] / daily[group]
                    out[4][rows] = count[:, 1] / (3 * daily[group])
            for name, array in zip(("vol_24h", "vol_72h", "vol_168h", "ratio_24h", "ratio_72h"), out):
                output[f"load_{key}_{name}"] = array
        del ordered_times


def segment_statistics(end, issue, duration, in_train_window, dates):
    """输入按结束时间排序的历史组。每个锚点只查询此前已观测事件。"""
    lookup = np.full((len(dates), 3), np.nan, dtype=np.float32)
    right = np.searchsorted(end, dates, side="left")
    left3 = np.searchsorted(end, dates - np.timedelta64(3, "D"), side="left")
    left7 = np.searchsorted(end, dates - np.timedelta64(7, "D"), side="left")
    # 若源数据有环节早于进仓的倒挂，事件最早也要等进仓后才可用。
    inverted = np.any(end < issue)
    for i, (a, b, stop) in enumerate(zip(left3, left7, right)):
        if stop == 0:
            continue
        if inverted:
            recent = duration[b:stop][issue[b:stop] < dates[i]]
            short = duration[a:stop][issue[a:stop] < dates[i]]
            baseline = duration[:stop][in_train_window[:stop] & (issue[:stop] < dates[i])]
        else:
            recent, short = duration[b:stop], duration[a:stop]
            baseline = duration[:stop][in_train_window[:stop]]
        normal = np.median(baseline) if len(baseline) else np.nan
        if len(recent):
            median7, p90 = np.quantile(recent, [.50, .90])
            lookup[i, 1] = p90
        if len(short) >= 15:
            p50 = np.median(short)
        elif len(recent) >= 15:
            p50 = median7
        else:
            p50 = normal
        lookup[i, 0] = p50
        if normal > 0:
            lookup[i, 2] = p50 / normal
    return lookup


def segment_features(dataset, fold, tables, issue_times, features):
    raw_dates = [np.minimum(time.astype("datetime64[D]"), fold.split_time) for time in issue_times[:2]]
    dates = np.unique(np.concatenate([*raw_dates, [fold.split_time]]))
    date_codes = [np.searchsorted(dates, date) for date in raw_dates] + [len(dates) - 1]
    cutoff = fold.split_time.astype("datetime64[ms]").item()
    for segment, start_field, end_field, keys in SEGMENTS:
        # 过程时间列只在历史查询中投影，模型输入的包裹表始终没有这些列。
        fields = list(dict.fromkeys(["issue_time", "pay_time", start_field, end_field, *keys]))
        history = dataset.to_table(columns=fields, filter=(ds.field(end_field) < cutoff)
                                   & ds.field(start_field).is_valid(), use_threads=False)
        ended = numpy_column(history, end_field)
        issue = numpy_column(history, "issue_time")
        pay = numpy_column(history, "pay_time")
        duration = (ended - numpy_column(history, start_field)) / ONE_HOUR
        valid = (duration >= 0) & (duration <= 720) & ~np.isnat(issue)
        in_train = (pay >= fold.train_start) & (pay < fold.calib_start)
        print(f"历史分段 {segment}：切分前有效事件 {np.count_nonzero(valid):,} 条。", flush=True)
        for key in keys:
            values = vocabulary(history[key])
            codes = np.where(valid, group_codes(history[key], values), -1)
            order, groups = sorted_groups(codes, ended)
            lookup = np.full((len(values) + 1, len(dates), 3), np.nan, dtype=np.float32)
            for group, span in groups.items():
                rows = order[span]
                lookup[group] = segment_statistics(
                    ended[rows], issue[rows], duration[rows], in_train[rows], dates,
                )
            for table, d, output in zip(tables, date_codes, features):
                code = group_codes(table[key], values)
                for i, stat in enumerate(("p50_3d", "p90_7d", "ratio_3d")):
                    output[f"seg_{segment}_{key}_{stat}"] = lookup[code, d, i]
            del order, codes, lookup
        del history, ended, issue, duration, pay, valid, in_train
        gc.collect()


def route_codes(tables, fields):
    """训练词表编码组合键，空值用 0 代表 __NA__，未见词项用未匹配键。"""
    keys = [np.zeros(len(table), dtype=np.int64) for table in tables]
    known = [np.ones(len(table), dtype=bool) for table in tables]
    for field in fields:
        values = vocabulary(tables[0][field])
        for i, table in enumerate(tables):
            code = group_codes(table[field], values)
            missing = pc.is_null(table[field]).to_numpy(zero_copy_only=False)
            known[i] &= (code >= 0) | missing
            keys[i] *= len(values) + 1
            keys[i] += code + 1
    for key, seen in zip(keys, known):
        key[~seen] = -1
    return keys


def route_statistics(keys, y):
    """组内按时效排序，直接按线性分位点位置取值并做全局先验平滑。"""
    levels = np.array([.50, .90, .97])
    parent = np.quantile(y, levels).astype(np.float32)
    order = np.lexsort((y, keys))
    unique, first, n = np.unique(keys[order], return_index=True, return_counts=True)
    ordered = y[order]
    rank = (n[:, None] - 1) * levels
    lo = np.floor(rank).astype(np.int64)
    hi = np.ceil(rank).astype(np.int64)
    left, right = ordered[first[:, None] + lo], ordered[first[:, None] + hi]
    stat = left + (right - left) * (rank - lo)
    smooth = (n[:, None] * stat + 30 * parent) / (n[:, None] + 30)
    return unique, np.vstack([smooth, parent]).astype(np.float32)


def route_lookup(keys, groups, stats):
    idx = np.searchsorted(groups, keys)
    safe = np.minimum(idx, len(groups) - 1)
    idx[groups[safe] != keys] = len(groups)
    return stats[idx]


def route_features(tables, remaining, features):
    pay = numpy_column(tables[0], "pay_time").astype("datetime64[D]")
    day_blocks = np.array_split(np.unique(pay), 5)
    if any(len(block) == 0 for block in day_blocks):
        raise ValueError("路线 OOF 需要至少五个不同的训练支付日")
    print("路线 OOF 支付日块 " + ", ".join(f"[{block[0]}, {block[-1]}]" for block in day_blocks), flush=True)
    block_id = np.searchsorted([block[-1] for block in day_blocks], pay)
    for route, fields in ROUTES:
        keys = route_codes(tables, fields)
        train_out = np.empty((len(keys[0]), 3), dtype=np.float32)
        for index in range(5):
            hold = block_id == index
            groups, stats = route_statistics(keys[0][~hold], remaining[~hold])
            train_out[hold] = route_lookup(keys[0][hold], groups, stats)
        groups, stats = route_statistics(keys[0], remaining)
        arrays = (train_out, *(route_lookup(key, groups, stats) for key in keys[1:]))
        for arr, output in zip(arrays, features):
            for i, stat in enumerate(("p50", "p90", "p97")):
                output[f"route_{route}_{stat}"] = np.ascontiguousarray(arr[:, i])
            output[f"route_{route}_spread"] = arr[:, 2] - arr[:, 0]
        del train_out, arrays, keys
        gc.collect()


def build_dynamic_features(dataset: ds.Dataset, fold: RollingFold,
                           train: pa.Table, calib: pa.Table, val: pa.Table,
                           remaining: np.ndarray) -> tuple[pa.Table, pa.Table, pa.Table]:
    """保持每个输入表的逐行顺序，返回三张同列序的 float32 特征表。"""
    start = perf_counter()
    tables = (train, calib, val)
    assert len(remaining) == len(train)
    issue_times = tuple(numpy_column(table, "issue_time") for table in tables)
    assert all(not np.isnat(times).any() for times in issue_times)
    features = ({}, {}, {})
    volume_features(dataset, fold, tables, issue_times, features)
    segment_features(dataset, fold, tables, issue_times, features)
    route_features(tables, remaining, features)
    result = []
    for original, columns in zip(tables, features):
        assert tuple(columns) == FEATURE_NAMES
        assert all(arr.dtype == np.float32 and len(arr) == len(original)
                   and not np.isinf(arr).any() for arr in columns.values())
        result.append(pa.table(columns))
    print(f"Fold {fold.number} 动态特征 {len(FEATURE_NAMES)} 列，全部 float32、无 inf，"
          f"耗时 {perf_counter()-start:.1f} 秒。", flush=True)
    return tuple(result)


def build_route_only_features(dataset: ds.Dataset, fold: RollingFold, train: pa.Table,
                              calib: pa.Table, val: pa.Table,
                              remaining: np.ndarray) -> tuple[pa.Table, pa.Table, pa.Table]:
    """同一训练回调接口，仅从输入表构造 16 列路线特征。"""
    start = perf_counter()
    tables = (train, calib, val)
    assert len(remaining) == len(train)
    columns = ({}, {}, {})
    route_features(tables, remaining, columns)
    for table, values in zip(tables, columns):
        assert tuple(values) == ROUTE_NAMES
        assert all(arr.dtype == np.float32 and len(arr) == len(table)
                   and not np.isinf(arr).any() for arr in values.values())
    print(f"Fold {fold.number} 路线特征 {len(ROUTE_NAMES)} 列，全部 float32、无 inf、顺序一致，"
          f"耗时 {perf_counter()-start:.1f} 秒。", flush=True)
    return tuple(pa.table(values) for values in columns)

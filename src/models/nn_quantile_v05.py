"""F4 v0.5 剩余时效分位数训练、缓存融合和 CPU 冒烟测试。"""

from __future__ import annotations

import argparse
import gc
import sys
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import dataclass
from importlib.abc import MetaPathFinder
from math import cos, pi
from pathlib import Path
from re import fullmatch
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from configs.paths import OOF_DIR, OUTPUT_DIR, TRAIN_PARQUET
from src.cv import get_rolling_folds

CARRIER = "lgs_company_nm"
TARGET = "y_total_hours"
ONE_HOUR = np.timedelta64(1, "h")
CAT_FEATURES = (
    "shpp_prvn_nm", "shpp_city_nm", "stk_cate_tp_nm", "shpp_chnl", CARRIER,
    "combine_flag", "combine_type", "start_airport_cd", "end_airport_cd",
    "mode_category", "business_tp", "operation_type", "route_cat", "sale_area",
)
V06_CAT_FEATURES = ("issue_weekday_6h", "carrier_weekend_cutoff")
PTI_GROUP = ("stk_cate_tp_nm", CARRIER, "shpp_chnl")
SOURCE = ("pay_time", "issue_time", "pkg_goods_cnt", "weight", "send_country_nm", *CAT_FEATURES)
ROUTES = (
    ("channel_state", ("shpp_chnl", "shpp_prvn_nm")),
    ("carrier_state", (CARRIER, "shpp_prvn_nm")),
    ("warehouse_airports", ("stk_cate_tp_nm", "start_airport_cd", "end_airport_cd")),
    ("channel_business", ("shpp_chnl", "business_tp")),
)
QUANTILES = (0.15, 0.35, 0.50, 0.75, 0.88, 0.93, 0.97, 0.99)
Q_COLUMNS = tuple(f"q{round(q * 100):02}" for q in QUANTILES)
ID_FIELDS = [("fold", pa.int8()), ("pkg_no", pa.string()), (CARRIER, pa.string())]
PRED_FIELDS = [("pred_mean", pa.float32()), *((name, pa.float32()) for name in Q_COLUMNS)]
SCHEMAS = {
    "calib": pa.schema([*ID_FIELDS, ("pay_time", pa.timestamp("ms")),
                        ("pay_to_issue", pa.float32()), ("is_censored", pa.bool_()),
                        ("y_obs", pa.float64()), ("elapsed_at_split", pa.float64()),
                        ("y_calib_imputed", pa.float64()), *PRED_FIELDS]),
    "val": pa.schema([*ID_FIELDS, (TARGET, pa.float64()),
                      ("pay_to_issue", pa.float32()), *PRED_FIELDS]),
}
TREE_PREFIXES = ("lgb_q_v031", "cb_q_v04")
DEFAULT_NN_PREFIX = "nn_q_v05"
BLENDS = ("global", "per_quantile")
BLOCKED = {"lightgbm", "catboost", "numba"}


class BlockTreeImports(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED:
            self.attempted.add(fullname)
            raise ModuleNotFoundError(f"NN 训练已阻断 {fullname}", name=fullname)

    def __init__(self):
        self.attempted = set()


def numpy_column(table, name):
    return table[name].to_numpy(zero_copy_only=False)


def pay_window(start, end):
    pay = ds.field("pay_time")
    return (pay >= start.astype("datetime64[ms]").item()) & (pay < end.astype("datetime64[ms]").item())


def read_fold(dataset, fold, smoke):
    # 在扫描时隔离未签收标签。完整校准窗保留删失行的特征和标识。
    cutoff = fold.split_time.astype("datetime64[ms]").item()
    known = ds.field("sign_time") < cutoff
    train_window = pay_window(fold.train_start, fold.calib_start)
    calib_window = pay_window(fold.calib_start, fold.calib_end)
    val_window = pay_window(fold.split_time, fold.val_end)

    def read(columns, window, limit):
        if smoke:
            return dataset.head(limit, columns=columns, filter=window, use_threads=False)
        return dataset.to_table(columns=columns, filter=window, use_threads=False)

    train = read([*SOURCE, TARGET], train_window & known, 8000)
    calib = read(["pkg_no", *SOURCE], calib_window, 2000)
    val = read(["pkg_no", *SOURCE], val_window, 2000)
    # 前 2000 个已签收包裹一定涵盖完整校准窗前 2000 行中的已签收子集。
    signed = read(["pkg_no", TARGET], calib_window & known, 2000)
    issue = numpy_column(calib, "issue_time")
    if np.any(np.isnat(issue) | (issue >= fold.split_time)):
        raise ValueError(f"Fold {fold.number} 的校准窗含切分时尚未流入的样本")
    index = pc.index_in(calib["pkg_no"], value_set=signed["pkg_no"].combine_chunks())
    censored = pc.is_null(index).to_numpy(zero_copy_only=False)
    observed = pc.take(signed[TARGET], index).to_numpy(zero_copy_only=False)
    assert len(train) and len(val) and (~censored).any()
    assert np.array_equal(np.isnan(observed), censored)
    if not smoke:
        assert len(signed) == (~censored).sum()
    return train, calib, val, val_window, censored, observed


def base_features(table):
    elapsed = ((numpy_column(table, "issue_time") - numpy_column(table, "pay_time"))
               / ONE_HOUR).astype(np.float32)
    count = pc.cast(table["pkg_goods_cnt"], pa.int32())
    weight = pc.cast(table["weight"], pa.float32())
    items = count.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    weights = weight.to_numpy(zero_copy_only=False)
    return pa.table({
        "pay_to_issue": elapsed,
        "pay_hour": pc.cast(pc.hour(table["pay_time"]), pa.int32()),
        "pay_dayofweek": pc.cast(pc.day_of_week(table["pay_time"]), pa.int32()),
        "issue_hour": pc.cast(pc.hour(table["issue_time"]), pa.int32()),
        "issue_dayofweek": pc.cast(pc.day_of_week(table["issue_time"]), pa.int32()),
        "pkg_goods_cnt": count, "weight": weight, "log1p_weight": np.log1p(weights),
        "weight_per_item": weights / np.maximum(items, np.float32(1)),
        "send_country_isna": pc.cast(pc.is_null(table["send_country_nm"]), pa.int8()),
        "has_airport": pc.cast(pc.is_valid(table["start_airport_cd"]), pa.int8()),
    }), elapsed


def route_codes(tables, fields):
    keys = [np.zeros(len(table), dtype=np.int64) for table in tables]
    known = [np.ones(len(table), dtype=bool) for table in tables]
    for field in fields:
        values = pc.drop_null(pc.unique(tables[0][field]))
        for key, seen, table in zip(keys, known, tables):
            matches = pc.index_in(table[field], value_set=values)
            codes = pc.fill_null(matches, -1).to_numpy(zero_copy_only=False)
            missing = pc.is_null(table[field]).to_numpy(zero_copy_only=False)
            seen &= (codes >= 0) | missing
            key *= len(values) + 1
            key += codes + 1
    for key, seen in zip(keys, known):
        key[~seen] = -1
    return keys


def grouped_quantiles(keys, y, levels):
    order = np.lexsort((y, keys))
    unique, first, n = np.unique(keys[order], return_index=True, return_counts=True)
    ordered = y[order]
    rank = (n[:, None] - 1) * levels
    lo, hi = np.floor(rank).astype(np.int64), np.ceil(rank).astype(np.int64)
    left, right = ordered[first[:, None] + lo], ordered[first[:, None] + hi]
    stat = left + (right - left) * (rank - lo)
    return unique, n, stat


def route_statistics(keys, y):
    levels = np.array([.50, .90, .97])
    parent = np.quantile(y, levels).astype(np.float32)
    unique, n, stat = grouped_quantiles(keys, y, levels)
    smooth = (n[:, None] * stat + 30 * parent) / (n[:, None] + 30)
    return unique, np.vstack([smooth, parent]).astype(np.float32)


def route_lookup(keys, groups, stats):
    idx = np.searchsorted(groups, keys)
    idx[groups[np.minimum(idx, len(groups) - 1)] != keys] = len(groups)
    return stats[idx]


def time_decay_weights(train, half_life):
    if half_life == 0:
        return None
    pay_time = numpy_column(train, "pay_time")
    if np.isnat(pay_time).any():
        raise ValueError("Training pay_time contains missing timestamps")
    age_days = (pay_time.max() - pay_time) / np.timedelta64(24, "h")
    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp2(-age_days / half_life)
    return (weights / weights.mean()).astype(np.float32)


def payment_day_blocks(train, smoke):
    pay = numpy_column(train, "pay_time").astype("datetime64[D]")
    days = np.unique(pay)
    if smoke and len(days) < 5:
        # 真实数据的前 8000 行只覆盖一天，仍用五个互斥块测试折外统计。
        print(f"冒烟路线 OOF：{len(days)} 个支付日，按原始行序分五块。")
        return np.repeat(np.arange(5), [len(b) for b in np.array_split(pay, 5)])
    if len(days) < 5:
        raise ValueError("路线 OOF 需要至少五个训练支付日")
    return np.searchsorted([b[-1] for b in np.array_split(days, 5)], pay)


def build_route_only_features(tables, remaining, blocks):
    # 等价内联 dynamic_features 的路线子集，该模块顶层会导入 LightGBM。
    columns = ({}, {}, {})
    for route, fields in ROUTES:
        train_key, calib_key, val_key = route_codes(tables, fields)
        results = np.empty((len(train_key), 3), dtype=np.float32)
        for block in range(5):
            hold = blocks == block
            stats = route_statistics(train_key[~hold], remaining[~hold])
            results[hold] = route_lookup(train_key[hold], *stats)
        stats = route_statistics(train_key, remaining)
        for array, output in zip((results, route_lookup(calib_key, *stats),
                                  route_lookup(val_key, *stats)), columns):
            for i, suffix in enumerate(("p50", "p90", "p97")):
                output[f"route_{route}_{suffix}"] = np.ascontiguousarray(array[:, i])
            output[f"route_{route}_spread"] = array[:, 2] - array[:, 0]
    return tuple(pa.table(result) for result in columns)


def build_pti_features(tables, elapsed, blocks):
    group_keys = route_codes(tables, PTI_GROUP)
    carrier_keys = route_codes(tables, (CARRIER,))
    levels = np.array([.50, .90])

    def fit_history(history):
        y = elapsed[0][history]
        group_ids, _, group_stats = grouped_quantiles(group_keys[0][history], y, levels)
        carrier_ids, _, carrier_stats = grouped_quantiles(carrier_keys[0][history], y, levels)
        return (group_ids, np.vstack([group_stats, [np.nan, np.nan]])), (
            carrier_ids, np.vstack([carrier_stats, np.quantile(y, levels)]))

    def lookup(group, carrier, group_history, carrier_history):
        stats = route_lookup(group, *group_history)
        missing = np.isnan(stats[:, 0])
        stats[missing] = route_lookup(carrier[missing], *carrier_history)
        return stats.astype(np.float32, copy=False)

    train_stats = np.empty((len(tables[0]), len(levels)), dtype=np.float32)
    for block in range(5):
        hold = blocks == block
        train_stats[hold] = lookup(group_keys[0][hold], carrier_keys[0][hold], *fit_history(~hold))
    full_history = fit_history(slice(None))
    stats = (train_stats, *(lookup(group_keys[i], carrier_keys[i], *full_history) for i in (1, 2)))
    return tuple({
        "pti_minus_p90": pti - p90,
        "pti_diff": pti - median,
        "pti_ratio": pti / np.maximum(median, np.float32(.5)),
    } for pti, (median, p90) in zip(elapsed, (values.T for values in stats)))


def add_v06_categories(table, base):
    weekday, hour = (numpy_column(base, name) for name in ("issue_dayofweek", "issue_hour"))
    weekday_6h = pc.binary_join_element_wise(
        pc.cast(pa.array(weekday), pa.string()), pc.cast(pa.array(hour // 6), pa.string()), "_")
    # 与探针一致，星期一至周四一档，周五 18:00 起进入截单后档。
    cutoff = np.select(
        [weekday <= 3, (weekday == 4) & (hour < 18), weekday == 5, weekday == 6],
        ["Mon-Thu", "Fri before 18:00", "Sat", "Sun"], default="Fri since 18:00",
    )
    carrier_cutoff = pc.binary_join_element_wise(
        pc.fill_null(pc.cast(table[CARRIER], pa.string()), "<missing>"),
        pa.array(cutoff), " | ")
    return table.append_column("issue_weekday_6h", weekday_6h).append_column(
        "carrier_weekend_cutoff", carrier_cutoff)


def tail_median(history, elapsed):
    start = np.searchsorted(history, elapsed, side="right")
    counts = len(history) - start
    median = np.full(elapsed.shape, np.nan)
    valid = counts > 0
    first, n = start[valid], counts[valid]
    median[valid] = (history[first + (n - 1) // 2] + history[first + n // 2]) / 2
    return median, counts


def impute_censored(train, calib, censored, observed, elapsed):
    # 与 v0.3.1/v0.4 的历史尾部中位数、回退和业务下界一致。
    imputed = observed.copy()
    if censored.any():
        train_groups, calib_groups = (numpy_column(table, CARRIER) for table in (train, calib))
        y = numpy_column(train, TARGET)
        overall = np.sort(y)
        for carrier in np.unique(calib_groups[censored]):
            mask = censored & (calib_groups == carrier)
            history = np.sort(y[train_groups == carrier])
            medians, counts = tail_median(history, elapsed[mask])
            backup = counts < 20
            medians[backup], _ = tail_median(overall, elapsed[mask][backup])
            imputed[mask] = np.fmax(medians, elapsed[mask] + 24.0)
    return imputed


@dataclass(frozen=True)
class NumericScale:
    lower: float
    upper: float
    log: bool
    mean: float
    std: float
    has_missing: bool

    @classmethod
    def fit(cls, values):
        finite = values[np.isfinite(values)].astype(np.float64, copy=False)
        has_missing = len(finite) != len(values)
        if not finite.size:
            return cls(0., 0., False, 0., 1., has_missing)
        lower, median, upper = np.quantile(finite, (.005, .5, .995))
        left, right = median - lower, upper - median
        # 只对训练跨度大且两侧尾长明显不对称的列做有符号对数变换。
        use_log = upper - lower >= 20 and max(left, right) > 4 * max(min(left, right), 1e-6)
        clipped = cls.warp(finite, lower, upper, use_log)
        return cls(lower, upper, use_log, clipped.mean(), max(clipped.std(), 1e-6), has_missing)

    @staticmethod
    def warp(values, lower, upper, log):
        clipped = np.clip(values, lower, upper)
        return np.sign(clipped) * np.log1p(np.abs(clipped)) if log else clipped

    def apply(self, values, output):
        missing = ~np.isfinite(values)
        values = np.where(missing, self.lower, values).astype(np.float64, copy=False)
        output[:] = (self.warp(values, self.lower, self.upper, self.log) - self.mean) / self.std
        output[missing] = 0
        return missing


def prepare_features(tables, bases, routes, cat_features, device):
    sizes, dictionaries = [], {}
    for name in cat_features:
        counts = pc.value_counts(tables[0][name])
        vocab = pc.filter(counts.field("values"), pc.greater_equal(counts.field("counts"), 5))
        dictionaries[name] = pc.drop_null(vocab)
        sizes.append(len(dictionaries[name]) + 1)
    names = [*bases[0].column_names, *routes[0].column_names]
    scales = {name: NumericScale.fit(numpy_column(base, name))
              for base in (bases[0], routes[0]) for name in base.column_names}
    mask_columns = {name: len(names) + i for i, name in
                    enumerate(name for name in names if scales[name].has_missing)}
    result = []
    for table, base, route in zip(tables, bases, routes):
        categories = np.empty((len(table), len(sizes)), dtype=np.int32)
        numbers = np.empty((len(table), len(names) + len(mask_columns)), dtype=np.float32)
        for i, (name, vocab) in enumerate(dictionaries.items()):
            matches = pc.index_in(table[name], value_set=vocab)
            categories[:, i] = pc.fill_null(matches, -1).to_numpy(zero_copy_only=False) + 1
        for i, name in enumerate(names):
            source = base if name in base.column_names else route
            missing = scales[name].apply(numpy_column(source, name), numbers[:, i])
            if name in mask_columns:
                numbers[:, mask_columns[name]] = missing
        assert np.isfinite(numbers).all()
        result.append(tuple(torch.from_numpy(x).to(device) for x in (categories, numbers)))
    print(f"输入 {len(sizes) + len(names)} 列，{len(sizes)} 类别 / {len(names)} 数值，"
          f"{len(mask_columns)} 列缺失掩码。signed_log1p："
          f"{', '.join(name for name, scale in scales.items() if scale.log)}")
    return result, sizes, len(names)


class PeriodicEncoding(nn.Module):
    def __init__(self, features, frequency_count=8):
        super().__init__()
        self.frequency = nn.Parameter(torch.randn(features, frequency_count) * .1)
        # 每个数值列独立做 16 → 8 线性投影。
        self.weight = nn.Parameter(torch.empty(features, 2 * frequency_count, frequency_count))
        self.bias = nn.Parameter(torch.zeros(features, frequency_count))
        nn.init.uniform_(self.weight, -1 / (2 * frequency_count) ** .5, 1 / (2 * frequency_count) ** .5)

    def forward(self, x):
        angle = (2 * torch.pi) * x.unsqueeze(-1) * self.frequency
        waves = torch.cat((angle.sin(), angle.cos()), dim=-1)
        return F.silu(torch.bmm(waves.transpose(0, 1), self.weight).transpose(0, 1) + self.bias).flatten(1)


class CrossLayer(nn.Module):
    def __init__(self, width, rank):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width)

    def forward(self, origin, x):
        return x + origin * self.up(self.down(x))


class ResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.layers = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(),
                                    nn.Dropout(dropout), nn.Linear(width, width), nn.Dropout(dropout * 2 / 3))

    def forward(self, x):
        return x + self.layers(x)


class QuantileNetwork(nn.Module):
    def __init__(self, sizes, numeric_count, mask_count, dropout=.15, emb_dropout=.10):
        super().__init__()
        width = 256
        dimensions = [min(32, max(4, round(1.6 * size ** .56))) for size in sizes]
        # 0 是所有低频、缺失和未知类别共用的可学习向量。
        self.embeddings = nn.ModuleList(nn.Embedding(size, dim) for size, dim in zip(sizes, dimensions))
        self.cat_dropout = nn.Dropout(emb_dropout)
        self.numeric_count = numeric_count
        self.periodic = PeriodicEncoding(numeric_count)
        numeric_width = numeric_count * (self.periodic.frequency.shape[1] + 1) + mask_count
        self.project = nn.Sequential(nn.Linear(sum(dimensions) + numeric_width, width),
                                     nn.LayerNorm(width), nn.SiLU())
        self.cross = nn.ModuleList(CrossLayer(width, 64) for _ in range(2))
        self.resnet = nn.Sequential(*(ResidualBlock(width, dropout) for _ in range(3)))
        self.merge = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, width), nn.SiLU())
        self.head = nn.Linear(width, len(QUANTILES))
        self.register_buffer("levels", torch.tensor(QUANTILES))

    def forward(self, cats, numbers):
        embeddings = torch.cat([emb(cats[:, i]) for i, emb in enumerate(self.embeddings)], dim=1)
        periodic = self.periodic(numbers[:, :self.numeric_count])
        x = self.project(torch.cat((self.cat_dropout(embeddings), periodic, numbers), dim=1))
        crossed = x
        for layer in self.cross:
            crossed = layer(x, crossed)
        # 用 FP32 累加，避免 AMP 舍入吞掉小增量。
        increments = F.softplus(self.head(self.merge(torch.cat((crossed, self.resnet(x)), dim=1))).float())
        return torch.cat((increments[:, :1] + 1., increments[:, 1:] + 1e-4), dim=1).cumsum(dim=1)

    def pinball(self, prediction, truth, weights=None, sample_weights=None):
        err = truth[:, None] - prediction
        loss = torch.maximum(self.levels * err, (self.levels - 1) * err)
        if weights is not None:
            loss = loss * weights
        if sample_weights is not None:
            loss = loss * sample_weights[:, None]
        return loss.mean()


@torch.no_grad()
def infer(model, features, batch_size, device, indices=None, labels=None, weights=None):
    model.eval()
    count = len(features[0]) if indices is None else len(indices)
    prediction = torch.empty((count, len(QUANTILES)), dtype=torch.float32) if labels is None else None
    loss = torch.zeros((), device=device)
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        take = slice(start, stop) if indices is None else indices[start:stop]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            result = model(*(x[take] for x in features))
        if labels is None:
            prediction[start:stop] = result.cpu()
        else:
            loss += model.pinball(result, labels[start:stop], weights) * (stop - start)
    return prediction.numpy() if labels is None else (loss / count).item()


def train_seed(data, labels, signed, sizes, numeric_count, seed, device, args, smoke,
               sample_weights=None):
    torch.manual_seed(seed)
    mask_count = data[0][1].shape[1] - numeric_count
    model = QuantileNetwork(sizes, numeric_count, mask_count, args.dropout, args.emb_dropout).to(device)
    # 时效标签以小时为单位。用训练分位数的一半初始化偏置，缩短从 1 小时起步的冷启动。
    train_levels = np.quantile(labels[0], QUANTILES) * .5
    gaps = np.maximum(np.diff(train_levels, prepend=1.), .05)
    with torch.no_grad():
        bias = torch.as_tensor(gaps, device=device, dtype=torch.float32)
        model.head.bias.copy_(bias + torch.log(-torch.expm1(-bias)))
    ema = deepcopy(model).requires_grad_(False)
    ema_parameters = list(ema.parameters())
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    train_y, calib_y = (torch.from_numpy(y).to(device) for y in labels)
    weights = torch.tensor(args.loss_weights, dtype=torch.float32, device=device)
    signed_ids = torch.from_numpy(np.flatnonzero(signed)).to(device)
    batches = (len(train_y) + args.batch_size - 1) // args.batch_size
    total_steps = args.epochs * batches
    warmup = min(args.warmup_steps, total_steps)
    scheduler = None if warmup else torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    train_losses = []
    best_loss, best_epoch, best_step, best_state = float("inf"), 0, 0, None
    stale = step = 0
    stopped = False
    print(f"Seed {seed}，设备 {device}，参数 {sum(p.numel() for p in parameters):,}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train_y), device=device)
        epoch_loss = torch.zeros((), device=device)
        for batch, index in enumerate(order.split(args.batch_size), 1):
            step += 1
            if warmup:
                if step <= warmup:
                    factor = .1 + .9 * (step - 1) / max(1, warmup - 1)
                else:
                    progress = (step - warmup - 1) / max(1, total_steps - warmup - 1)
                    factor = (1 + cos(pi * progress)) / 2
                optimizer.param_groups[0]["lr"] = args.lr * factor
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred = model(*(x[index] for x in data[0]))
            batch_weights = None if sample_weights is None else sample_weights[index]
            loss = model.pinball(pred, train_y[index], weights, batch_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 2.)
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema_parameters, parameters, 1 - args.ema_decay)
                epoch_loss += loss.detach() * len(index)
            epoch_end = batch == batches
            if not epoch_end and (not args.eval_every_steps or step % args.eval_every_steps):
                continue
            train_loss = (epoch_loss / min(batch * args.batch_size, len(train_y))).item()
            calib_loss = infer(ema, data[1], args.batch_size, device, signed_ids, calib_y, weights)
            if not np.isfinite([train_loss, calib_loss]).all():
                raise ValueError(f"Seed {seed} epoch {epoch} step {step} 发现非有限 loss")
            if epoch_end:
                train_losses.append(train_loss)
            if calib_loss < best_loss:
                best_loss, best_epoch, best_step = calib_loss, epoch, step
                best_state = deepcopy(ema.state_dict())
                stale = 0
            else:
                stale += 1
            lr = optimizer.param_groups[0]["lr"]
            point = "epoch 结束" if epoch_end else "步级"
            print(f"  epoch {epoch:02d} step {step:05d}（{point}）lr={lr:.6g} "
                  f"train={train_loss:.6f} calib EMA={calib_loss:.6f} patience={stale}/{args.patience}")
            if stale >= args.patience:
                print(f"  早停：step {step}，连续 {stale} 次评估未刷新最佳 EMA。")
                stopped = True
                break
        if stopped:
            break
        if scheduler is not None:
            scheduler.step()
    if smoke:
        assert len(train_losses) >= 2 and train_losses[-1] < train_losses[0], train_losses
    ema.load_state_dict(best_state)
    print(f"  最佳 EMA epoch {best_epoch} step {best_step}，calib={best_loss:.6f}")
    return tuple(infer(ema, x, args.batch_size, device) for x in data[1:]), stopped


def cache_path(prefix, part, directory=OOF_DIR):
    return directory / f"{prefix}_{part}.parquet"


def read_cache(prefix, part, fold, columns=None):
    return pq.read_table(cache_path(prefix, part), columns=columns,
                         filters=[("fold", "=", fold.number)], use_threads=False)


def enforce_monotonic(prediction):
    # 按从低到高的顺序最小幅度抬高相等或交叉的档位。
    for i in range(1, prediction.shape[1]):
        previous = prediction[:, i - 1]
        tied = prediction[:, i] <= previous
        prediction[tied, i] = np.nextafter(previous[tied], np.float32(np.inf))
    assert np.isfinite(prediction).all() and np.all(np.diff(prediction, axis=1) > 0)
    return prediction


def cache_table(part, fold, source, metadata, elapsed, prediction, reference, smoke):
    prediction += elapsed[:, None]
    enforce_monotonic(prediction)
    assert np.all(prediction[:, 0] >= elapsed + np.float32(1.))
    ids = {name: source[name] for name in ("pkg_no", CARRIER)}
    values = {"fold": np.full(len(source), fold.number, dtype=np.int8), **ids,
              "pay_to_issue": elapsed, **metadata}
    check_fields = [name for name in values if not (smoke and name == "y_calib_imputed")]
    check = read_cache(reference, part, fold, [*check_fields, "pred_mean"])
    check = check.slice(0, len(source)) if smoke else check
    assert len(check) == len(source)
    for name in check_fields:
        np.testing.assert_array_equal(numpy_column(check, name), np.asarray(values[name]), err_msg=name)
    # CB v0.4 的辅助均值列也原样继承 v0.3.1，校准只消费八档分位数。
    values["pred_mean"] = check["pred_mean"]
    values.update({name: prediction[:, i] for i, name in enumerate(Q_COLUMNS)})
    schema = SCHEMAS[part]
    table = pa.table({name: values[name] for name in schema.names}, schema=schema)
    assert np.isfinite(numpy_column(table, "pred_mean")).all()
    return table


def fit_fold(dataset, fold, device, args, reference, smoke):
    started = perf_counter()
    train, calib, val, val_window, censored, observed = read_fold(dataset, fold, smoke)
    tables = (train, calib, val)
    print(f"\nFold {fold.number} train {len(train):,} / calib {len(calib):,} "
          f"（已签收 {(~censored).sum():,}）/ val {len(val):,}")
    half_life = args.time_decay_half_life
    sample_weights = time_decay_weights(train, half_life)
    stats = [1.0, 1.0, 1.0]
    if sample_weights is not None:
        stats = [float(sample_weights.min()), float(np.median(sample_weights)),
                 float(sample_weights.max())]
        sample_weights = torch.from_numpy(sample_weights).to(device)
    print(f"time_decay_half_life={half_life:g} days, sample_weights [min, median, max]={stats}")
    bases, elapsed = zip(*(base_features(table) for table in tables))
    assert all(np.isfinite(x).all() for x in elapsed)
    train_y = (numpy_column(train, TARGET) - elapsed[0]).astype(np.float32)
    signed_y = (observed[~censored] - elapsed[1][~censored]).astype(np.float32)
    elapsed_at_split = (fold.split_time - numpy_column(calib, "pay_time")) / ONE_HOUR
    imputed = impute_censored(train, calib, censored, observed, elapsed_at_split)
    assert all(np.isfinite(x).all() for x in (train_y, signed_y, elapsed_at_split, imputed))
    blocks = payment_day_blocks(train, smoke)
    routes = build_route_only_features(tables, train_y, blocks)
    cat_features = CAT_FEATURES
    if args.feature_set == "v06":
        pti = build_pti_features(tables, elapsed, blocks)
        routes = tuple(pa.table({**dict(zip(route.column_names, route.columns)), **extra})
                       for route, extra in zip(routes, pti))
        tables = tuple(add_v06_categories(table, base) for table, base in zip(tables, bases))
        cat_features += V06_CAT_FEATURES
        del pti
    features, vocab_sizes, numeric_count = prepare_features(tables, bases, routes, cat_features, device)
    del tables, train, bases, routes, blocks
    calib = calib.select(["pkg_no", CARRIER, "pay_time"])
    val = val.select(["pkg_no", CARRIER])
    # 逐种子加总，避免同时保存全部种子的推理缓存。
    totals = tuple(np.zeros((len(table), len(Q_COLUMNS)), dtype=np.float64) for table in (calib, val))
    for seed in args.seeds:
        labels = (train_y, signed_y)
        predictions, stopped = train_seed(
            features, labels, ~censored, vocab_sizes, numeric_count, seed, device, args, smoke,
            sample_weights=sample_weights)
        if smoke and fold.number == 1 and args.eval_every_steps and not stopped:
            # 冻结 EMA，确保冒烟实际执行一次连续两次持平后的步级早停。
            plateau = argparse.Namespace(**vars(args))
            plateau.ema_decay, plateau.eval_every_steps = 1., 1
            print("  步级早停自检（冻结 EMA，检查持平时是否触发）")
            _, stopped = train_seed(
                features, labels, ~censored, vocab_sizes, numeric_count, seed, device, plateau, False,
                sample_weights=sample_weights)
            assert stopped, "步级早停自检未触发"
        for total, prediction in zip(totals, predictions):
            total += prediction
    del features
    cq, vq = ((x / len(args.seeds)).astype(np.float32) for x in totals)
    # 验证标签最后读取，仅用于输出兼容缓存。
    truth_query = dataset.scanner(columns=["pkg_no", TARGET], filter=val_window, use_threads=False)
    truth = truth_query.head(len(val)) if smoke else truth_query.to_table()
    assert truth["pkg_no"].equals(val["pkg_no"]) and np.isfinite(numpy_column(truth, TARGET)).all()
    calib_cache = cache_table("calib", fold, calib, {
        "pay_time": calib["pay_time"], "is_censored": censored, "y_obs": observed,
        "elapsed_at_split": elapsed_at_split, "y_calib_imputed": imputed,
    }, elapsed[1], cq, reference, smoke)
    val_cache = cache_table("val", fold, val, {TARGET: truth[TARGET]}, elapsed[2], vq, reference, smoke)
    print(f"Fold {fold.number} 有限性、严格单调、缓存行序与元数据核验通过，耗时 {perf_counter()-started:.1f} 秒。")
    return calib_cache, val_cache


def train_and_cache(args, scratch, destination, smoke=False):
    started = perf_counter()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dataset = ds.dataset(TRAIN_PARQUET, format="parquet")
    candidates = TREE_PREFIXES[::-1]
    reference = next((name for name in candidates if all(cache_path(name, part).is_file() for part in SCHEMAS)), None)
    if reference is None:
        raise FileNotFoundError(f"对齐行序和继承 pred_mean 需要 {OOF_DIR} 下的 "
                                f"{' 或 '.join(candidates)} calib / val 缓存")
    for part, schema in SCHEMAS.items():
        assert pq.read_schema(cache_path(reference, part)).equals(schema, check_metadata=True), part
    print(f"{args.output_prefix} {args.stage}，设备 {device}，种子 {args.seeds}，epoch {args.epochs}，"
          f"batch-size {args.batch_size}，lr {args.lr:g}，weight-decay {args.weight_decay:g}，"
          f"dropout {args.dropout:g}，emb-dropout {args.emb_dropout:g}，ema-decay {args.ema_decay:g}，"
          f"warmup-steps {args.warmup_steps}，eval-every-steps {args.eval_every_steps}，patience {args.patience}")
    print(f"pred_mean 来源：{reference}")
    print(f"loss_weights（均值归一化）={args.loss_weights}")
    c_tmp, v_tmp = (cache_path(args.output_prefix, part, scratch) for part in SCHEMAS)
    rows = dict.fromkeys(SCHEMAS, 0)
    with pq.ParquetWriter(c_tmp, SCHEMAS["calib"], compression="zstd") as cw, \
         pq.ParquetWriter(v_tmp, SCHEMAS["val"], compression="zstd") as vw:
        for fold in get_rolling_folds():
            calib, val = fit_fold(dataset, fold, device, args, reference, smoke)
            cw.write_table(calib)
            vw.write_table(val)
            rows["calib"] += len(calib)
            rows["val"] += len(val)
            del calib, val
            gc.collect()
    for part, path in zip(SCHEMAS, (c_tmp, v_tmp)):
        assert pq.read_schema(path).equals(SCHEMAS[part], check_metadata=True)
        assert pq.read_metadata(path).num_rows == rows[part]
        if smoke:
            disk = pq.read_table(path, columns=list(Q_COLUMNS))
            prediction = np.column_stack([numpy_column(disk, q) for q in Q_COLUMNS])
            assert np.isfinite(prediction).all() and np.all(np.diff(prediction, axis=1) > 0)
        else:
            assert rows[part] == pq.read_metadata(cache_path(reference, part)).num_rows
    if destination is not None:
        published = []
        try:
            for part, path in zip(SCHEMAS, (c_tmp, v_tmp)):
                target = cache_path(args.output_prefix, part, destination)
                target.hardlink_to(path)
                published.append(target)
        except OSError:
            for target in published:
                target.unlink()
            raise
    for part, path in zip(SCHEMAS, (c_tmp, v_tmp)):
        print(f"{path.name}，{rows[part]:,} 行，Parquet schema 核验通过。")
    print(f"{args.stage} 总耗时 {perf_counter()-started:.1f} 秒。")


def blend_prediction(matrices, weights):
    prediction = np.zeros_like(matrices[0])
    for matrix, weight in zip(matrices, weights):
        if np.any(weight):
            prediction += np.float32(weight) * matrix
    return prediction


def load_predictions(part, fold, metadata, nn_prefix):
    nn_table = read_cache(nn_prefix, part, fold, [*metadata, *Q_COLUMNS])
    matrices = []
    for name in (*TREE_PREFIXES, nn_prefix):
        table = nn_table if name == nn_prefix else read_cache(name, part, fold, [*metadata, *Q_COLUMNS])
        for field in metadata:
            if not table[field].equals(nn_table[field]):
                np.testing.assert_array_equal(numpy_column(table, field), numpy_column(nn_table, field),
                                              err_msg=f"{name} {part} {field}")
        prediction = np.column_stack([numpy_column(table, name) for name in Q_COLUMNS])
        assert np.isfinite(prediction).all() and np.all(np.diff(prediction, axis=1) >= 0)
        matrices.append(prediction)
    return nn_table.select(metadata), matrices


def pinball_by_quantile(prediction, truth):
    levels = np.array(QUANTILES)
    error = truth[:, None] - prediction
    return np.maximum(levels * error, (levels - 1) * error).mean(axis=0, dtype=np.float64)


def select_weights(matrices, observed, signed, print_table):
    # 全部 231 组权重只使用切分时已签收的校准标签。
    truth = observed[signed]
    predictions = [x[signed] for x in matrices]

    def losses(weights):
        return pinball_by_quantile(blend_prediction(predictions, weights), truth)

    grid = {(i, j, 20-i-j): losses((i/20, j/20, (20-i-j)/20))
            for i in range(21) for j in range(21-i)}
    point = min(grid, key=lambda w: grid[w].mean())
    best = tuple(x / 20 for x in point)
    comparisons = {
        "LGB": (1, 0, 0), "CB": (0, 1, 0), "NN": (0, 0, 1),
        "LGB+CB": (.5, .5, 0), "LGB+NN": (.5, 0, .5), "CB+NN": (0, .5, .5),
        "三模型等权": (1/3, 1/3, 1/3), "网格最优": best,
    }
    print(f"已签收 calib Pinball Loss（{signed.sum():,} 行，小时）")
    rows = []
    for label, weights in comparisons.items():
        values = losses(weights)
        rows.append((label, "/".join(f"{x:.4f}" for x in weights),
                     *(f"{x:.6f}" for x in values), f"{values.mean():.6f}"))
    print_table(("方案", "LGB/CB/NN", *Q_COLUMNS, "8 档均值"), rows)
    points = np.array(list(grid))
    grid_losses = np.stack(list(grid.values()))
    best_indices = grid_losses.argmin(axis=0)
    per_quantile = points[best_indices] / 20
    raw = grid_losses[best_indices, np.arange(len(Q_COLUMNS))]
    fixed = pinball_by_quantile(enforce_monotonic(blend_prediction(predictions, per_quantile.T)), truth)
    print("Per-Quantile Blend 已签收 calib 逐档权重与单调修正前后 Pinball Loss（小时）")
    print_table(("分位数", "w_lgb", "w_cb", "w_nn", "Global Loss", "修正前", "修正后", "修正增量"), (
        (q, *(f"{w:.2f}" for w in weights), f"{baseline:.6f}", f"{before:.6f}", f"{after:.6f}",
         f"{after-before:+.6f}")
        for q, weights, baseline, before, after in zip(Q_COLUMNS, per_quantile, grid[point], raw, fixed)
    ))
    print(f"  8 档均值 Global={grid[point].mean():.6f}，"
          f"Per-Quantile 修正前={raw.mean():.6f}，修正后={fixed.mean():.6f}")
    return dict(zip(BLENDS, (best, per_quantile.T)))


def calibrate_fold(fold, optics, km, nn_prefix):
    ids = ["pkg_no", CARRIER, "pay_to_issue"]
    cal_fields = [*ids, "pay_time", "y_obs", "is_censored", "elapsed_at_split", "y_calib_imputed"]
    calib, matrices = load_predictions("calib", fold, cal_fields, nn_prefix)
    y = numpy_column(calib, "y_obs")
    signed = ~numpy_column(calib, "is_censored")
    assert np.isfinite(y[signed]).all() and np.isnan(y[~signed]).all()
    weights = select_weights(matrices, y, signed, km.print_table)
    cq = {name: blend_prediction(matrices, weight) for name, weight in weights.items()}
    enforce_monotonic(cq["per_quantile"])
    del matrices
    val, matrices = load_predictions("val", fold, ids, nn_prefix)
    vq = {name: blend_prediction(matrices, weight) for name, weight in weights.items()}
    enforce_monotonic(vq["per_quantile"])
    del matrices
    curves, censored, elapsed = km.read_survival(fold, calib)
    cg, vg = (numpy_column(table, CARRIER) for table in (calib, val))
    cf, vf = (numpy_column(table, "pay_to_issue") + np.float32(1) for table in (calib, val))
    groups, excess = np.unique(cg), optics[1]
    np.testing.assert_array_equal(groups, np.unique(vg))
    assert set(groups) == set(excess)
    variants = {gamma: km.scenario_name(True, gamma) for gamma in (0., .30)}
    offers = {}
    for name in BLENDS:
        print(f"\n### Fold {fold.number} {name}")
        offers[name] = calibrate_blend(cq.pop(name), vq.pop(name), y, censored, elapsed, curves,
                                       cg, vg, cf, vf, groups, excess, variants, fold, km)
    # 所有权重和报价确定后再读外层真值。
    truth = read_cache(nn_prefix, "val", fold, ["pkg_no", TARGET])
    assert truth["pkg_no"].equals(val["pkg_no"])
    target = numpy_column(truth, TARGET)
    scores = {}
    for blend, quotes in offers.items():
        print(f"\n### Fold {fold.number} {blend} 验证集得分")
        scores[blend] = {name: km.compute_f4_score(vg, target, quote) for name, quote in quotes.items()}
        km.print_table(("方案", *km.SCORE_COLUMNS), (
            (name, *(f"{score[key]:.6f}" for key in km.SCORE_COLUMNS))
            for name, score in scores[blend].items()
        ))
        for name, quote in quotes.items():
            print(f"\n{blend} / {name} 验证集逐服务商结果")
            print(km.per_lsp_diagnostics(vg, target, quote).to_string(index=False))
    return scores


def calibrate_blend(cq, vq, y, censored, elapsed, curves, cg, vg, cf, vf,
                    groups, excess, variants, fold, km):
    offers = {name: np.empty(len(vg), dtype=np.float32) for name in variants.values()}
    rows = []
    for carrier in groups:
        ci, vi = cg == carrier, vg == carrier
        drifts = {gamma: min(.080, km.SIGMA0 + gamma * max(excess[carrier])) for gamma in variants}
        grid = km.OfferGrid(cq[ci], cf[ci], .25, grid_size=km.fine.GRID_SIZE)
        print(f"Fold {fold.number} {carrier} KM 搜索，calib {ci.sum():,} 件", flush=True)
        trials, count, error = km.search_km(grid, y[ci], censored[ci], elapsed[ci], curves[carrier],
                                            ci.sum() / len(cg), drifts.values())
        boundaries = {d: km.price_edges(grid, grid.select(t.lam, t.mu)) for d, t in trials.items()}
        del grid
        grid = km.OfferGrid(vq[vi], vf[vi], .25, grid_size=km.fine.GRID_SIZE)
        for gamma, name in variants.items():
            drift = drifts[gamma]
            t = trials[drift]
            quote = grid.select(t.lam, t.mu)
            offers[name][vi] = quote
            rows.append((name, carrier, f"{drift:.6f}", f"{t.lam:.6f}", f"{t.mu:.6f}",
                         f"{t.ontime:.6%}", f"{t.severe:.6%}", f"{t.mean:.6f}",
                         km.search_boundary(t), *boundaries[drift], *km.price_edges(grid, quote),
                         count, f"{error:.3e}"))
        del grid
    km.print_table(("方案", CARRIER, "σ", "λ", "μ", "calib 准时", "calib 严重", "calib mean_T",
                    "乘子边界", "calib 下界", "calib 上界", "val 下界", "val 上界", "候选数", "重算误差"), rows)
    return offers


def evaluate(nn_prefix):
    # 仅本地验收加载校准器，训练入口不会走到 v0.4.1 的树模型导入链。
    from src.calibration import survival_congestion_opt as km

    for prefix in (*TREE_PREFIXES, nn_prefix):
        for part in SCHEMAS:
            path = cache_path(prefix, part)
            if not path.is_file():
                raise FileNotFoundError(f"验收需要完整 OOF 缓存：{path}")
            assert pq.read_schema(path).equals(SCHEMAS[part], check_metadata=True), path
    if km.fine.FAST_STATS is not None:
        km.fine.set_num_threads(min(km.fine.config.NUMBA_NUM_THREADS, 8))
    cols = ["pay_time", "accept_time", "outsend_time", CARRIER]
    data = pq.read_table(TRAIN_PARQUET, columns=cols, use_threads=False)
    arrays = tuple(numpy_column(data, name) for name in cols)
    del data
    folds = get_rolling_folds()
    snapshots = [km.congestion_snapshot(arrays, f.train_start, f.calib_start, f.split_time) for f in folds]
    del arrays
    print(f"# F4 {nn_prefix} 三模型融合与 KM 校准验收")
    results = []
    for fold, snapshot in zip(folds, snapshots):
        print(f"\n## Fold {fold.number}")
        km.print_snapshot(f"Fold {fold.number}", fold.train_start, fold.calib_start, fold.split_time, snapshot)
        results.append(calibrate_fold(fold, snapshot, km, nn_prefix))
    rows = []
    keys = ("A", "ME", "pen_ontime", "pen_severe", "B")
    records = {"v0.4.1-km": 82.775523, "v0.4.1-km-cong-g30": 81.448597}
    for blend in BLENDS:
        for name, record in records.items():
            scores = [fold[blend][name] for fold in results]
            averages = {key: np.mean([score[key] for score in scores]) for key in keys}
            rows.append((blend, name, *(f"{score['A']:.6f}" for score in scores),
                         *(f"{averages[key]:.6f}" for key in keys), f"{record:.2f}",
                         f"{averages['A']-record:+.6f}"))
    print("\n## 两折等权比较，A 越低越好")
    km.print_table(("融合", "口径", "Fold 1 A", "Fold 2 A", *(f"平均 {key}" for key in keys),
                    "历史纪录 A", "平均 A − 历史"), rows)


class Tee:
    def __init__(self, console, report):
        self.console = console
        self.report = report

    def write(self, text):
        self.console.write(text)
        return self.report.write(text)

    def flush(self):
        self.console.flush()
        self.report.flush()


def parse_loss_weights(value):
    message = "--loss-weights 须为 8 个逗号分隔的有限正数"
    try:
        weights = tuple(float(item) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(message) from exc
    if len(weights) != len(QUANTILES) or not all(np.isfinite(w) and w > 0 for w in weights):
        raise argparse.ArgumentTypeError(message)
    # 先按最大值缩放，避免计算均值时溢出。
    maximum = max(weights)
    scaled = tuple(w / maximum for w in weights)
    mean = sum(scaled) / len(scaled)
    return tuple(w / mean for w in scaled)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("train", "eval", "smoke"), required=True)
    parser.add_argument("--feature-set", choices=("v04", "v06"), default="v04")
    parser.add_argument("--device", help="例如 cpu、cuda 或 cuda:0，默认自动选择")
    parser.add_argument("--seeds", default="42,2026")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--loss-weights", type=parse_loss_weights, default="1,1,1,1,1,1,1,1",
                        help="按 q15 到 q99 顺序提供 8 个逗号分隔的有限正数")
    parser.add_argument("--time-decay-half-life", type=float, default=0.0,
                        help="Training sample weight half-life in days (0 disables decay)")
    parser.add_argument("--output-prefix", default=DEFAULT_NN_PREFIX, help="训练缓存前缀")
    parser.add_argument("--eval-prefix", default=DEFAULT_NN_PREFIX, help="验收读取的 NN 缓存前缀")
    parser.add_argument("--summary-name", help="outputs 下的 .txt 报告文件名")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=.15)
    parser.add_argument("--emb-dropout", type=float, default=.10)
    parser.add_argument("--ema-decay", type=float, default=.995)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--eval-every-steps", type=int, default=0)
    args = parser.parse_args()
    if not np.isfinite(args.time_decay_half_life) or args.time_decay_half_life < 0:
        parser.error("--time-decay-half-life must be finite and nonnegative")
    try:
        args.seeds = tuple(int(seed) for seed in args.seeds.split(","))
    except ValueError:
        parser.error("--seeds 须为逗号分隔的整数")
    if min(args.epochs, args.patience, args.batch_size) < 1 or not (np.isfinite(args.lr) and args.lr > 0):
        parser.error("epochs、patience、batch-size 和 lr 必须是有限正数")
    if not np.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay 必须是有限非负数")
    if not all(0 <= x < 1 for x in (args.dropout, args.emb_dropout, args.ema_decay)):
        parser.error("dropout、emb-dropout 和 ema-decay 必须在 [0, 1) 内")
    if min(args.warmup_steps, args.eval_every_steps) < 0:
        parser.error("warmup-steps 和 eval-every-steps 必须是非负整数")
    for prefix in (args.output_prefix, args.eval_prefix):
        if not fullmatch(r"[\w-]+", prefix) or prefix.casefold() in TREE_PREFIXES:
            parser.error("NN 缓存前缀仅支持字母、数字、下划线或连字符，且须与树模型前缀不同")
    if args.summary_name is not None:
        if not fullmatch(r"[\w.-]+\.txt", args.summary_name, flags=0):
            parser.error("--summary-name 须为 .txt 文件名")
        if args.summary_name.casefold() == "v05_summary.txt":
            parser.error("v05_summary.txt 是历史报告，请指定新的 --summary-name")
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", line_buffering=True)
    if args.stage == "train":
        existing = [cache_path(args.output_prefix, part) for part in SCHEMAS
                    if cache_path(args.output_prefix, part).exists()]
        if existing:
            parser.error(f"训练缓存已存在：{', '.join(map(str, existing))}。请指定新的 --output-prefix")
    name = args.summary_name
    if name is None and args.stage == "eval":
        name = f"{args.eval_prefix}_eval_summary.txt"
    if name is None and args.stage == "train":
        name = f"{args.output_prefix}_train_summary.txt"
    if name is None:
        run_stage(args)
    else:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        with (OUTPUT_DIR / name).open("w", encoding="utf-8", buffering=1) as report, \
             redirect_stdout(Tee(sys.stdout, report)):
            run_stage(args)


def run_stage(args):
    if args.stage == "eval":
        evaluate(args.eval_prefix)
        return
    smoke = args.stage == "smoke"
    if smoke:
        args.device, args.seeds, args.epochs, args.patience = "cpu", (42,), 2, 2
        args.batch_size = min(args.batch_size, 512)
        torch.set_num_threads(min(4, torch.get_num_threads()))
    guard = BlockTreeImports()
    assert not BLOCKED.intersection(sys.modules)
    sys.meta_path.insert(0, guard)
    try:
        if smoke:
            with TemporaryDirectory(prefix="f4-v05-smoke-") as tmp:
                train_and_cache(args, Path(tmp), None, smoke=True)
        else:
            OOF_DIR.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=OOF_DIR, prefix=".nn-v05-") as tmp:
                train_and_cache(args, Path(tmp), OOF_DIR)
        assert not guard.attempted and not BLOCKED.intersection(sys.modules), guard.attempted
        print("已阻断 lightgbm、catboost、numba，三者均无导入请求且未加载。")
    finally:
        sys.meta_path.remove(guard)


if __name__ == "__main__":
    main()

"""按折训练剩余时效分位数模型，并缓存总时效预测供校准使用。"""

from __future__ import annotations

import gc
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from configs.paths import OOF_DIR, TRAIN_PARQUET
from src.cv import RollingFold, get_rolling_folds
from src.models.lgb_baseline import (
    CARRIER, CAT_FEATURES, NUM_ROUNDS, ONE_HOUR, SOURCE_FEATURES, STOPPING_ROUNDS, TARGET,
    baseline_params, build_features, fit_categories, numpy_column, predict_raw,
    print_peak_memory, print_table, remaining_target,
)

QUANTILES = (0.15, 0.35, 0.50, 0.75, 0.88, 0.93, 0.97, 0.99)
Q_COLUMNS = tuple(f"q{round(q * 100):02d}" for q in QUANTILES)
CALIB_CACHE = OOF_DIR / "lgb_q_v02_calib.parquet"
VAL_CACHE = OOF_DIR / "lgb_q_v02_val.parquet"
Q_ROUNDS = 1000
Q_PATIENCE = 60


def pay_window(start: np.datetime64, end: np.datetime64) -> ds.Expression:
    pay = ds.field("pay_time")
    return (pay >= start.astype("datetime64[ms]").item()) & (pay < end.astype("datetime64[ms]").item())


def read_fold(dataset: ds.Dataset, fold: RollingFold):
    """在 Arrow 扫描器内限制标签可见性，调用侧只收到已签收行的真值。"""
    cutoff = fold.split_time.astype("datetime64[ms]").item()
    known = ds.field("sign_time") < cutoff
    train_window = pay_window(fold.train_start, fold.calib_start)
    calib_window = pay_window(fold.calib_start, fold.calib_end)
    val_window = pay_window(fold.split_time, fold.val_end)
    # 确认支付窗口互不重叠。sign_time 只作为过滤谓词，不投影到任何表。
    assert fold.train_start < fold.calib_start < fold.calib_end <= fold.split_time < fold.val_end
    issue = ds.field("issue_time")
    if dataset.count_rows(filter=calib_window & (issue.is_null() | (issue >= cutoff))):
        raise ValueError(f"Fold {fold.number} 校准窗有切分时尚未流入仓库的包裹，无法使用其流入时特征")
    train = dataset.to_table(columns=[*SOURCE_FEATURES, TARGET], filter=train_window & known,
                             use_threads=False)
    calib = dataset.to_table(columns=["pkg_no", *SOURCE_FEATURES], filter=calib_window,
                             use_threads=False)
    signed = dataset.to_table(columns=["pkg_no", TARGET], filter=calib_window & known,
                              use_threads=False)
    assert signed[TARGET].null_count == 0 and train[TARGET].null_count == 0
    known_rows = pc.index_in(calib["pkg_no"], value_set=signed["pkg_no"].combine_chunks())
    assert len(signed) == len(calib) - known_rows.null_count
    censored = pc.is_null(known_rows).to_numpy(zero_copy_only=False)
    # index_in 的空索引在 take 后仍为空，未签收标签从未进入这个计算。
    observed = pc.take(signed[TARGET], known_rows).to_numpy(zero_copy_only=False)
    val = dataset.to_table(columns=["pkg_no", *SOURCE_FEATURES], filter=val_window,
                           use_threads=False)
    return train, calib, val, val_window, censored, observed


def tail_median(history: np.ndarray, elapsed: np.ndarray):
    """查找严格大于已历时的历史子集，并用有序数组直接取中位数。"""
    start = np.searchsorted(history, elapsed, side="right")
    counts = len(history) - start
    medians = np.full(elapsed.shape, np.nan)
    valid = counts > 0
    first = start[valid]
    n = counts[valid]
    medians[valid] = (history[first + (n - 1) // 2] + history[first + n // 2]) / 2
    return medians, counts


def impute_censored(train_carriers, train_y, carriers, censored, observed, elapsed):
    imputed = observed.copy()
    overall = np.sort(train_y)
    for carrier in np.unique(carriers[censored]):
        mask = censored & (carriers == carrier)
        history = np.sort(train_y[train_carriers == carrier])
        medians, counts = tail_median(history, elapsed[mask])
        backup = counts < 20
        medians[backup], _ = tail_median(overall, elapsed[mask][backup])
        # 当全部历史都没有超过下界的包裹时，直接用业务保底。
        imputed[mask] = np.fmax(medians, elapsed[mask] + 24.0)
    return imputed


def censor_rows(carriers, censored, observed, imputed):
    rows = []
    for carrier in np.unique(carriers):
        group = carriers == carrier
        missed = np.count_nonzero(group & censored)
        n = np.count_nonzero(group)
        before = np.quantile(observed[group & ~censored], [0.90, 0.97])
        after = np.quantile(imputed[group], [0.90, 0.97])
        changes = (before[0], after[0], after[0] - before[0],
                   before[1], after[1], after[1] - before[1])
        rows.append((carrier, f"{n:,}", f"{missed:,}", f"{missed / n:.4%}",
                     *(f"{x:.4f}" for x in changes)))
    return rows


CENSOR_HEADERS = (CARRIER, "calib 数", "未签收数", "未签收率",
                  "已签收 P90", "补全 P90", "P90 变化",
                  "已签收 P97", "补全 P97", "P97 变化")


def early_stopping(patience: int, first_round: int):
    callback = lgb.early_stopping(patience, first_metric_only=True)

    def after_minimum(env):
        first = min(env.begin_iteration + first_round - 1, env.end_iteration - 1)
        if env.iteration >= first:
            callback(replace(env, begin_iteration=first))

    after_minimum.order = callback.order
    after_minimum.before_iteration = callback.before_iteration
    return after_minimum


def fit_predictions(train_x, train_y, calib_x, calib_y, signed, val_x,
                    calib_elapsed, val_elapsed, fold, importance=None):
    def predict_val(model):
        if not isinstance(val_x, Path):
            return predict_raw(model, val_x, val_elapsed)
        # 验证矩阵不参与训练，按批加载可降低训练时的常驻内存。
        result = np.empty(len(val_elapsed), dtype=np.float32)
        offset = 0
        with pq.ParquetFile(val_x) as disk:
            for batch in disk.iter_batches(batch_size=131072, use_threads=False):
                end = offset + batch.num_rows
                result[offset:end] = predict_raw(
                    model, pa.Table.from_batches([batch]), val_elapsed[offset:end],
                )
                offset = end
        assert offset == len(result)
        return result

    signed_x = calib_x.filter(pa.array(signed))
    common = baseline_params()
    train_data = lgb.Dataset(train_x, label=train_y, categorical_feature=list(CAT_FEATURES),
                             feature_name=train_x.column_names)
    validation = train_data.create_valid(signed_x, label=calib_y)
    start = perf_counter()
    print(f"Fold {fold.number} 训练 v0.1 同参数均值模型", flush=True)
    model = lgb.train(common, train_data, num_boost_round=NUM_ROUNDS,
                      valid_sets=[validation], valid_names=["calib_signed"],
                      callbacks=[lgb.early_stopping(STOPPING_ROUNDS, first_metric_only=True),
                                 lgb.log_evaluation(100)])
    mean_calib = predict_raw(model, calib_x, calib_elapsed).astype(np.float32)
    mean_val = predict_val(model).astype(np.float32, copy=False)
    print(f"均值模型最佳轮数 {model.best_iteration}，耗时 {perf_counter() - start:.1f} 秒。", flush=True)
    del model, train_data, validation
    gc.collect()

    params = {**common, "objective": "quantile", "metric": "quantile",
              "min_child_samples": 300, "cat_smooth": 20.0}
    # 8 个目标共用同一份训练桶与早停集，原始数值表不复制给每个模型。
    train_data = lgb.Dataset(train_x, label=train_y, categorical_feature=list(CAT_FEATURES),
                             feature_name=train_x.column_names, params=params)
    validation = train_data.create_valid(signed_x, label=calib_y)
    calib_matrix = np.empty((len(calib_x), len(QUANTILES)), dtype=np.float32)
    val_matrix = np.empty((len(val_elapsed), len(QUANTILES)), dtype=np.float32)
    for index, q in enumerate(QUANTILES):
        start = perf_counter()
        print(f"Fold {fold.number} 训练 {Q_COLUMNS[index]}（alpha={q:.2f}）", flush=True)
        model = lgb.train(
            {**params, "alpha": q}, train_data, num_boost_round=Q_ROUNDS,
            valid_sets=[validation], valid_names=["calib_signed"],
            callbacks=[early_stopping(Q_PATIENCE, 100 if fold.number == 1 else 1),
                       lgb.log_evaluation(100)],
        )
        calib_matrix[:, index] = predict_raw(model, calib_x, calib_elapsed)
        val_matrix[:, index] = predict_val(model)
        print(f"{Q_COLUMNS[index]} 最佳轮数 {model.best_iteration}，"
              f"耗时 {perf_counter() - start:.1f} 秒。", flush=True)
        if importance is not None and q in (.50, .97):
            importance(model, fold, Q_COLUMNS[index])
        del model
        gc.collect()

    # 每列已经加回支付到流入时间，并截断到业务下限。
    np.maximum.accumulate(calib_matrix, axis=1, out=calib_matrix)
    np.maximum.accumulate(val_matrix, axis=1, out=val_matrix)
    return mean_calib, mean_val, calib_matrix, val_matrix


def make_caches(dataset: ds.Dataset, fold: RollingFold, feature_builder=None, importance=None,
                val_scratch: Path | None = None):
    train, calib, val, val_window, censored, observed = read_fold(dataset, fold)
    dictionaries = fit_categories(train)
    train_x, train_elapsed = build_features(train, dictionaries)
    train_y = remaining_target(train, train_elapsed)
    calib_x, calib_elapsed = build_features(calib, dictionaries)
    val_x, val_elapsed = build_features(val, dictionaries)
    assert train_x.num_columns == calib_x.num_columns == val_x.num_columns == 25
    elapsed_at_split = (fold.split_time - numpy_column(calib, "pay_time")) / ONE_HOUR
    carriers = numpy_column(calib, CARRIER)
    imputed = impute_censored(
        numpy_column(train, CARRIER), numpy_column(train, TARGET), carriers,
        censored, observed, elapsed_at_split,
    )
    print(f"\nFold {fold.number} train {len(train):,}，已签收 calib {len(calib) - censored.sum():,}，"
          f"完整 calib {len(calib):,}，val {len(val):,}。", flush=True)
    print_table(CENSOR_HEADERS, censor_rows(carriers, censored, observed, imputed))
    if feature_builder is not None:
        dynamic = feature_builder(dataset, fold, train, calib, val, train_y)
        train_x, calib_x, val_x = (
            pa.Table.from_arrays([*base.columns, *extra.columns],
                                 names=[*base.column_names, *extra.column_names])
            for base, extra in zip((train_x, calib_x, val_x), dynamic)
        )
        del dynamic
        assert train_x.column_names == calib_x.column_names == val_x.column_names
        print(f"Fold {fold.number} 模型输入共 {train_x.num_columns} 列。", flush=True)
    del train, train_elapsed, carriers, dictionaries
    # 留下缓存所需标识，避免在训练期间保留原始字符串特征。
    calib_ids = calib.select(["pkg_no", CARRIER, "pay_time"])
    val_ids = val.select(["pkg_no", CARRIER])
    del calib, val
    if val_scratch is not None:
        pq.write_table(val_x, val_scratch, compression="zstd", row_group_size=131072)
        val_x = val_scratch
    signed = ~censored
    calib_y = (observed[signed] - calib_elapsed[signed]).astype(np.float32)
    gc.collect()
    mean_calib, mean_val, qs_calib, qs_val = fit_predictions(
        train_x, train_y, calib_x, calib_y, signed, val_x, calib_elapsed, val_elapsed, fold, importance,
    )
    del train_x, train_y, calib_x, calib_y, val_x
    # 外层验证真值只在模型训练和所有预测生成后读取，用于最终评分。
    truth = dataset.to_table(columns=["pkg_no", TARGET], filter=val_window, use_threads=False)
    assert truth["pkg_no"].equals(val_ids["pkg_no"])
    calib_cache = pa.table({
        "fold": np.full(len(calib_ids), fold.number, dtype=np.int8),
        **{name: calib_ids[name] for name in calib_ids.column_names},
        "pay_to_issue": calib_elapsed, "is_censored": censored, "y_obs": observed,
        "elapsed_at_split": elapsed_at_split, "y_calib_imputed": imputed, "pred_mean": mean_calib,
        **{name: qs_calib[:, i] for i, name in enumerate(Q_COLUMNS)},
    })
    val_cache = pa.table({
        "fold": np.full(len(val_ids), fold.number, dtype=np.int8),
        **{name: val_ids[name] for name in val_ids.column_names},
        TARGET: truth[TARGET], "pay_to_issue": val_elapsed, "pred_mean": mean_val,
        **{name: qs_val[:, i] for i, name in enumerate(Q_COLUMNS)},
    })
    return calib_cache, val_cache


def run(calib_path: Path, val_path: Path, feature_builder=None, importance=None,
        val_scratch: Path | None = None):
    started = perf_counter()
    dataset = ds.dataset(TRAIN_PARQUET, format="parquet")
    folds = get_rolling_folds()
    calib, val = make_caches(dataset, folds[0], feature_builder, importance, val_scratch)
    with pq.ParquetWriter(calib_path, calib.schema, compression="zstd") as cw, \
         pq.ParquetWriter(val_path, val.schema, compression="zstd") as vw:
        cw.write_table(calib)
        vw.write_table(val)
        del calib, val
        gc.collect()
        for fold in folds[1:]:
            calib, val = make_caches(dataset, fold, feature_builder, importance, val_scratch)
            cw.write_table(calib)
            vw.write_table(val)
            del calib, val
            gc.collect()
    print_peak_memory()
    print(f"多分位数缓存完成，用时 {perf_counter() - started:.1f} 秒。", flush=True)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OOF_DIR, prefix=".lgb_q_v02-") as tmp:
        calib_path, val_path = (Path(tmp) / path.name for path in (CALIB_CACHE, VAL_CACHE))
        run(calib_path, val_path)
        calib_path.replace(CALIB_CACHE)
        val_path.replace(VAL_CACHE)


if __name__ == "__main__":
    main()

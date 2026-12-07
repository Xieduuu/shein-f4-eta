"""F4 v0.4：训练 CatBoost 多分位数模型，融合 v0.3.1 后沿用加权校准。"""

from __future__ import annotations

import gc
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from catboost import CatBoostRegressor, Pool

from configs.paths import OOF_DIR, OUTPUT_DIR, PROJECT_ROOT, TRAIN_PARQUET
from src.calibration.quantile_opt import q_matrix
from src.calibration.weight_aware_opt import calibrate_cache, fine
from src.cv import get_rolling_folds
from src.features.dynamic_features import build_route_only_features
from src.metrics import compute_f4_score, per_lsp_diagnostics
from src.models.lgb_baseline import (
    CARRIER, CAT_FEATURES, ONE_HOUR, SCORE_COLUMNS, TARGET, build_features,
    fit_categories, numpy_column, print_peak_memory, print_table, remaining_target,
)
from src.models.lgb_quantile import QUANTILES, Q_COLUMNS, impute_censored, read_fold
from src.models.lgb_quantile_v031 import (
    CALIB_CACHE as LGB_CALIB, SUMMARY as LGB_REPORT, VAL_CACHE as LGB_VAL,
    WEIGHTED, Tee, print_diagnostics,
)

CB_CALIB = OOF_DIR / "cb_q_v04_calib.parquet"
CB_VAL = OOF_DIR / "cb_q_v04_val.parquet"
SUMMARY = OUTPUT_DIR / "v04_summary.txt"
BATCH_SIZE = 131072
THREADS = int(os.environ.get("F4_CB_THREADS", "12"))
BASELINES = ("v0.2e-safe", "v0.3.1e-s020", "v0.3.1e-safe")
MODELS = ("v0.4-cb", "v0.4-blend50", "v0.4-blend-auto")


def show_memory(stage):
    memory = psutil.Process().memory_info()
    gib = 1024**3
    peak = getattr(memory, "peak_wset", memory.rss)
    print(f"{stage}：驻留 {memory.rss/gib:.3f} GiB，峰值 {peak/gib:.3f} GiB，"
          f"系统可用 {psutil.virtual_memory().available/gib:.3f} GiB。", flush=True)


def make_pool(features, labels=None):
    # 按列构造混合类型表，避免将整数类别转成浮点数或复制整张矩阵。
    columns = {
        name: numpy_column(features, name).astype(
            np.int32 if name in CAT_FEATURES else np.float32, copy=False,
        )
        for name in features.column_names
    }
    frame = pd.DataFrame(columns, copy=False)
    return Pool(frame, label=labels, cat_features=list(CAT_FEATURES), thread_count=THREADS)


def write_features(base, route, path):
    features = pa.Table.from_arrays([*base.columns, *route.columns],
                                   names=[*base.column_names, *route.column_names])
    assert base.num_columns == 25 and route.num_columns == 16
    pq.write_table(features, path, compression="zstd", row_group_size=BATCH_SIZE)


def predict_batches(model, path, elapsed):
    prediction = np.empty((len(elapsed), len(QUANTILES)), dtype=np.float32)
    start = 0
    with pq.ParquetFile(path) as disk:
        for batch in disk.iter_batches(batch_size=BATCH_SIZE, use_threads=False):
            stop = start + batch.num_rows
            pool = make_pool(pa.Table.from_batches([batch]))
            remaining = model.predict(pool, thread_count=THREADS)
            del pool
            # v0.3.1 的业务下限是流入后至少留一小时。
            prediction[start:stop] = np.maximum(remaining, 1.0) + elapsed[start:stop, None]
            start = stop
    assert start == len(elapsed)
    return enforce_monotonic(prediction)


def enforce_monotonic(prediction):
    if not np.isfinite(prediction).all():
        raise ValueError("分位数预测含 NaN 或 Inf")
    np.maximum.accumulate(prediction, axis=1, out=prediction)
    return prediction


def read_cache(path, fold, columns=None):
    return pq.read_table(path, columns=columns, filters=[("fold", "=", fold.number)],
                         use_threads=False)


def with_predictions(table, prediction):
    for index, name in enumerate(Q_COLUMNS):
        position = table.schema.get_field_index(name)
        table = table.set_column(position, table.schema.field(position), pa.array(prediction[:, index]))
    return table


def fit_fold(dataset, fold, scratch):
    start = perf_counter()
    train, calib, val, val_window, censored, observed = read_fold(dataset, fold)
    signed = ~censored
    dictionaries = fit_categories(train)
    train_x, train_elapsed = build_features(train, dictionaries)
    calib_x, calib_elapsed = build_features(calib, dictionaries)
    val_x, val_elapsed = build_features(val, dictionaries)
    train_y = remaining_target(train, train_elapsed)
    calib_y = (observed[signed] - calib_elapsed[signed]).astype(np.float32)
    elapsed_at_split = (fold.split_time - numpy_column(calib, "pay_time")) / ONE_HOUR
    imputed = impute_censored(
        numpy_column(train, CARRIER), numpy_column(train, TARGET), numpy_column(calib, CARRIER),
        censored, observed, elapsed_at_split,
    )
    print(f"\n## Fold {fold.number} 训练 {len(train):,}，早停 {signed.sum():,}，"
          f"完整 calib {len(calib):,}，val {len(val):,}。")
    route_train, route_calib, route_val = build_route_only_features(dataset, fold, train, calib, val, train_y)
    c_ids, v_ids = calib.select(["pkg_no", CARRIER, "pay_time"]), val.select(["pkg_no", CARRIER])
    del train, calib, val, dictionaries, train_elapsed

    calib_features, val_features = (scratch / f"{name}_features.parquet" for name in ("calib", "val"))
    write_features(calib_x, route_calib, calib_features)
    write_features(val_x, route_val, val_features)
    del val_x, route_val
    # 早停 Pool 只包含切分点前已签收的包裹；校准和验证预测都从磁盘分批加载。
    signed_pa = pa.array(signed)
    early_x = pa.Table.from_arrays([*calib_x.columns, *route_calib.columns],
                                  names=[*calib_x.column_names, *route_calib.column_names]).filter(signed_pa)
    early_pool = make_pool(early_x, calib_y)
    del early_x, calib_x, route_calib, calib_y
    features = pa.Table.from_arrays([*train_x.columns, *route_train.columns],
                                   names=[*train_x.column_names, *route_train.column_names])
    assert features.num_columns == 41 and features.column_names == early_pool.get_feature_names()
    train_pool = make_pool(features, train_y)
    del features, train_x, route_train, train_y
    gc.collect()
    show_memory("CatBoost Pool 已构建")

    loss = "MultiQuantile:alpha=" + ",".join(map(str, QUANTILES))
    model = CatBoostRegressor(
        loss_function=loss, iterations=1500, learning_rate=0.06, depth=6,
        l2_leaf_reg=6.0, border_count=128, random_seed=42, task_type="CPU",
        max_ctr_complexity=2, bootstrap_type="Bernoulli", subsample=0.8, rsm=0.8, one_hot_max_size=16,
        thread_count=THREADS, allow_writing_files=False, early_stopping_rounds=80,
    )
    fit_started = perf_counter()
    model.fit(train_pool, eval_set=early_pool, verbose=25, log_cout=sys.stdout, log_cerr=sys.stderr)
    print(f"Fold {fold.number} CatBoost 最佳迭代 {model.get_best_iteration()+1}，"
          f"训练耗时 {perf_counter()-fit_started:.1f} 秒。")
    del train_pool, early_pool
    gc.collect()
    show_memory("CatBoost 训练结束")
    c_pred = predict_batches(model, calib_features, calib_elapsed)
    v_pred = predict_batches(model, val_features, val_elapsed)
    del model
    calib_features.unlink()
    val_features.unlink()

    calib_ref, val_ref = read_cache(LGB_CALIB, fold), read_cache(LGB_VAL, fold)
    # 原缓存的 pred_mean 随元数据保留。四组加权校准只使用八列分位数。
    assert c_ids.equals(calib_ref.select(c_ids.column_names))
    assert v_ids.equals(val_ref.select(v_ids.column_names))
    np.testing.assert_array_equal(numpy_column(calib_ref, "is_censored"), censored)
    np.testing.assert_array_equal(numpy_column(calib_ref, "y_obs"), observed)
    np.testing.assert_array_equal(np.isnan(observed), censored)
    for key, values in (("y_calib_imputed", imputed), ("elapsed_at_split", elapsed_at_split),
                        ("pay_to_issue", calib_elapsed)):
        np.testing.assert_array_equal(numpy_column(calib_ref, key), values)
        assert np.isfinite(values).all()
    np.testing.assert_array_equal(numpy_column(val_ref, "pay_to_issue"), val_elapsed)
    truth = dataset.to_table(columns=["pkg_no", TARGET], filter=val_window, use_threads=False)
    assert truth.equals(val_ref.select(truth.column_names))
    for reference, prediction, elapsed in ((calib_ref, c_pred, calib_elapsed), (val_ref, v_pred, val_elapsed)):
        assert np.isfinite(numpy_column(reference, "pred_mean")).all()
        assert np.isfinite(elapsed).all() and np.all(prediction >= elapsed[:, None] + np.float32(1))
    assert np.isfinite(observed[signed]).all() and np.isfinite(numpy_column(truth, TARGET)).all()
    print(f"Fold {fold.number} 缓存行序、删失掩码、补全与真值均与 v0.3.1 对齐，"
          f"耗时 {perf_counter()-start:.1f} 秒。")
    return with_predictions(calib_ref, c_pred), with_predictions(val_ref, v_pred)


def train_and_cache(scratch):
    dataset = ds.dataset(TRAIN_PARQUET, format="parquet")
    c_stage, v_stage = (scratch / path.name for path in (CB_CALIB, CB_VAL))
    with pq.ParquetWriter(c_stage, pq.read_schema(LGB_CALIB), compression="zstd") as cw, \
         pq.ParquetWriter(v_stage, pq.read_schema(LGB_VAL), compression="zstd") as vw:
        for fold in get_rolling_folds():
            calib, val = fit_fold(dataset, fold, scratch)
            cw.write_table(calib)
            vw.write_table(val)
            del calib, val
            gc.collect()
    c_stage.replace(CB_CALIB)
    v_stage.replace(CB_VAL)


def blend(lgb, cb, weight):
    return enforce_monotonic(weight * lgb + (1.0 - weight) * cb)


def choose_weight(fold):
    lgb = read_cache(LGB_CALIB, fold, ["pkg_no", *Q_COLUMNS, "is_censored", "y_obs"])
    cb = read_cache(CB_CALIB, fold, ["pkg_no", *Q_COLUMNS])
    assert lgb["pkg_no"].equals(cb["pkg_no"])
    signed = ~numpy_column(lgb, "is_censored")
    y = numpy_column(lgb, "y_obs")[signed, None]
    lgb_q, cb_q = q_matrix(lgb)[signed], q_matrix(cb)[signed]
    levels = np.array(QUANTILES)
    losses = {}
    for point in range(11):
        w = point / 10
        errors = y - blend(lgb_q, cb_q, w)
        pinball = np.maximum(levels * errors, (levels - 1.0) * errors)
        losses[w] = pinball.mean(axis=0)
    selected = min(losses, key=lambda w: (losses[w].mean(), abs(w - .5), w))
    print(f"\n## Fold {fold.number} 已签收 calib Pinball Loss（{signed.sum():,} 件，小时）\n")
    print_table(("LightGBM 权重", *Q_COLUMNS, "8 档均值"), (
        (f"{w:.1f}", *(f"{value:.6f}" for value in loss), f"{loss.mean():.6f}")
        for w, loss in losses.items()
    ))
    print(f"Fold {fold.number} 仅按 calib 选出的 LightGBM 权重 w*={selected:.1f}。")
    return selected


def write_blend(fold, weight, lgb_path, cb_path, destination, metadata):
    cb = read_cache(cb_path, fold, metadata)
    lgb = read_cache(lgb_path, fold, ["pkg_no", *Q_COLUMNS])
    assert lgb["pkg_no"].equals(cb["pkg_no"])
    pq.write_table(with_predictions(cb, blend(q_matrix(lgb), q_matrix(cb), weight)),
                   destination, compression="zstd")


def evaluate_fold(fold, scratch):
    weight = choose_weight(fold)
    predictions = {}
    ref_ids = None
    fields = ["fold", "pkg_no", CARRIER, "pay_to_issue", *Q_COLUMNS]
    c_tmp, v_tmp = (scratch / f"blend_{part}.parquet" for part in ("calib", "val"))
    for name, w in zip(MODELS, (0.0, .5, weight)):
        print(f"\n## Fold {fold.number} {name} 校准（LightGBM 权重 {w:.1f}）")
        paths = CB_CALIB, CB_VAL
        if w != 0:
            write_blend(fold, w, LGB_CALIB, CB_CALIB, c_tmp, [*fields, "y_calib_imputed"])
            write_blend(fold, w, LGB_VAL, CB_VAL, v_tmp, fields)
            paths = c_tmp, v_tmp
        modes = {.25: {scenario: f"{name}-{suffix}" for scenario, suffix in WEIGHTED.items()}}
        _, ids, quotes = calibrate_cache(fold, *paths, modes)
        if ref_ids is None:
            ref_ids = ids
        else:
            assert ref_ids.equals(ids)
        predictions.update(quotes)
        gc.collect()
        show_memory(f"Fold {fold.number} {name} 校准完成")
    # 验证真值只参与评分，各模型融合权重及校准参数此时均已固定。
    val = read_cache(CB_VAL, fold, ["pkg_no", CARRIER, TARGET])
    assert ref_ids.equals(val.select(ref_ids.column_names))
    carriers, y = numpy_column(val, CARRIER), numpy_column(val, TARGET)
    scores = {name: compute_f4_score(carriers, y, quotes) for name, quotes in predictions.items()}
    diagnostics = {name: per_lsp_diagnostics(carriers, y, quotes) for name, quotes in predictions.items()}
    return scores, diagnostics


def historical_rows():
    comparison = LGB_REPORT.read_text(encoding="utf-8").split("## 两折总分横向比较", 1)[1]
    historical = {}
    for row in comparison.splitlines():
        fields = tuple(field.strip() for field in row.strip("|").split("|"))
        if fields[0] in BASELINES and len(fields) == 8 and fields[0] not in historical:
            historical[fields[0]] = fields
    return [historical[name] for name in BASELINES]


def evaluate(scratch, history):
    if fine.FAST_STATS is not None:
        fine.set_num_threads(min(fine.config.NUMBA_NUM_THREADS, 8))
    results = [evaluate_fold(fold, scratch) for fold in get_rolling_folds()]
    keys = SCORE_COLUMNS[:5]
    names = tuple(results[0][0])
    averages = {name: {key: np.mean([score[name][key] for score, _ in results]) for key in keys}
                for name in names}
    print("\n## 两折总分横向对比（等权平均，越低越好）\n")
    rows = [(name, *(f"{score[name]['A']:.6f}" for score, _ in results),
             *(f"{averages[name][key]:.6f}" for key in keys)) for name in names]
    print_table(("方案", "Fold 1 A", "Fold 2 A", *keys[:3], "标准版 B", "严格版 A"), [*history, *rows])
    winner = min(names, key=lambda name: averages[name]["A"])
    print(f"\nv0.4 平均严格版 A 最低：{winner}（{averages[winner]['A']:.6f}）。")
    print_diagnostics(winner, results)


def main():
    started = perf_counter()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", line_buffering=True)
    history = historical_rows()
    assert not (PROJECT_ROOT / "catboost_info").exists()
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    with SUMMARY.open("w", encoding="utf-8", buffering=1) as report, \
         redirect_stdout(Tee(sys.stdout, report)), redirect_stderr(Tee(sys.stderr, report)), \
         TemporaryDirectory(dir=OOF_DIR, prefix=".cb_q_v04-") as tmp:
        print("# F4 v0.4 CatBoost 多分位数与 LightGBM v0.3.1 分布融合\n")
        print("复用 v0.3.1 的 41 列特征、滚动切分、删失补全与报价校准。")
        print("缓存保留 v0.3.1 的 pred_mean 供格式兼容。加权校准仅使用八列分位数。")
        print("y_obs 按 v0.3.1 保留右删失 NaN，已签收真值、补全和预测均须有限。")
        show_memory("运行开始")
        scratch = Path(tmp)
        train_and_cache(scratch)
        evaluate(scratch, history)
        assert not (PROJECT_ROOT / "catboost_info").exists()
        print()
        print_peak_memory()
        print(f"端到端用时 {perf_counter()-started:.1f} 秒。")


if __name__ == "__main__":
    main()

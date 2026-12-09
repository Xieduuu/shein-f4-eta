"""Train and evaluate the 46-feature F4 CatBoost quantile model."""

from __future__ import annotations

import argparse
import gc
import os
import sys
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from configs.paths import OOF_DIR, OUTPUT_DIR, PROJECT_ROOT

PREFIX = "cb_q_v06"
REFERENCE = "cb_q_v04"
ENSEMBLE = ("lgb_q_v06", PREFIX, "nn_q_v06")
RECORD_A = 79.604036
SCORE_KEYS = ("ME", "pen_ontime", "pen_severe", "B", "A")


def make_pool(features, threads, labels=None, *, smoke=False):
    import numpy as np
    import pandas as pd
    from catboost import Pool

    from src.models.lgb_baseline import CAT_FEATURES
    from src.models.lgb_quantile_v06 import NEW_CATEGORIES, as_numpy

    categories = (*CAT_FEATURES, *NEW_CATEGORIES)
    assert features.num_columns == 46 and len(categories) == 16
    assert set(categories).issubset(features.column_names)
    columns = {}
    for name in features.column_names:
        values = as_numpy(features, name)
        if name in categories:
            assert values.dtype.kind == "i" and (values >= -1).all(), name
            # Keep LightGBM's category identity, including its shared -1 code.
            labels_by_code = pd.RangeIndex(-1, int(values.max()) + 1).astype(str)
            column = pd.Categorical.from_codes(values + 1, categories=labels_by_code)
            if smoke:
                np.testing.assert_array_equal(np.asarray(column).astype(np.int32), values, err_msg=name)
        else:
            column = values.astype(np.float32, copy=False)
            assert not np.isinf(column).any(), name
            if smoke:
                np.testing.assert_array_equal(column, values, err_msg=name)
        columns[name] = column
    frame = pd.DataFrame(columns, copy=False)
    pool = Pool(frame, label=labels, cat_features=list(categories), thread_count=threads)
    assert pool.get_feature_names() == features.column_names
    assert len(pool.get_cat_feature_indices()) == len(categories)
    if smoke:
        numeric = [name for name in features.column_names if name not in categories]
        assert len(numeric) == 30 and all(frame[name].dtype == np.float32 for name in numeric)
    return pool


def predict_batches(model, path, elapsed, threads, smoke):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from src.models.cb_quantile_v04 import BATCH_SIZE
    from src.models.lgb_quantile import QUANTILES
    from src.models.lgb_quantile_v06 import strict_quantiles

    prediction = np.empty((len(elapsed), len(QUANTILES)), dtype=np.float32)
    start = 0
    with pq.ParquetFile(path) as disk:
        for batch in disk.iter_batches(batch_size=BATCH_SIZE, use_threads=False):
            stop = start + batch.num_rows
            pool = make_pool(pa.Table.from_batches([batch]), threads, smoke=smoke)
            remaining = model.predict(pool, thread_count=threads)
            assert np.isfinite(remaining).all()
            prediction[start:stop] = np.maximum(remaining, 1.0) + elapsed[start:stop, None]
            start = stop
    assert start == len(elapsed)
    strict_quantiles(prediction)
    assert np.all(prediction >= elapsed[:, None] + np.float32(1))
    return prediction


def fit_fold(dataset, fold, scratch, threads, smoke):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from catboost import CatBoostRegressor

    from src.models import lgb_quantile as legacy
    from src.models.cb_quantile_v04 import BATCH_SIZE, show_memory, with_predictions
    from src.models.lgb_quantile_v06 import as_numpy, assert_aligned, make_features, read_cache, read_smoke_fold

    started = perf_counter()
    data = read_smoke_fold(dataset, fold, legacy) if smoke else legacy.read_fold(dataset, fold)
    train, calib, val, val_window, censored, observed = data
    del data
    signed = ~censored
    assert signed.any() and np.isfinite(observed[signed]).all() and np.isnan(observed[censored]).all()
    print(f"Fold {fold.number}: train={len(train):,}, calib={len(calib):,} "
          f"(signed={signed.sum():,}), val={len(val):,}.")
    (train_x, calib_x, val_x), (_, calib_elapsed, val_elapsed), train_y = make_features((train, calib, val), smoke)
    early_y = (observed[signed] - calib_elapsed[signed]).astype(np.float32)
    assert np.isfinite(train_y).all() and np.isfinite(early_y).all()

    elapsed_at_split = (fold.split_time - as_numpy(calib, "pay_time")) / legacy.ONE_HOUR
    calib_ids = calib.select(["pkg_no", legacy.CARRIER, "pay_time"])
    val_ids = val.select(["pkg_no", legacy.CARRIER])
    imputed = legacy.impute_censored(as_numpy(train, legacy.CARRIER), as_numpy(train, legacy.TARGET),
                                    as_numpy(calib, legacy.CARRIER), censored, observed, elapsed_at_split)
    del train, calib, val

    calib_features, val_features = (scratch / f"{part}_features.parquet" for part in ("calib", "val"))
    for features, path in ((calib_x, calib_features), (val_x, val_features)):
        pq.write_table(features, path, compression="zstd", row_group_size=BATCH_SIZE)
    del features, val_x
    early_pool = make_pool(calib_x.filter(pa.array(signed)), threads, early_y, smoke=smoke)
    del calib_x
    train_pool = make_pool(train_x, threads, train_y, smoke=smoke)
    del train_x
    gc.collect()
    show_memory("CatBoost Pool")

    model = CatBoostRegressor(
        loss_function="MultiQuantile:alpha=" + ",".join(map(str, legacy.QUANTILES)),
        iterations=15 if smoke else 1500, learning_rate=0.06, depth=6, l2_leaf_reg=6.0,
        border_count=128, random_seed=42, task_type="CPU", max_ctr_complexity=2,
        bootstrap_type="Bernoulli", subsample=0.8, rsm=0.8, one_hot_max_size=16,
        thread_count=threads, allow_writing_files=False, train_dir=str(scratch / "catboost_info"),
        early_stopping_rounds=80,
    )
    model.fit(train_pool, eval_set=early_pool, verbose=25, log_cout=sys.stdout, log_cerr=sys.stderr)
    del train_pool, early_pool
    gc.collect()
    show_memory("CatBoost fit")
    c_pred = predict_batches(model, calib_features, calib_elapsed, threads, smoke)
    v_pred = predict_batches(model, val_features, val_elapsed, threads, smoke)
    del model
    calib_features.unlink()
    val_features.unlink()

    calib_ref, val_ref = (read_cache(REFERENCE, part, fold) for part in ("calib", "val"))
    if smoke:
        calib_ref, val_ref = calib_ref.slice(0, len(calib_ids)), val_ref.slice(0, len(val_ids))
    assert_aligned(calib_ref.select(calib_ids.column_names), calib_ids)
    assert_aligned(val_ref.select(val_ids.column_names), val_ids)
    truth_scanner = dataset.scanner(columns=["pkg_no", legacy.TARGET], filter=val_window, use_threads=False)
    truth = truth_scanner.head(len(val_ids)) if smoke else truth_scanner.to_table()
    assert_aligned(val_ref.select(truth.column_names), truth)
    assert np.isfinite(as_numpy(truth, legacy.TARGET)).all()
    for field, values in (("is_censored", censored), ("y_obs", observed), ("elapsed_at_split", elapsed_at_split),
                          ("pay_to_issue", calib_elapsed)):
        np.testing.assert_array_equal(as_numpy(calib_ref, field), values, err_msg=field)
    np.testing.assert_array_equal(as_numpy(val_ref, "pay_to_issue"), val_elapsed)
    assert np.isfinite(imputed).all()
    if not smoke:
        np.testing.assert_array_equal(as_numpy(calib_ref, "y_calib_imputed"), imputed)
    for table in (calib_ref, val_ref):
        assert np.isfinite(as_numpy(table, "pred_mean")).all()
    if smoke:
        print("LightGBM v06 feature parity PASS: 16 string categories and 30 float32 columns in Pools.")
    print(f"Fold {fold.number}: cache row order and metadata aligned; {perf_counter()-started:.1f}s.")
    return with_predictions(calib_ref, c_pred), with_predictions(val_ref, v_pred)


def verify_cache(path, part, folds, smoke):
    import numpy as np
    import pyarrow.parquet as pq

    from src.models.lgb_quantile import Q_COLUMNS
    from src.models.lgb_quantile_v06 import as_numpy, assert_aligned, cache_path, read_cache

    reference = cache_path(REFERENCE, part)
    with pq.ParquetFile(path) as disk:
        assert disk.schema_arrow.equals(pq.read_schema(reference), check_metadata=True), part
        expected_rows = len(folds) * 2000 if smoke else pq.read_metadata(reference).num_rows
        assert disk.metadata.num_rows == expected_rows, part
        # Compare file order across folds in addition to the per-fold checks.
        keys = ["fold", "pkg_no", "pred_mean"]
        actual = disk.read(columns=keys, use_threads=False)
        if smoke:
            import pyarrow as pa

            expected = pa.concat_tables([read_cache(REFERENCE, part, fold, keys).slice(0, 2000) for fold in folds])
        else:
            expected = pq.read_table(reference, columns=keys, use_threads=False)
        assert_aligned(expected, actual)
        for batch in disk.iter_batches(columns=["pred_mean", *Q_COLUMNS], use_threads=False):
            q = np.column_stack([as_numpy(batch, name) for name in Q_COLUMNS])
            assert np.isfinite(as_numpy(batch, "pred_mean")).all()
            assert np.isfinite(q).all() and np.all(np.diff(q, axis=1) > 0)
    print(f"{part}: {expected_rows:,} rows; v0.4 schema, pkg_no order, inherited pred_mean, "
          "finite predictions and strict quantile order PASS.")


def train(scratch, smoke):
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    from configs.paths import TRAIN_PARQUET
    from src.cv import get_rolling_folds
    from src.models.lgb_quantile_v06 import PARTS, cache_path

    threads = int(os.environ.get("F4_CB_THREADS", "12"))
    if threads < 1:
        raise ValueError("F4_CB_THREADS must be a positive integer")
    print(f"CatBoost CPU: {threads} threads, up to {15 if smoke else 1500} iterations per fold.")
    schemas = [pq.read_schema(cache_path(REFERENCE, part)) for part in PARTS]
    dataset = ds.dataset(TRAIN_PARQUET, format="parquet")
    folds = get_rolling_folds()
    with ExitStack() as stack:
        writers = [stack.enter_context(pq.ParquetWriter(cache_path(PREFIX, part, scratch), schema,
                                                      compression="zstd"))
                   for part, schema in zip(PARTS, schemas)]
        for fold in folds:
            caches = fit_fold(dataset, fold, scratch, threads, smoke)
            for writer, table in zip(writers, caches):
                writer.write_table(table)
            del caches, table
            gc.collect()
    for part in PARTS:
        verify_cache(cache_path(PREFIX, part, scratch), part, folds, smoke)


def evaluate():
    import numpy as np

    from src.calibration import biased_drift_opt as bias
    from src.cv import get_rolling_folds
    from src.models.lgb_quantile_v06 import (
        BIAS, PARTS, as_numpy, assert_aligned, cache_path, global_weights, read_cache,
    )

    nn, km = bias.nn, bias.km
    folds = get_rolling_folds()
    for prefix in (*ENSEMBLE, REFERENCE):
        for part in PARTS:
            if not cache_path(prefix, part).is_file():
                raise FileNotFoundError(cache_path(prefix, part))
    if km.fine.FAST_STATS is not None:
        km.fine.set_num_threads(min(km.fine.config.NUMBA_NUM_THREADS, 8))

    for fold in folds:
        fields = ["pkg_no", "y_obs", "is_censored"]
        old, new = (read_cache(prefix, "calib", fold, [*fields, *nn.Q_COLUMNS])
                    for prefix in (REFERENCE, PREFIX))
        assert_aligned(old.select(fields), new.select(fields))
        signed = ~as_numpy(new, "is_censored")
        truth = as_numpy(new, "y_obs")[signed]
        assert len(truth) and np.isfinite(truth).all()
        losses = [nn.pinball_by_quantile(np.column_stack([as_numpy(table, name)[signed] for name in nn.Q_COLUMNS]),
                                       truth) for table in (old, new)]
        assert np.isfinite(losses).all()
        print(f"\nFold {fold.number}: single-model pinball loss on {len(truth):,} signed calib rows.")
        bias.print_table(("Model", *nn.Q_COLUMNS, "Mean"), (
            (name, *(f"{value:.6f}" for value in (*loss, loss.mean())))
            for name, loss in zip((REFERENCE, PREFIX, "v06 - v04"), (*losses, losses[1] - losses[0]))
        ))
    del old, new

    def load_ensemble(part, fold, fields):
        rows, matrices = None, []
        for prefix in ENSEMBLE:
            table = read_cache(prefix, part, fold, [*fields, *nn.Q_COLUMNS])
            metadata = table.select(fields)
            if rows is None:
                rows = metadata
            else:
                assert_aligned(rows, metadata)
            matrix = np.column_stack([as_numpy(table, name) for name in nn.Q_COLUMNS])
            gaps = np.diff(matrix, axis=1)
            assert np.isfinite(matrix).all() and (gaps >= 0).all(), (prefix, part, fold.number)
            if prefix == PREFIX:
                assert (gaps > 0).all(), (prefix, part, fold.number)
            matrices.append(matrix)
        return rows, matrices

    plain = km.scenario_name(True, 0.)
    scenarios = (plain, bias.BASE, BIAS)
    original_scenarios = bias.scenarios

    def selected_drifts(congestion):
        drifts = original_scenarios(congestion)
        return {plain: bias.Drift(km.SIGMA0, 0., 0.), bias.BASE: drifts[bias.BASE], BIAS: drifts[BIAS]}

    fusion = " + ".join(ENSEMBLE)
    results = []
    for fold, excess in zip(folds, bias.make_snapshots(folds)):
        print(f"\nFold {fold.number}: {fusion}")
        calib, matrices = load_ensemble("calib", fold, bias.CAL_FIELDS)
        observed = as_numpy(calib, "y_obs")
        curves, censored, elapsed = km.read_survival(fold, calib)
        assert np.isfinite(observed[~censored]).all() and np.isnan(observed[censored]).all()
        weights = global_weights(matrices, observed, ~censored, nn)
        cq = nn.blend_prediction(matrices, weights)
        del matrices
        val, matrices = load_ensemble("val", fold, bias.IDS)
        vq = nn.blend_prediction(matrices, weights)
        del matrices
        with patch.multiple(bias, scenarios=selected_drifts, SCENARIOS=scenarios):
            quotes, edges = bias.select_offers(fold, fusion, calib, val, cq, vq,
                                              observed, censored, elapsed, curves, excess)
        truth = read_cache(ENSEMBLE[0], "val", fold, ["pkg_no", bias.TARGET])
        assert truth["pkg_no"].equals(val["pkg_no"])
        groups, target = as_numpy(val, bias.CARRIER), as_numpy(truth, bias.TARGET)
        assert np.isfinite(target).all()
        scores, diagnostics = {}, {}
        for mode, quote in quotes.items():
            assert np.isfinite(quote).all() and (quote > 0).all()
            scores[fusion, mode] = km.compute_f4_score(groups, target, quote)
            if mode in (bias.BASE, BIAS):
                diagnostics[fusion, mode] = km.per_lsp_diagnostics(groups, target, quote)
        results.append((scores, diagnostics, {fusion: edges}))
        del calib, val, cq, vq, quotes, truth, groups, target, quote, observed, censored, elapsed, curves

    print(f"\nValidation scores. Equal fold weights. Historical mean A {RECORD_A:.6f}; lower is better.")
    rows = []
    for mode in scenarios:
        fold_scores = [tuple(scores[fusion, mode][key] for key in SCORE_KEYS) for scores, _, _ in results]
        for fold, values in zip(folds, fold_scores):
            rows.append((mode, fold.number, *(f"{value:.6f}" for value in values), ""))
        mean = np.mean(fold_scores, axis=0)
        rows.append((mode, "Mean", *(f"{value:.6f}" for value in mean), f"{mean[-1] - RECORD_A:+.6f}"))
    bias.print_table(("Calibration", "Fold", *SCORE_KEYS, "Mean A - record"), rows)
    bias.print_diagnostics(results, fusion, BIAS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("smoke", "train", "eval"))
    stage = parser.parse_args().stage
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
        sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
    started = perf_counter()
    from src.models.lgb_quantile_v06 import BlockTorch, PARTS, Tee, cache_path

    if stage == "smoke":
        info_paths = {Path.cwd() / "catboost_info", PROJECT_ROOT / "catboost_info"}
        assert not any(path.exists() for path in info_paths), "catboost_info already exists"
        blocker = BlockTorch()
        assert "torch" not in sys.modules
        sys.meta_path.insert(0, blocker)
        try:
            with TemporaryDirectory(prefix="cb-v06-smoke-") as tmp:
                train(Path(tmp), smoke=True)
        finally:
            sys.meta_path.remove(blocker)
        assert not blocker.attempted and not any(name.split(".")[0] == "torch" for name in sys.modules)
        assert not any(path.exists() for path in info_paths) and not Path(tmp).exists()
        print(f"Smoke PASS: zero torch import attempts, no catboost_info, temporary files removed; "
              f"{perf_counter()-started:.2f}s.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    name = "v06_cb_train_summary.txt" if stage == "train" else "v06_cb_summary.txt"
    with TemporaryDirectory(dir=OUTPUT_DIR, prefix=".cb-v06-") as tmp:
        scratch = Path(tmp)
        with (scratch / name).open("w", encoding="utf-8") as report:
            with redirect_stdout(Tee(sys.stdout, report)), redirect_stderr(Tee(sys.stderr, report)):
                if stage == "train":
                    train(scratch, smoke=False)
                else:
                    evaluate()
                print(f"{stage} finished in {perf_counter()-started:.2f}s.")
        if stage == "train":
            OOF_DIR.mkdir(parents=True, exist_ok=True)
            for part in PARTS:
                cache_path(PREFIX, part, scratch).replace(cache_path(PREFIX, part))
        (scratch / name).replace(OUTPUT_DIR / name)


if __name__ == "__main__":
    main()

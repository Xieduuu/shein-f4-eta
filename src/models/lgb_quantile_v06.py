"""Train and evaluate the 46-feature F4 LightGBM quantile model."""

from __future__ import annotations

import argparse
import ast
import os
import sys
from contextlib import ExitStack, redirect_stdout
from importlib.abc import MetaPathFinder
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from configs.paths import OOF_DIR, OUTPUT_DIR, TRAIN_PARQUET
from src.cv import get_rolling_folds

PREFIX = "lgb_q_v06"
REFERENCE = "lgb_q_v031"
PARTS = ("calib", "val")
PTI_GROUP = ("stk_cate_tp_nm", "lgs_company_nm", "shpp_chnl")
NEW_CATEGORIES = ("issue_weekday_6h", "carrier_weekend_cutoff")
BIAS = "bias-r10-k35"
BENCHMARKS = {"v0.5.2-global": 79.977348, "v0.6-global": 79.983725}


class BlockTorch(MetaPathFinder):
    def __init__(self):
        self.attempted = set()

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "torch":
            self.attempted.add(fullname)
            raise ModuleNotFoundError(f"{fullname} is blocked during LightGBM training", name=fullname)


class Tee:
    def __init__(self, console, report):
        self.console, self.report = console, report

    def write(self, message):
        self.report.write(message)
        return self.console.write(message)

    def flush(self):
        self.console.flush()
        self.report.flush()


def cache_path(prefix, part, directory=OOF_DIR):
    return directory / f"{prefix}_{part}.parquet"


def read_cache(prefix, part, fold, columns=None):
    return pq.read_table(cache_path(prefix, part), columns=columns,
                         filters=[("fold", "=", fold.number)], use_threads=False)


def as_numpy(table, name):
    return table[name].to_numpy(zero_copy_only=False)


def payment_day_blocks(train, smoke):
    pay = as_numpy(train, "pay_time").astype("datetime64[D]")
    days = np.unique(pay)
    if len(days) < 5:
        if smoke:
            print(f"Smoke OOF: {len(days)} payment day(s); splitting training rows into five blocks.")
            return np.repeat(np.arange(5), [len(rows) for rows in np.array_split(pay, 5)])
        raise ValueError("Route and PTI OOF features require at least five training payment days")
    return np.searchsorted([block[-1] for block in np.array_split(days, 5)], pay)


def grouped_quantiles(keys, values, levels):
    order = np.lexsort((values, keys))
    groups, first, counts = np.unique(keys[order], return_index=True, return_counts=True)
    ordered = values[order]
    ranks = (counts[:, None] - 1) * levels
    lo = np.floor(ranks).astype(np.int64)
    hi = np.ceil(ranks).astype(np.int64)
    left, right = ordered[first[:, None] + lo], ordered[first[:, None] + hi]
    return groups, left + (right - left) * (ranks - lo)


def build_pti_features(tables, elapsed, blocks):
    from src.features.dynamic_features import route_codes, route_lookup

    groups = route_codes(tables, PTI_GROUP)
    carriers = route_codes(tables, (PTI_GROUP[1],))
    levels = np.array([.50, .90])

    def history(rows):
        values = elapsed[0][rows]
        group_ids, group_stats = grouped_quantiles(groups[0][rows], values, levels)
        carrier_ids, carrier_stats = grouped_quantiles(carriers[0][rows], values, levels)
        return ((group_ids, np.vstack((group_stats, [np.nan, np.nan]))),
                (carrier_ids, np.vstack((carrier_stats, np.quantile(values, levels)))))

    def lookup(group_keys, carrier_keys, fitted):
        group_history, carrier_history = fitted
        stats = route_lookup(group_keys, *group_history)
        missing = np.isnan(stats[:, 0])
        stats[missing] = route_lookup(carrier_keys[missing], *carrier_history)
        return stats.astype(np.float32, copy=False)

    train_stats = np.empty((len(tables[0]), len(levels)), dtype=np.float32)
    for block in range(5):
        hold = blocks == block
        train_stats[hold] = lookup(groups[0][hold], carriers[0][hold], history(~hold))
    full = history(slice(None))
    stats = (train_stats, *(lookup(groups[i], carriers[i], full) for i in (1, 2)))
    return tuple(pa.table({
        "pti_minus_p90": pti - p90,
        "pti_diff": pti - median,
        "pti_ratio": pti / np.maximum(median, np.float32(.5)),
    }) for pti, (median, p90) in zip(elapsed, (values.T for values in stats)))


def v06_categories(table, base):
    weekday, hour = (as_numpy(base, name) for name in ("issue_dayofweek", "issue_hour"))
    weekday_6h = pc.binary_join_element_wise(
        pc.cast(pa.array(weekday), pa.string()), pc.cast(pa.array(hour // 6), pa.string()), "_")
    cutoff = np.select(
        [weekday <= 3, (weekday == 4) & (hour < 18), weekday == 5, weekday == 6],
        ["Mon-Thu", "Fri before 18:00", "Sat", "Sun"], default="Fri since 18:00")
    carrier = pc.fill_null(pc.cast(table[PTI_GROUP[1]], pa.string()), "<missing>")
    return pa.table({NEW_CATEGORIES[0]: weekday_6h,
                     NEW_CATEGORIES[1]: pc.binary_join_element_wise(carrier, pa.array(cutoff), " | ")})


def verify_nn_features(tables, features, categories, vocab, elapsed, remaining, blocks):
    """Execute the reference's pure feature functions without importing its model module."""
    source = Path(__file__).with_name("nn_quantile_v05.py")
    names = {
        "CARRIER", "ONE_HOUR", "CAT_FEATURES", "V06_CAT_FEATURES", "PTI_GROUP", "ROUTES",
        "numpy_column", "base_features", "route_codes", "grouped_quantiles", "route_statistics",
        "route_lookup", "payment_day_blocks", "build_route_only_features", "build_pti_features",
        "add_v06_categories",
    }
    nodes = []
    for node in ast.parse(source.read_text(encoding="utf-8"), filename=str(source)).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            nodes.append(node)
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in names for target in node.targets
        ):
            nodes.append(node)
    nn = {"np": np, "pa": pa, "pc": pc}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), nn)
    assert names <= nn.keys()
    assert nn["V06_CAT_FEATURES"] == NEW_CATEGORIES
    np.testing.assert_array_equal(blocks, nn["payment_day_blocks"](tables[0], True))
    nn_bases, nn_elapsed = zip(*(nn["base_features"](table) for table in tables))
    nn_remaining = (as_numpy(tables[0], "y_total_hours") - nn_elapsed[0]).astype(np.float32)
    np.testing.assert_array_equal(remaining, nn_remaining)
    nn_routes = nn["build_route_only_features"](tables, nn_remaining, blocks)
    nn_pti = nn["build_pti_features"](tables, nn_elapsed, blocks)
    category_names = (*nn["CAT_FEATURES"], *NEW_CATEGORIES)
    for i, (table, actual) in enumerate(zip(tables, features)):
        np.testing.assert_array_equal(elapsed[i], nn_elapsed[i])
        expected = nn["add_v06_categories"](table, nn_bases[i])
        assert categories[i].equals(expected.select(NEW_CATEGORIES))
        assert set(actual.column_names) == {
            *nn_bases[i].column_names, *nn_routes[i].column_names, *nn_pti[i], *category_names,
        }
        for reference in (nn_bases[i], nn_routes[i], pa.table(nn_pti[i])):
            for name in reference.column_names:
                assert actual[name].type == reference[name].type, name
                np.testing.assert_array_equal(as_numpy(actual, name), as_numpy(reference, name),
                                              err_msg=f"split {i}, feature {name}")
        for name in category_names:
            # Compare category identity before model-specific encoding. Unseen values map to -1 in LGB.
            expected_codes = pc.fill_null(pc.index_in(expected[name], value_set=vocab[name]), -1)
            assert actual[name].equals(expected_codes), (i, name)
    print("NN v06 parity PASS: five OOF blocks, 30 numeric columns and 16 category values (all splits).")


def make_features(tables, smoke):
    from src.features.dynamic_features import ROUTES, route_codes, route_lookup, route_statistics
    from src.models.lgb_baseline import build_features, fit_categories, remaining_target

    dictionaries = fit_categories(tables[0])
    bases, elapsed = zip(*(build_features(table, dictionaries) for table in tables))
    remaining = remaining_target(tables[0], elapsed[0])
    blocks = payment_day_blocks(tables[0], smoke)
    columns = ({}, {}, {})
    for route, fields in ROUTES:
        train, calib, val = route_codes(tables, fields)
        train_stats = np.empty((len(train), 3), dtype=np.float32)
        for block in range(5):
            hold = blocks == block
            fitted = route_statistics(train[~hold], remaining[~hold])
            train_stats[hold] = route_lookup(train[hold], *fitted)
        fitted = route_statistics(train, remaining)
        for output, values in zip(columns, (train_stats, route_lookup(calib, *fitted),
                                            route_lookup(val, *fitted))):
            for i, suffix in enumerate(("p50", "p90", "p97")):
                output[f"route_{route}_{suffix}"] = np.ascontiguousarray(values[:, i])
            output[f"route_{route}_spread"] = values[:, 2] - values[:, 0]
    routes = tuple(pa.table(values) for values in columns)
    pti = build_pti_features(tables, elapsed, blocks)
    categories = tuple(v06_categories(table, base) for table, base in zip(tables, bases))
    vocab = {name: pc.unique(categories[0][name]) for name in NEW_CATEGORIES}
    features = tuple(pa.Table.from_arrays(
        [*base.columns, *route.columns, *extra.columns,
         *(pc.fill_null(pc.index_in(cat[name], value_set=vocab[name]), -1) for name in NEW_CATEGORIES)],
        names=[*base.column_names, *route.column_names, *extra.column_names, *NEW_CATEGORIES],
    ) for base, route, extra, cat in zip(bases, routes, pti, categories))
    assert all(x.num_columns == 46 and x.schema.equals(features[0].schema) for x in features)
    if smoke:
        verify_nn_features(tables, features, categories, {**dictionaries, **vocab}, elapsed, remaining, blocks)
    return features, elapsed, remaining


def read_smoke_fold(dataset, fold, legacy):
    known = ds.field("sign_time") < fold.split_time.astype("datetime64[ms]").item()
    tw = legacy.pay_window(fold.train_start, fold.calib_start)
    cw = legacy.pay_window(fold.calib_start, fold.calib_end)
    vw = legacy.pay_window(fold.split_time, fold.val_end)
    source = legacy.SOURCE_FEATURES
    train = dataset.head(8000, columns=[*source, legacy.TARGET], filter=tw & known, use_threads=False)
    calib = dataset.head(2000, columns=["pkg_no", *source], filter=cw, use_threads=False)
    val = dataset.head(2000, columns=["pkg_no", *source], filter=vw, use_threads=False)
    signed = dataset.head(2000, columns=["pkg_no", legacy.TARGET], filter=cw & known, use_threads=False)
    indices = pc.index_in(calib["pkg_no"], value_set=signed["pkg_no"].combine_chunks())
    censored = pc.is_null(indices).to_numpy(zero_copy_only=False)
    observed = pc.take(signed[legacy.TARGET], indices).to_numpy(zero_copy_only=False)
    issue = as_numpy(calib, "issue_time")
    assert not np.any(np.isnat(issue) | (issue >= fold.split_time))
    assert (len(train), len(calib), len(val)) == (8000, 2000, 2000)
    return train, calib, val, vw, censored, observed


def strict_quantiles(matrix):
    assert np.isfinite(matrix).all()
    for i in range(1, matrix.shape[1]):
        previous = matrix[:, i - 1]
        tied = matrix[:, i] <= previous
        matrix[tied, i] = np.nextafter(previous[tied], np.float32(np.inf))
    assert np.isfinite(matrix).all() and np.all(np.diff(matrix, axis=1) > 0)


def fit_fold(dataset, fold, scratch, smoke, legacy):
    data = read_smoke_fold(dataset, fold, legacy) if smoke else legacy.read_fold(dataset, fold)
    train, calib, val, val_window, censored, observed = data
    del data
    (train_x, calib_x, val_x), (train_elapsed, calib_elapsed, val_elapsed), train_y = make_features(
        (train, calib, val), smoke)
    signed = ~censored
    assert signed.any() and np.array_equal(np.isnan(observed), censored)
    assert all(np.isfinite(x).all() for x in (train_elapsed, calib_elapsed, val_elapsed, train_y))
    print(f"Fold {fold.number}: {len(train):,} train / {len(calib):,} calib ({signed.sum():,} signed) / "
          f"{len(val):,} val; {train_x.num_columns} feature columns.")
    elapsed = (fold.split_time - as_numpy(calib, "pay_time")) / legacy.ONE_HOUR
    imputed = legacy.impute_censored(as_numpy(train, legacy.CARRIER), as_numpy(train, legacy.TARGET),
                                    as_numpy(calib, legacy.CARRIER), censored, observed, elapsed)
    assert np.isfinite(imputed).all()
    calib_ids = calib.select(["pkg_no", legacy.CARRIER, "pay_time"])
    val_ids = val.select(["pkg_no", legacy.CARRIER])
    del train, calib, val, train_elapsed
    val_path = scratch / "validation_features.parquet"
    pq.write_table(val_x, val_path, compression="zstd", row_group_size=131072)
    del val_x
    mean_c, mean_v, qs_c, qs_v = legacy.fit_predictions(
        train_x, train_y, calib_x, (observed[signed] - calib_elapsed[signed]).astype(np.float32),
        signed, val_path, calib_elapsed, val_elapsed, fold)
    del train_x, calib_x
    for matrix in (qs_c, qs_v):
        strict_quantiles(matrix)
    query = dataset.scanner(columns=["pkg_no", legacy.TARGET], filter=val_window, use_threads=False)
    truth = query.head(len(val_ids)) if smoke else query.to_table()
    assert truth["pkg_no"].equals(val_ids["pkg_no"])
    calib_cache = pa.table({
        "fold": np.full(len(calib_ids), fold.number, dtype=np.int8),
        **{name: calib_ids[name] for name in calib_ids.column_names},
        "pay_to_issue": calib_elapsed, "is_censored": censored, "y_obs": observed,
        "elapsed_at_split": elapsed, "y_calib_imputed": imputed, "pred_mean": mean_c,
        **{name: qs_c[:, i] for i, name in enumerate(legacy.Q_COLUMNS)},
    })
    val_cache = pa.table({
        "fold": np.full(len(val_ids), fold.number, dtype=np.int8),
        **{name: val_ids[name] for name in val_ids.column_names},
        legacy.TARGET: truth[legacy.TARGET], "pay_to_issue": val_elapsed, "pred_mean": mean_v,
        **{name: qs_v[:, i] for i, name in enumerate(legacy.Q_COLUMNS)},
    })
    return calib_cache, val_cache


def assert_aligned(reference, actual):
    assert reference.column_names == actual.column_names and len(reference) == len(actual)
    for name in reference.column_names:
        if not reference[name].equals(actual[name]):
            np.testing.assert_array_equal(as_numpy(reference, name), as_numpy(actual, name), err_msg=name)


def verify_cache(path, part, folds, q_columns, smoke):
    reference = cache_path(REFERENCE, part)
    predictions = ("pred_mean", *q_columns)
    with pq.ParquetFile(path) as disk:
        assert disk.schema_arrow.equals(pq.read_schema(reference), check_metadata=True), part
        expected_count = len(folds) * 2000 if smoke else pq.read_metadata(reference).num_rows
        assert disk.metadata.num_rows == expected_count, part
        meta = [name for name in disk.schema_arrow.names if name not in predictions
                and not (smoke and name == "y_calib_imputed")]
        for fold in folds:
            expected = read_cache(REFERENCE, part, fold, meta)
            if smoke:
                expected = expected.slice(0, 2000)
            actual = pq.read_table(path, filters=[("fold", "=", fold.number)], use_threads=False)
            assert_aligned(expected, actual.select(meta))
            q = np.column_stack([as_numpy(actual, name) for name in q_columns])
            assert np.isfinite(as_numpy(actual, "pred_mean")).all()
            assert np.isfinite(q).all() and np.all(np.diff(q, axis=1) > 0)
        print(f"{part}: {expected_count:,} rows; v0.3.1 schema and pkg_no order, finite predictions "
              "and strict quantile order PASS.")


def train(scratch, smoke):
    from src.models import lgb_quantile as legacy

    for part in PARTS:
        if not cache_path(REFERENCE, part).is_file():
            raise FileNotFoundError(f"Required v0.3.1 reference: {cache_path(REFERENCE, part)}")
    try:
        threads = int(os.environ.get("F4_LGB_THREADS", "8"))
    except ValueError as error:
        raise ValueError("F4_LGB_THREADS must be a positive integer") from error
    if threads < 1:
        raise ValueError("F4_LGB_THREADS must be a positive integer")
    mean_rounds = 15 if smoke else legacy.NUM_ROUNDS
    quantile_rounds = 15 if smoke else legacy.Q_ROUNDS
    params = {**legacy.baseline_params(), "num_threads": threads}
    print(f"LightGBM {legacy.lgb.__version__}; {threads} threads; "
          f"up to {mean_rounds} mean and {quantile_rounds} quantile rounds.")
    dataset = ds.dataset(TRAIN_PARQUET, format="parquet")
    folds = get_rolling_folds()
    # Scope the extra categorical columns and round limits to the original fitter.
    with patch.multiple(legacy, CAT_FEATURES=(*legacy.CAT_FEATURES, *NEW_CATEGORIES),
                        NUM_ROUNDS=mean_rounds, Q_ROUNDS=quantile_rounds,
                        baseline_params=lambda: params.copy()), ExitStack() as stack:
        writers = None
        for fold in folds:
            caches = fit_fold(dataset, fold, scratch, smoke, legacy)
            if writers is None:
                writers = tuple(stack.enter_context(pq.ParquetWriter(
                    cache_path(PREFIX, part, scratch), table.schema, compression="zstd"))
                    for part, table in zip(PARTS, caches))
            for writer, table in zip(writers, caches):
                writer.write_table(table)
            del caches, table
    for part in PARTS:
        verify_cache(cache_path(PREFIX, part, scratch), part, folds, legacy.Q_COLUMNS, smoke)


def load_ensemble(part, fold, fields, nn_prefix, q_columns):
    base = read_cache(PREFIX, part, fold, [*fields, *q_columns])
    rows = base.select(fields)
    matrices = []
    for prefix in (PREFIX, "cb_q_v04", nn_prefix):
        table = base if prefix == PREFIX else read_cache(prefix, part, fold, [*fields, *q_columns])
        assert_aligned(rows, table.select(fields))
        matrix = np.column_stack([as_numpy(table, name) for name in q_columns])
        assert np.isfinite(matrix).all() and np.all(np.diff(matrix, axis=1) >= 0), prefix
        matrices.append(matrix)
    return rows, matrices


def global_weights(matrices, truth, signed, nn):
    signed_matrices = [matrix[signed] for matrix in matrices]
    truth = truth[signed]

    def loss(weights):
        return nn.pinball_by_quantile(nn.blend_prediction(signed_matrices, weights), truth).mean()

    points = ((i / 20, j / 20, (20 - i - j) / 20)
              for i in range(21) for j in range(21 - i))
    score, weights = min(((loss(point), point) for point in points), key=lambda result: result[0])
    print(f"Global Blend (LGB/CB/NN): {weights[0]:.2f}/{weights[1]:.2f}/{weights[2]:.2f}; "
          f"signed calib mean pinball {score:.6f}.")
    return weights


def evaluate(compare_v052):
    from src.calibration import biased_drift_opt as bias

    nn, km = bias.nn, bias.km
    folds = get_rolling_folds()
    prefixes = ("nn_q_v06", "nn_q_v052") if compare_v052 else ("nn_q_v06",)
    for prefix in (PREFIX, REFERENCE, "cb_q_v04", *prefixes):
        for part in PARTS:
            if not cache_path(prefix, part).is_file():
                raise FileNotFoundError(cache_path(prefix, part))
    if km.fine.FAST_STATS is not None:
        km.fine.set_num_threads(min(km.fine.config.NUMBA_NUM_THREADS, 8))

    def print_pinball(fold):
        fields = ["pkg_no", "y_obs", "is_censored"]
        tables = [read_cache(prefix, "calib", fold, [*fields, *nn.Q_COLUMNS])
                  for prefix in (REFERENCE, PREFIX)]
        assert_aligned(*(table.select(fields) for table in tables))
        signed = ~as_numpy(tables[0], "is_censored")
        truth = as_numpy(tables[0], "y_obs")[signed]
        assert len(truth) and np.isfinite(truth).all()
        scores = [nn.pinball_by_quantile(
            np.column_stack([as_numpy(table, name)[signed] for name in nn.Q_COLUMNS]), truth)
            for table in tables]
        print(f"\nFold {fold.number}: single-model pinball loss on {len(truth):,} signed calib rows.")
        bias.print_table(("Model", *nn.Q_COLUMNS, "Mean"), (
            (label, *(f"{v:.6f}" for v in (*row, row.mean())))
            for label, row in ((REFERENCE, scores[0]), (PREFIX, scores[1]), ("v06 − v031", scores[1] - scores[0]))
        ))

    for fold in folds:
        print_pinball(fold)
    plain = km.scenario_name(True, 0.)
    scenarios = (plain, bias.BASE, BIAS)
    original_scenarios = bias.scenarios

    def selected_drifts(congestion):
        drifts = original_scenarios(congestion)
        return {plain: bias.Drift(km.SIGMA0, 0., 0.), bias.BASE: drifts[bias.BASE], BIAS: drifts[BIAS]}

    scores = {(prefix, mode): [] for prefix in prefixes for mode in scenarios}
    for fold, excess in zip(folds, bias.make_snapshots(folds)):
        for prefix in prefixes:
            print(f"\nFold {fold.number}: {PREFIX} + cb_q_v04 + {prefix}")
            calib, matrices = load_ensemble("calib", fold, bias.CAL_FIELDS, prefix, nn.Q_COLUMNS)
            observed = as_numpy(calib, "y_obs")
            curves, censored, elapsed = km.read_survival(fold, calib)
            assert np.isfinite(observed[~censored]).all() and np.isnan(observed[censored]).all()
            weights = global_weights(matrices, observed, ~censored, nn)
            cq = nn.blend_prediction(matrices, weights)
            del matrices
            val, matrices = load_ensemble("val", fold, bias.IDS, prefix, nn.Q_COLUMNS)
            vq = nn.blend_prediction(matrices, weights)
            del matrices
            with patch.multiple(bias, scenarios=selected_drifts, SCENARIOS=scenarios):
                quotes, _ = bias.select_offers(fold, prefix, calib, val, cq, vq,
                                               observed, censored, elapsed, curves, excess)
            truth = read_cache(PREFIX, "val", fold, ["pkg_no", bias.TARGET])
            assert truth["pkg_no"].equals(val["pkg_no"])
            groups, target = as_numpy(val, bias.CARRIER), as_numpy(truth, bias.TARGET)
            assert np.isfinite(target).all()
            for mode, quote in quotes.items():
                assert np.isfinite(quote).all() and (quote > 0).all()
                scores[prefix, mode].append(km.compute_f4_score(groups, target, quote)["A"])
    print("\nValidation A (equal fold weight; lower is better).")
    bias.print_table(("NN in blend", "Calibration", "Fold 1 A", "Fold 2 A", "Mean A",
                      "Δ vs 79.977348", "Δ vs 79.983725"), (
        (prefix, mode, *(f"{x:.6f}" for x in values), f"{np.mean(values):.6f}",
         *(f"{np.mean(values) - ref:+.6f}" for ref in BENCHMARKS.values()))
        for (prefix, mode), values in scores.items()
    ))
    for label, value in BENCHMARKS.items():
        print(f"Historical {label} / {BIAS}: {value:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("smoke", "train", "eval"))
    parser.add_argument("--compare-v052", action="store_true", help="also score the v052 NN in eval")
    args = parser.parse_args()
    if args.compare_v052 and args.stage != "eval":
        parser.error("--compare-v052 requires --stage eval")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
        sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
    started = perf_counter()
    if args.stage == "smoke":
        blocker = BlockTorch()
        assert not any(name.split(".")[0] == "torch" for name in sys.modules)
        sys.meta_path.insert(0, blocker)
        try:
            with TemporaryDirectory(prefix="lgb-v06-smoke-") as tmp:
                train(Path(tmp), smoke=True)
        finally:
            sys.meta_path.remove(blocker)
        assert not blocker.attempted, blocker.attempted
        assert not any(name.split(".")[0] == "torch" for name in sys.modules)
        print(f"Smoke PASS: no torch import attempts; temporary caches removed; {perf_counter()-started:.2f}s.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    name = "v06_lgb_train_summary.txt" if args.stage == "train" else "v06_lgb_summary.txt"
    with TemporaryDirectory(dir=OUTPUT_DIR, prefix=".lgb-v06-") as tmp:
        scratch = Path(tmp)
        with (scratch / name).open("w", encoding="utf-8") as report, redirect_stdout(Tee(sys.stdout, report)):
            if args.stage == "train":
                train(scratch, smoke=False)
            else:
                evaluate(args.compare_v052)
            print(f"{args.stage} finished in {perf_counter()-started:.2f}s.")
        if args.stage == "train":
            for part in PARTS:
                cache_path(PREFIX, part, scratch).replace(cache_path(PREFIX, part))
        (scratch / name).replace(OUTPUT_DIR / name)


if __name__ == "__main__":
    main()

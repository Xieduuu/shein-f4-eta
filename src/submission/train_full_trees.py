"""训练正式提交使用的 LightGBM 和 CatBoost 八档分位数。"""

import argparse
import gc
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pyarrow as pa

from src.models import lgb_baseline as base
from src.models import lgb_quantile as legacy
from src.models import lgb_quantile_v06 as lgb_v06
from src.submission import (
    MODELS, QUANTILES, add_stage_args, feature_triplet, prediction_path,
    publish_prediction, read_inference, read_prediction, read_train, report_calib,
)


def make_tree_features(kind, train, inference):
    tables = feature_triplet(train, inference)
    if kind == "lgb":
        features, elapsed, y = lgb_v06.make_features(tables, smoke=False)
        return features[0], features[1], elapsed[1], y

    from src.features.dynamic_features import build_route_only_features

    dictionaries = base.fit_categories(train)
    train_x, train_elapsed = base.build_features(train, dictionaries)
    infer_x, elapsed = base.build_features(inference, dictionaries)
    y = base.remaining_target(train, train_elapsed)
    train_route, infer_route, _ = build_route_only_features(
        None, argparse.Namespace(number="正式"), *tables, y,
    )
    train_x, infer_x = (
        pa.Table.from_arrays([*static.columns, *route.columns],
                             names=[*static.column_names, *route.column_names])
        for static, route in ((train_x, train_route), (infer_x, infer_route))
    )
    if train_x.num_columns != 41 or not train_x.schema.equals(infer_x.schema):
        raise ValueError("CatBoost 41 列特征结构不匹配")
    return train_x, infer_x, elapsed, y


def fit_lgb(train, inference, elapsed, y, n_jobs):
    params = {
        **base.baseline_params(), "objective": "quantile", "metric": "quantile",
        "min_child_samples": 300, "cat_smooth": 20.0, "num_threads": n_jobs,
    }
    data = base.lgb.Dataset(train, label=y, params=params, feature_name=train.column_names,
                            categorical_feature=list(base.CAT_FEATURES))
    predictions = np.empty((len(inference), len(QUANTILES)), dtype=np.float32)
    for index, alpha in enumerate(QUANTILES):
        started = perf_counter()
        model = base.lgb.train({**params, "alpha": alpha}, data,
                               num_boost_round=legacy.Q_ROUNDS)
        for offset in range(0, len(inference), 131072):
            batch = inference.slice(offset, 131072)
            rows = slice(offset, offset + len(batch))
            remaining = model.predict(batch, num_threads=n_jobs)
            predictions[rows, index] = np.maximum(remaining, 1.0) + elapsed[rows]
        print(f"LightGBM alpha={alpha:.2f}，{model.current_iteration()} 轮，"
              f"耗时 {perf_counter() - started:.1f} 秒", flush=True)
    lgb_v06.strict_quantiles(predictions)
    return predictions


def fit_cb(train, inference, elapsed, y, n_jobs):
    from src.models import cb_quantile_v04 as cb

    predictions = np.empty((len(inference), len(QUANTILES)), dtype=np.float32)
    with patch.object(cb, "THREADS", n_jobs):
        pool = cb.make_pool(train, y)
        model = cb.CatBoostRegressor(
            loss_function="MultiQuantile:alpha=" + ",".join(map(str, QUANTILES)),
            iterations=1500, learning_rate=.06, depth=6, l2_leaf_reg=6.,
            border_count=128, random_seed=42, task_type="CPU", max_ctr_complexity=2,
            bootstrap_type="Bernoulli", subsample=.8, rsm=.8, one_hot_max_size=16,
            thread_count=n_jobs, allow_writing_files=False,
        )
        model.fit(pool, verbose=25, log_cout=sys.stdout, log_cerr=sys.stderr)
        del pool
        for offset in range(0, len(inference), cb.BATCH_SIZE):
            batch = inference.slice(offset, cb.BATCH_SIZE)
            rows = slice(offset, offset + len(batch))
            remaining = model.predict(cb.make_pool(batch), thread_count=n_jobs)
            predictions[rows] = np.maximum(remaining, 1.) + elapsed[rows, None]
    return cb.enforce_monotonic(predictions)


def run_stage(kind, stage, args):
    start = perf_counter()
    model = MODELS[0 if kind == "lgb" else 1]
    path = prediction_path(model, stage)
    inference = read_inference(stage, base.SOURCE_FEATURES)
    if path.exists() and not args.overwrite:
        read_prediction(path, inference["pkg_no"])
        print(f"{model}/{stage} 跳过已有的 {len(inference):,} 行，"
              f"核对耗时 {perf_counter() - start:.1f} 秒")
    else:
        train = read_train(stage, base.SOURCE_FEATURES)
        print(f"{model}/{stage} 有效训练 {len(train):,} 行，推理 {len(inference):,} 行",
              flush=True)
        ids = inference["pkg_no"]
        train_x, infer_x, elapsed, y = make_tree_features(kind, train, inference)
        del train, inference
        if not np.isfinite(y).all() or not np.isfinite(elapsed).all():
            raise ValueError("树模型目标或已流入时长存在非有限值")
        trainer = fit_lgb if kind == "lgb" else fit_cb
        prediction = trainer(train_x, infer_x, elapsed, y, args.n_jobs)
        del train_x, infer_x, elapsed, y
        publish_prediction(path, ids, prediction)
        print(f"{path} 已写入，{len(ids):,} 行，单调性通过，耗时 {perf_counter()-start:.1f} 秒")
    report_calib(model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_stage_args(parser)
    parser.add_argument("--model", choices=("lgb", "cb", "all"), default="all")
    parser.add_argument("--n-jobs", type=int, default=32)
    args = parser.parse_args()
    if args.n_jobs < 1:
        parser.error("--n-jobs 必须是正整数")
    for stage in (("calib", "test") if args.stage == "all" else (args.stage,)):
        for kind in (("lgb", "cb") if args.model == "all" else (args.model,)):
            run_stage(kind, stage, args)
            gc.collect()


if __name__ == "__main__":
    main()

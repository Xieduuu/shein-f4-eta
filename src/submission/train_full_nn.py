"""训练正式提交使用的 46 列尾部加权双种子神经网络。"""

import argparse
import gc
import sys
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pyarrow as pa
import torch

from src.models import nn_quantile_v05 as nn
from src.submission import (
    MODELS, QUANTILES, add_stage_args, column, feature_triplet, prediction_path,
    publish_prediction, read_inference, read_prediction, read_train, report_calib,
)

LOSS_WEIGHTS = "0.6,0.7,0.8,1.0,1.5,2.2,3.5,4.5"
EPOCHS = 30
BATCH_SIZE = 4096
MODEL = MODELS[2]


def make_nn_features(train, inference, device):
    tables = feature_triplet(train, inference)
    bases, elapsed = zip(*(nn.base_features(table) for table in tables))
    y = (column(train, nn.TARGET) - elapsed[0]).astype(np.float32)
    blocks = nn.payment_day_blocks(train, smoke=False)
    routes = nn.build_route_only_features(tables, y, blocks)
    pti = nn.build_pti_features(tables, elapsed, blocks)
    extended = tuple(pa.table({**dict(zip(route.column_names, route.columns)), **extra})
                     for route, extra in zip(routes, pti))
    augmented = tuple(nn.add_v06_categories(table, base) for table, base in zip(tables, bases))
    features, sizes, numeric_count = nn.prepare_features(
        augmented[:2], bases[:2], extended[:2],
        nn.CAT_FEATURES + nn.V06_CAT_FEATURES, device,
    )
    if len(sizes) + numeric_count != 46:
        raise ValueError("NN 46 列特征结构不匹配")
    return features, sizes, numeric_count, elapsed[1], y


def fit_seed(features, y, sizes, numeric_count, seed, device, loss_weights):
    # 沿用原网络、初始化、优化器和 EMA。固定跑完原配置的 30 轮后取 EMA。
    torch.manual_seed(seed)
    mask_count = features[0][1].shape[1] - numeric_count
    model = nn.QuantileNetwork(sizes, numeric_count, mask_count).to(device)
    gaps = np.maximum(np.diff(np.quantile(y, QUANTILES) * .5, prepend=1.), .05)
    with torch.no_grad():
        bias = torch.as_tensor(gaps, device=device, dtype=torch.float32)
        model.head.bias.copy_(bias + torch.log(-torch.expm1(-bias)))
    ema = deepcopy(model).requires_grad_(False)
    parameters = list(model.parameters())
    ema_parameters = list(ema.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    train_y = torch.from_numpy(y).to(device)
    weights = torch.tensor(loss_weights, dtype=torch.float32, device=device)
    for epoch in range(1, EPOCHS + 1):
        start = perf_counter()
        model.train()
        order = torch.randperm(len(y), device=device)
        epoch_loss = torch.zeros((), device=device)
        for batch in order.split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred = model(*(x[batch] for x in features[0]))
            loss = model.pinball(pred, train_y[batch], weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 2.)
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema_parameters, parameters, 1 - .995)
                epoch_loss += loss.detach() * len(batch)
        scheduler.step()
        mean_loss = epoch_loss.item() / len(y)
        if not np.isfinite(mean_loss):
            raise ValueError(f"种子 {seed} 第 {epoch} 轮训练损失非有限")
        print(f"种子 {seed} 第 {epoch:02d}/{EPOCHS} 轮，加权训练损失 {mean_loss:.6f}，"
              f"耗时 {perf_counter()-start:.1f} 秒", flush=True)
    return nn.infer(ema, features[1], BATCH_SIZE, device)


def run_stage(stage, args, device):
    start = perf_counter()
    path = prediction_path(MODEL, stage)
    inference = read_inference(stage, nn.SOURCE)
    if path.exists() and not args.overwrite:
        read_prediction(path, inference["pkg_no"])
        print(f"{MODEL}/{stage} 跳过已有的 {len(inference):,} 行，"
              f"单调性通过，核对耗时 {perf_counter()-start:.1f} 秒")
    else:
        train = read_train(stage, nn.SOURCE)
        print(f"{MODEL}/{stage} 有效训练 {len(train):,} 行，推理 {len(inference):,} 行，"
              f"种子 {args.seeds}，无时间衰减", flush=True)
        ids = inference["pkg_no"]
        features, sizes, numeric_count, elapsed, y = make_nn_features(train, inference, device)
        del train, inference
        if not np.isfinite(y).all() or not np.isfinite(elapsed).all():
            raise ValueError("NN 目标或已流入时长存在非有限值")
        total = np.zeros((len(ids), len(QUANTILES)), dtype=np.float64)
        with patch.object(nn, "QUANTILES", QUANTILES):
            for seed in args.seeds:
                total += fit_seed(features, y, sizes, numeric_count, seed, device, args.loss_weights)
        prediction = (total / len(args.seeds)).astype(np.float32)
        prediction += elapsed[:, None]
        nn.enforce_monotonic(prediction)
        publish_prediction(path, ids, prediction)
        print(f"{path} 已写入，{len(ids):,} 行，严格单调性通过，耗时 {perf_counter()-start:.1f} 秒")
    report_calib(MODEL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_stage_args(parser)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--feature-set", choices=("v06",), default="v06")
    parser.add_argument("--seeds", default="42,2026")
    parser.add_argument("--loss-weights", type=nn.parse_loss_weights, default=LOSS_WEIGHTS)
    args = parser.parse_args()
    try:
        args.seeds = tuple(map(int, args.seeds.split(",")))
    except ValueError:
        parser.error("--seeds 须为逗号分隔的整数")
    if len(args.seeds) != 2 or len(set(args.seeds)) != 2:
        parser.error("--seeds 须提供两个不同的随机种子")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 不可用，请检查 PyTorch 环境和设备")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    for stage in (("calib", "test") if args.stage == "all" else (args.stage,)):
        run_stage(stage, args, device)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

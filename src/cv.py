"""用支付时间划窗，并按切分时刻限制训练侧可用的签收标签。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RollingFold:
    number: int
    train_start: np.datetime64
    calib_start: np.datetime64
    calib_end: np.datetime64
    split_time: np.datetime64
    val_end: np.datetime64


def get_rolling_folds() -> tuple[RollingFold, RollingFold]:
    """验证窗口连续且互不重叠，每折验证 9 个完整支付日。"""
    date = np.datetime64
    return (
        RollingFold(1, date("2026-08-01"), date("2026-08-15"), date("2026-08-20"),
                    date("2026-09-03"), date("2026-09-12")),
        RollingFold(2, date("2026-08-01"), date("2026-08-22"), date("2026-08-29"),
                    date("2026-09-12"), date("2026-09-21")),
    )


def get_split_indices(
    pay_time: np.ndarray, sign_time: np.ndarray, fold: RollingFold,
) -> dict[str, np.ndarray]:
    """输入同一行序的两列时间戳，返回 train、calib、val 的原始行索引。"""
    pay_time, sign_time = np.asarray(pay_time), np.asarray(sign_time)
    if pay_time.ndim != 1 or pay_time.shape != sign_time.shape:
        raise ValueError("pay_time 和 sign_time 必须是一维数组且行数相同")

    label_known = sign_time < fold.split_time
    train = (pay_time >= fold.train_start) & (pay_time < fold.calib_start) & label_known
    calib = (pay_time >= fold.calib_start) & (pay_time < fold.calib_end) & label_known
    # 验证标签完整保留，避免把切分日以后签收的慢件过滤掉。
    val = (pay_time >= fold.split_time) & (pay_time < fold.val_end)

    assert not np.any((train & calib) | (train & val) | (calib & val)), "折内有重叠行"
    for name, mask in (("train", train), ("calib", calib)):
        assert np.any(mask), f"Fold {fold.number} {name} 为空"
        assert sign_time[mask].max() < fold.split_time, f"Fold {fold.number} {name} 存在未知标签"
    assert np.any(val), f"Fold {fold.number} val 为空"

    return {"train": np.flatnonzero(train), "calib": np.flatnonzero(calib),
            "val": np.flatnonzero(val)}

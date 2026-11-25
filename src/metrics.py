"""F4 评分指标、8 服务商诊断与提交格式校验模块。

评分计算公式与官方 tools/score.py 保持逐行等价：
- ME         = |mean(T) - mean(y)|
- pen_ontime = 5 * sum_g max(0, (0.90 - r_g) * 100)
- pen_severe = 5 * sum_g max(0, (s_g - 0.03) * 100)
- B（标准版）= ME + pen_ontime
- A（严格版）= ME + pen_ontime + pen_severe（正式排序依据）
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def compute_f4_score(
    g: Sequence | np.ndarray | pd.Series,
    y: Sequence | np.ndarray | pd.Series,
    T: Sequence | np.ndarray | pd.Series,
) -> dict[str, float]:
    """按赛题第四节与官方 score.py 计算标准版（B）和严格版（A）指标。"""
    df = pd.DataFrame(
        {
            "g": np.asarray(g),
            "y": np.asarray(y, dtype=np.float64),
            "T": np.asarray(T, dtype=np.float64),
        }
    )
    me = float(abs(df["T"].mean() - df["y"].mean()))
    r = (df["y"] <= df["T"]).groupby(df["g"]).mean()
    s = ((df["y"] - df["T"]) > 24.0).groupby(df["g"]).mean()
    pen_on = float(5.0 * np.maximum(0.0, (0.90 - r) * 100.0).sum())
    pen_sev = float(5.0 * np.maximum(0.0, (s - 0.03) * 100.0).sum())
    return {
        "ME": me,
        "pen_ontime": pen_on,
        "pen_severe": pen_sev,
        "B": me + pen_on,
        "A": me + pen_on + pen_sev,
        "mean_y": float(df["y"].mean()),
        "mean_T": float(df["T"].mean()),
    }


def per_lsp_diagnostics(
    g: Sequence | np.ndarray | pd.Series,
    y: Sequence | np.ndarray | pd.Series,
    T: Sequence | np.ndarray | pd.Series,
) -> pd.DataFrame:
    """输出每个物流服务商的详细达标与罚分诊断表。"""
    df = pd.DataFrame(
        {
            "g": np.asarray(g),
            "y": np.asarray(y, dtype=np.float64),
            "T": np.asarray(T, dtype=np.float64),
        }
    )
    df["ontime"] = (df["y"] <= df["T"]).astype(np.float64)
    df["severe"] = ((df["y"] - df["T"]) > 24.0).astype(np.float64)

    summary = (
        df.groupby("g", sort=True)
        .agg(
            count=("y", "size"),
            mean_y=("y", "mean"),
            mean_T=("T", "mean"),
            ontime_rate=("ontime", "mean"),
            severe_rate=("severe", "mean"),
        )
        .reset_index()
        .rename(columns={"g": "lgs_company_nm"})
    )
    summary["mean_diff"] = summary["mean_T"] - summary["mean_y"]
    summary["pen_ontime"] = 5.0 * np.maximum(0.0, (0.90 - summary["ontime_rate"]) * 100.0)
    summary["pen_severe"] = 5.0 * np.maximum(0.0, (summary["severe_rate"] - 0.03) * 100.0)
    return summary


def validate_submission_df(
    sub_df: pd.DataFrame,
    expected_pkg_nos: Sequence | np.ndarray | pd.Series,
) -> list[str]:
    """按官方 score.py 口径校验提交表格式，返回错误列表（空列表表示通过）。"""
    errs: list[str] = []
    if list(sub_df.columns) != ["pkg_no", "pred_hours"]:
        errs.append(f"列名须为 ['pkg_no', 'pred_hours']，当前为 {list(sub_df.columns)}")
        return errs
    if sub_df["pkg_no"].duplicated().any():
        errs.append("pkg_no 存在重复")
    if set(sub_df["pkg_no"]) != set(expected_pkg_nos):
        errs.append("pkg_no 集合与目标测试集不一致（缺少或多出）")
    vals = pd.to_numeric(sub_df["pred_hours"], errors="coerce")
    if not (np.isfinite(vals) & (vals > 0)).all():
        errs.append("pred_hours 必须全部为有限正数")
    return errs


def _self_check() -> None:
    """验证路径配置与指标函数是否正常运行。"""
    from configs.paths import TEST_PARQUET, TRAIN_PARQUET

    print("=== F4 环境与路径自检 ===")
    print(f"TRAIN_PARQUET: {TRAIN_PARQUET} (存在={TRAIN_PARQUET.exists()})")
    print(f"TEST_PARQUET : {TEST_PARQUET} (存在={TEST_PARQUET.exists()})")

    # 构造合成样例核验公式
    res = compute_f4_score(
        g=["LSP_A", "LSP_A", "LSP_B", "LSP_B"],
        y=[100.0, 120.0, 150.0, 200.0],
        T=[110.0, 110.0, 160.0, 160.0],
    )
    print("合成样例指标核验:", {k: round(v, 4) for k, v in res.items()})


if __name__ == "__main__":
    _self_check()

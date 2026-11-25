"""项目统一路径配置模块。

所有代码统一从本模块读取路径，禁止在脚本中硬编码个人电脑的绝对路径。
如需将数据放到其他磁盘或服务器目录，可通过环境变量覆盖：
- F4_PARQUET_DIR: Parquet 数据目录（默认 <项目根>/F4/data）
- F4_RAW_DIR:     官方原始资料包目录（默认 <项目根>/F4/F4_包裹何时到_资料包）
- F4_OUTPUT_DIR:  模型产物与提交结果输出目录（默认 <项目根>/outputs）
"""

from __future__ import annotations

import os
from pathlib import Path

# 自动定位项目根目录（configs/paths.py 的上一级目录）
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

F4_DIR: Path = PROJECT_ROOT / "F4"
PARQUET_DIR: Path = Path(os.environ.get("F4_PARQUET_DIR", F4_DIR / "data"))
RAW_PACK_DIR: Path = Path(
    os.environ.get("F4_RAW_DIR", F4_DIR / "F4_包裹何时到_资料包")
)
OUTPUT_DIR: Path = Path(os.environ.get("F4_OUTPUT_DIR", PROJECT_ROOT / "outputs"))

# 原始 CSV 与官方评分脚本
RAW_TRAIN_CSV: Path = RAW_PACK_DIR / "data" / "train_202608_0920.csv"
RAW_TEST_CSV: Path = RAW_PACK_DIR / "data" / "test_202609.csv"
OFFICIAL_SCORE_PY: Path = RAW_PACK_DIR / "tools" / "score.py"

# 标准化 Parquet 文件
TRAIN_PARQUET: Path = PARQUET_DIR / "train_202608_0920.parquet"
TEST_PARQUET: Path = PARQUET_DIR / "test_202609.parquet"

# 子输出目录（按需自动创建）
MODEL_DIR: Path = OUTPUT_DIR / "models"
OOF_DIR: Path = OUTPUT_DIR / "oof"
SUBMISSION_DIR: Path = OUTPUT_DIR / "submissions"


def ensure_output_dirs() -> None:
    """确保本地输出目录存在。"""
    for directory in (OUTPUT_DIR, MODEL_DIR, OOF_DIR, SUBMISSION_DIR):
        directory.mkdir(parents=True, exist_ok=True)

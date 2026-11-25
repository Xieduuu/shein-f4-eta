"""将官方原始 CSV 转换为标准 Zstandard Parquet 文件（与 F4/data/README.md 口径一致）。

运行方式（在项目根目录执行）：
    python scripts/convert_csv_to_parquet.py
    python scripts/convert_csv_to_parquet.py --force   # 强制重新生成已有 Parquet
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

# 允许直接以脚本方式运行
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import (
    PARQUET_DIR,
    RAW_TEST_CSV,
    RAW_TRAIN_CSV,
    TEST_PARQUET,
    TRAIN_PARQUET,
)

# 数值列定义（其余除时间列外均按字符串读取）
INT_COLS = {"pkg_goods_cnt"}
FLOAT_COLS = {"weight", "y_total_hours"}
# 已知基础时间列；训练集第 24~66 列全部为环节时间戳
BASE_TIME_COLS = {"pay_time", "issue_time"}


def build_column_types(csv_path: Path, is_train: bool) -> dict[str, pa.DataType]:
    """根据表头构造与 F4/data/README.md 一致的 PyArrow 字段类型映射。"""
    with csv_path.open("r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")

    col_types: dict[str, pa.DataType] = {}
    for idx, col in enumerate(header):
        if col in INT_COLS:
            col_types[col] = pa.int64()
        elif col in FLOAT_COLS:
            col_types[col] = pa.float64()
        elif col in BASE_TIME_COLS or (is_train and 23 <= idx <= 65):
            col_types[col] = pa.timestamp("ms")
        else:
            col_types[col] = pa.string()
    return col_types


def convert_one(csv_path: Path, parquet_path: Path, is_train: bool, force: bool) -> None:
    """流式分批读取 CSV 并写入 Zstandard 压缩 Parquet。"""
    if parquet_path.exists() and not force:
        meta = pq.read_metadata(parquet_path)
        print(
            f"[跳过] 已存在 {parquet_path} "
            f"({meta.num_rows:,} 行 × {meta.num_columns} 列，如需重跑请加 --force)"
        )
        return

    if not csv_path.exists():
        raise FileNotFoundError(
            f"未找到原始 CSV：{csv_path}\n"
            "请先将官方赛题资料包放置到 F4/F4_包裹何时到_资料包/ 目录下。"
        )

    t0 = time.time()
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    col_types = build_column_types(csv_path, is_train=is_train)

    read_opts = pacsv.ReadOptions(block_size=64 * 1024 * 1024, use_threads=True)
    convert_opts = pacsv.ConvertOptions(
        column_types=col_types,
        strings_can_be_null=True,
        null_values=[""],
        timestamp_parsers=["%Y-%m-%d %H:%M:%S"],
    )

    reader = pacsv.open_csv(csv_path, read_options=read_opts, convert_options=convert_opts)
    total_rows = 0
    writer: pq.ParquetWriter | None = None
    try:
        for batch in reader:
            if writer is None:
                writer = pq.ParquetWriter(
                    parquet_path,
                    batch.schema,
                    compression="zstd",
                )
            writer.write_batch(batch)
            total_rows += batch.num_rows
    finally:
        if writer is not None:
            writer.close()

    size_mb = parquet_path.stat().st_size / (1024 * 1024)
    print(
        f"[完成] {csv_path.name} -> {parquet_path.name} | "
        f"{total_rows:,} 行 × {len(col_types)} 列 | {size_mb:.1f} MB | 用时 {time.time() - t0:.1f}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="将 F4 原始 CSV 转换为 Parquet")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的 Parquet 文件")
    args = parser.parse_args()

    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    convert_one(RAW_TEST_CSV, TEST_PARQUET, is_train=False, force=args.force)
    convert_one(RAW_TRAIN_CSV, TRAIN_PARQUET, is_train=True, force=args.force)


if __name__ == "__main__":
    main()

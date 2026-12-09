"""正式提交的输入、切分与预测文件约定。"""

from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from configs.paths import OUTPUT_DIR, TEST_PARQUET, TRAIN_PARQUET

START = datetime(2026, 8, 1)
CALIB_START = datetime(2026, 9, 12)
TEST_START = datetime(2026, 9, 21)
TEST_END = datetime(2026, 9, 30)
ROWS = {"calib": 904_093, "test": 911_415}
TRAIN_ROWS = 5_267_074
PRED_DIR = OUTPUT_DIR / "final_preds"
MODELS = ("lgb_v06", "cb_v04", "nn_v06")
QUANTILES = (.15, .35, .50, .75, .88, .93, .97, .99)
Q_COLUMNS = tuple(f"q{round(level * 100):02d}" for level in QUANTILES)
TARGET = "y_total_hours"
CARRIER = "lgs_company_nm"
HOUR = np.timedelta64(1, "h")


def column(table, name):
    return table[name].to_numpy(zero_copy_only=False)


def window(start, end):
    pay = ds.field("pay_time")
    return (pay >= start) & (pay < end)


def validate_schema(schema, columns):
    expected = {
        "pay_time": pa.timestamp("ms"), "issue_time": pa.timestamp("ms"),
        "sign_time": pa.timestamp("ms"), "pkg_goods_cnt": pa.int64(),
        "weight": pa.float64(),
    }
    for name in columns:
        wanted = expected.get(name, pa.string())
        if name not in schema.names or schema.field(name).type != wanted:
            raise ValueError(f"输入字段 {name} 缺失或类型不是 {wanted}，实际结构为 {schema}")


def validate_ids(table, expected, label):
    ids = table["pkg_no"]
    if len(ids) != expected or ids.null_count or pc.count_distinct(ids).as_py() != expected:
        raise ValueError(f"{label} 主键空值、重复或行数异常，期望 {expected:,}，实际 {len(ids):,}")
    if pc.any(pc.equal(ids, "")).as_py():
        raise ValueError(f"{label} 存在空字符串主键")


def read_inference(stage, columns, *, labels=False):
    columns = list(dict.fromkeys(("pkg_no", "pay_time", *columns)))
    if stage == "calib":
        if labels:
            columns.append("sign_time")
        data = ds.dataset(TRAIN_PARQUET, format="parquet")
        validate_schema(data.schema, columns)
        table = data.to_table(columns=columns, filter=window(CALIB_START, TEST_START),
                              use_threads=False)
    else:
        if labels:
            raise ValueError("正式测试阶段只读取流入时可见字段")
        with pq.ParquetFile(TEST_PARQUET) as data:
            validate_schema(data.schema_arrow, columns)
            table = data.read(columns=columns, use_threads=False)
        pay = column(table, "pay_time")
        if np.isnat(pay).any() or np.any((pay < np.datetime64(TEST_START)) |
                                         (pay >= np.datetime64(TEST_END))):
            raise ValueError("正式测试集包含支付时间窗以外的记录")
    validate_ids(table, ROWS[stage], stage)
    return table


def read_train(stage, source, *, data=None, limit=None):
    data = ds.dataset(TRAIN_PARQUET, format="parquet") if data is None else data
    fields = [*source, "sign_time"]
    validate_schema(data.schema, fields)
    if limit is None and data.count_rows() != TRAIN_ROWS:
        raise ValueError(f"训练 Parquet 应为 {TRAIN_ROWS:,} 行")
    end = CALIB_START if stage == "calib" else TEST_START
    scan = data.scanner(columns=fields, filter=window(START, end), use_threads=False)
    table = scan.to_table() if limit is None else scan.head(limit)
    target = hours(table, "sign_time")
    keep = np.isfinite(target) & (target > 0)
    if not keep.all():
        table, target = table.filter(pa.array(keep)), target[keep]
    if not len(table):
        raise ValueError("训练窗口没有有效正目标样本")
    return table.drop_columns(["sign_time"]).append_column(TARGET, pa.array(target))


def hours(table, later):
    return (column(table, later) - column(table, "pay_time")) / HOUR


def observed(table):
    y = hours(table, "sign_time")
    if not np.isfinite(y).all() or np.any(y <= 0):
        raise ValueError("校准集必须全量具备有效的最终签收真值")
    return y


def feature_triplet(train, inference):
    # 复用冠军的训练、校准、验证接口，第三部分使用同类型空表。
    return train, inference, inference.slice(0, 0)


def pinball(prediction, y):
    levels = np.array(QUANTILES)
    error = y[:, None] - prediction
    return np.maximum(levels * error, (levels - 1) * error).mean(axis=0)


def validate_quantiles(matrix, size, label):
    if (matrix.shape != (size, len(Q_COLUMNS)) or not np.isfinite(matrix).all()
            or np.any(matrix <= 0) or np.any(np.diff(matrix, axis=1) < 0)):
        raise ValueError(f"{label} 分位数形状、有限性、正值或单调性核验失败")


def prediction_path(model, stage):
    return PRED_DIR / f"{model}_{stage}.parquet"


def read_prediction(path, ids):
    table = pq.read_table(path, use_threads=False)
    if table.column_names != ["pkg_no", *Q_COLUMNS]:
        raise ValueError(f"{path} 分位数列名或顺序不符")
    if not table["pkg_no"].equals(ids):
        raise ValueError(f"{path} 件数或 pkg_no 行序与原始数据不符")
    matrix = np.column_stack([column(table, name) for name in Q_COLUMNS])
    validate_quantiles(matrix, len(ids), path)
    return matrix


def publish_prediction(path, ids, matrix):
    validate_quantiles(matrix, len(ids), path)
    table = pa.table({"pkg_no": ids, **dict(zip(Q_COLUMNS, matrix.T))})
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prediction-", dir=path.parent) as scratch:
        temporary = Path(scratch) / path.name
        pq.write_table(table, temporary, compression="zstd")
        temporary.replace(path)


def report_calib(model):
    path = prediction_path(model, "calib")
    if not path.exists():
        print(f"{model} 尚无阶段 A 预测，运行 --stage calib 后可报告校准 Pinball Loss。")
        return
    table = read_inference("calib", (), labels=True)
    prediction = read_prediction(path, table["pkg_no"])
    losses = pinball(prediction, observed(table))
    per_level = " ".join(f"{name}={loss:.6f}" for name, loss in zip(Q_COLUMNS, losses))
    print(f"{model} 阶段 A 校准 Pinball Loss（{len(table):,} 件）"
          f" {per_level} mean={losses.mean():.6f}", flush=True)


def add_stage_args(parser):
    parser.add_argument("--stage", choices=("calib", "test", "all"), default="all")
    parser.add_argument("--overwrite", action="store_true", help="重训并覆盖已有预测")

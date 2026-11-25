"""只读扫描 F4 Parquet，在终端和 outputs/eda_summary.txt 输出全量 EDA。"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

# 支持从项目根目录运行 python scripts/eda_overview.py。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.paths import OUTPUT_DIR, TEST_PARQUET, TRAIN_PARQUET

NUMERIC_FEATURES = {"pkg_goods_cnt", "weight"}
CARRIER = "lgs_company_nm"
TARGET = "y_total_hours"
ONE_HOUR = np.timedelta64(1, "h")
GIB = 1024**3
PACKAGES = (
    "numpy", "pandas", "pyarrow", "scipy", "scikit-learn",
    "lightgbm", "catboost", "xgboost", "torch",
)


class Report:
    """同一份文本同时写到终端与报告文件。"""

    def __init__(self, file):
        self.file = file

    def line(self, text=""):
        print(text, flush=True)
        print(text, file=self.file, flush=True)

    def section(self, title):
        self.line()
        self.line(f"## {title}")
        self.line()

    def table(self, headers, rows):
        self.line("| " + " | ".join(headers) + " |")
        self.line("| " + " | ".join("---" for _ in headers) + " |")
        for row in rows:
            self.line("| " + " | ".join(str(cell) for cell in row) + " |")


def count(value):
    return f"{value:,}"


def decimal(value):
    return "—" if np.isnan(value) else f"{value:.4f}"


def percent(numerator, denominator):
    return decimal(100.0 * numerator / denominator) if denominator else "—"


def timestamp(value):
    return "—" if np.isnat(value) else str(value).replace("T", " ")


def gibibytes(value):
    return f"{value / GIB:.3f} GiB" if value is not None else "无法读取"


def windows_memory():
    """psutil 缺失时使用 Windows 的系统内存接口。"""
    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_uint32),
            ("memory_load", ctypes.c_uint32),
            ("total_physical", ctypes.c_uint64),
            ("available_physical", ctypes.c_uint64),
            ("total_pagefile", ctypes.c_uint64),
            ("available_pagefile", ctypes.c_uint64),
            ("total_virtual", ctypes.c_uint64),
            ("available_virtual", ctypes.c_uint64),
            ("available_extended_virtual", ctypes.c_uint64),
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return status.total_physical, status.available_physical
    return None, None


def system_memory():
    try:
        import psutil
    except ImportError:
        if sys.platform == "win32":
            return windows_memory()
        if sys.platform.startswith("linux"):
            # Linux 的 MemAvailable 包含可快速回收的缓存。
            try:
                with open("/proc/meminfo", encoding="ascii") as source:
                    values = {}
                    for line in source:
                        key, _, value = line.partition(":")
                        if key in {"MemTotal", "MemAvailable"}:
                            values[key] = int(value.split()[0]) * 1024
                    return values.get("MemTotal"), values.get("MemAvailable")
            except OSError:
                pass
        return None, None

    memory = psutil.virtual_memory()
    return memory.total, memory.available


def peak_resident_memory():
    if sys.platform == "win32":
        try:
            import psutil
        except ImportError:
            return None
        return psutil.Process().memory_info().peak_wset

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def environment(report):
    report.section("1. 环境与硬件体检")
    total, available = system_memory()
    report.line(f"- Python {sys.version.split()[0]}，解释器：{sys.executable}")
    report.line(f"- CPU 逻辑核心数：{os.cpu_count()}")
    report.line(f"- 系统内存：总计 {gibibytes(total)}，启动时可用 {gibibytes(available)}。")
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "未安装"
    report.line()
    report.table(("库", "版本"), versions.items())
    report.line()
    if versions["torch"] != "未安装":
        try:
            import torch

            cuda_available = torch.cuda.is_available()
            report.line(f"- torch.cuda.is_available()：{cuda_available}")
            report.line(f"- PyTorch 编译时 CUDA 版本：{torch.version.cuda or '无'}")
            if cuda_available:
                for index in range(torch.cuda.device_count()):
                    report.line(f"- PyTorch GPU {index}：{torch.cuda.get_device_name(index)}")
        except (ImportError, OSError, RuntimeError) as error:
            report.line(f"- PyTorch CUDA 检测失败：{type(error).__name__}: {error}")
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            result = subprocess.run(
                [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
                check=True, capture_output=True, text=True, timeout=10,
            )
            for name in result.stdout.splitlines():
                report.line(f"- NVIDIA 驱动识别的 GPU：{name.strip()}")
        except (OSError, subprocess.SubprocessError) as error:
            report.line(f"- NVIDIA 驱动检测失败：{type(error).__name__}")


def read_column(parquet, name):
    """每次只解压所需列。字符串交给 Arrow 处理，避免生成逐行 Python 对象。"""
    return parquet.read(columns=[name], use_threads=False).column(name)


def read_array(parquet, name):
    return read_column(parquet, name).to_numpy(zero_copy_only=False)


def valid_numbers(values):
    return values[~np.isnan(values)]


def distribution(values, quantiles):
    """在线性插值下计算全量精确分位数，空组用 NaN 表示。"""
    if values.size == 0:
        return [np.nan] * len(quantiles)
    return np.quantile(values, quantiles, method="linear")


def sample_std(values):
    return values.std(ddof=1) if values.size > 1 else np.nan


def date_range(values):
    valid = values[~np.isnat(values)]
    return (timestamp(valid.min()), timestamp(valid.max())) if valid.size else ("—", "—")


def inspect_targets(report, train, test, train_pay, train_issue, train_sign, test_pay, test_issue, y):
    report.section("2. 基础规模、时间跨度与目标拆解")
    report.table(
        ("数据", "行数", "列数", "时间列", "最早", "最晚", "空值数"),
        [
            (split, count(file.metadata.num_rows), file.metadata.num_columns, column,
             *date_range(values), count(np.count_nonzero(np.isnat(values))))
            for split, file, times in (
                ("train", train, (("pay_time", train_pay), ("issue_time", train_issue),
                                  ("sign_time", train_sign))),
                ("test", test, (("pay_time", test_pay), ("issue_time", test_issue))),
            )
            for column, values in times
        ],
    )

    pay_to_issue = (train_issue - train_pay) / ONE_HOUR
    y_rem = y - pay_to_issue
    quantiles = [0, 0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.97, 0.99, 1]
    rows = []
    for name, values in ((TARGET, y), ("pay_to_issue", pay_to_issue), ("y_rem", y_rem)):
        valid = valid_numbers(values)
        negatives = np.count_nonzero(valid < 0)
        zeros = np.count_nonzero(valid == 0)
        mean = valid.mean() if valid.size else np.nan
        stats = [*distribution(valid, quantiles), mean, sample_std(valid)]
        rows.append((name, count(values.size - valid.size), count(negatives),
                     percent(negatives, values.size), count(zeros), *map(decimal, stats)))

    report.line()
    report.line("耗时单位为小时。负值占比以 train 全部行数为分母，分位数及均值和样本标准差使用非空值。")
    report.line()
    report.table(
        ("指标", "空值数", "<0 行数", "<0 %", "==0 行数", "min", "P01", "P10", "P25",
         "P50", "P75", "P90", "P95", "P97", "P99", "max", "mean", "std"),
        rows,
    )
    errors = valid_numbers(np.abs((train_sign - train_pay) / ONE_HOUR - y))
    max_error = f"{errors.max():.12g} 小时" if errors.size else "—"
    report.line()
    report.line(f"(sign_time - pay_time) 与 y_total_hours 对照 {count(errors.size)} 行，"
                f"最大绝对误差 {max_error}。")


def value_counts(column):
    return {item["values"]: item["counts"] for item in pc.value_counts(column).to_pylist()}


def inspect_carriers(report, train, test, y):
    report.section("3. 物流服务商画像")
    report.line("时效统计来自 train 的 y_total_hours，单位为小时。样本占比以各自数据集总行数为分母。")
    report.line()
    train_carrier = read_column(train, CARRIER)
    train_counts = value_counts(train_carrier)
    test_counts = value_counts(read_column(test, CARRIER))
    carriers = sorted(train_counts.keys() | test_counts.keys(),
                      key=lambda name: (-train_counts.get(name, 0), name is None, str(name)))
    rows = []
    for name in carriers:
        train_count = train_counts.get(name, 0)
        test_count = test_counts.get(name, 0)
        if name is None:
            mask = pc.is_null(train_carrier)
        else:
            mask = pc.fill_null(pc.equal(train_carrier, name), False)
        valid = valid_numbers(y[mask.to_numpy(zero_copy_only=False)])
        mean = valid.mean() if valid.size else np.nan
        p50, p90, p95, p97, p99 = distribution(valid, [0.50, 0.90, 0.95, 0.97, 0.99])
        stats = (mean, sample_std(valid), p50, p90, p95, p97, p99, p90 - mean, p97 - 24 - p90)
        rows.append((name if name is not None else "空值", count(train_count),
                     percent(train_count, train.metadata.num_rows), count(test_count),
                     percent(test_count, test.metadata.num_rows), *map(decimal, stats)))
    report.table(
        (CARRIER, "train 数", "train %", "test 数", "test %", "mean", "std", "P50",
         "P90", "P95", "P97", "P99", "P90 − mean", "P97 − 24 − P90"),
        rows,
    )


def inspect_pay_dates(report, train_pay, test_pay, train_sign, y):
    report.section("4. 支付日趋势与右删失检查")
    report.line("train 按支付日期，时效单位为小时。")
    report.line()
    dates, codes, sizes = np.unique(
        train_pay.astype("datetime64[D]"), return_inverse=True, return_counts=True,
    )
    # 按日期排序行号，再用每组的行数切片，避免逐日扫描整列。
    order = np.argsort(codes, kind="stable")
    groups = np.split(order, np.cumsum(sizes)[:-1])
    rows = []
    for day, indices in zip(dates, groups):
        valid = valid_numbers(y[indices])
        mean = valid.mean() if valid.size else np.nan
        stats = [mean, *distribution(valid, [0.50, 0.90, 0.97, 1.0])]
        _, last_sign = date_range(train_sign[indices])
        rows.append((timestamp(day), count(indices.size), *map(decimal, stats), last_sign))
    report.table(("pay_date", "train 单量", "mean", "P50", "P90", "P97", "max", "最晚 sign_time"),
                 rows)

    report.line()
    report.line("test 按支付日期。")
    report.line()
    dates, sizes = np.unique(test_pay.astype("datetime64[D]"), return_counts=True)
    report.table(("pay_date", "test 单量"),
                 ((timestamp(day), count(size)) for day, size in zip(dates, sizes)))

    report.line()
    report.line("train 超长包裹占比以全部 train 行为分母，使用严格大于阈值。"
                "每日最晚签收和尾部时效可用于检查截尾迹象，删失比例仍需未签收订单或纳入规则。")
    report.line()
    rows = []
    for days in (30, 45, 60):
        long_orders = np.count_nonzero(y > days * 24)
        rows.append((days, count(long_orders), percent(long_orders, y.size)))
    report.table(("超过天数", "train 单量", "train %"), rows)


def numeric_feature_stats(parquet, name):
    values = read_array(parquet, name)
    valid = valid_numbers(values)
    return (percent(values.size - valid.size, values.size),
            *map(decimal, distribution(valid, [0, 0.50, 0.99, 1])),
            percent(np.count_nonzero(valid <= 0), values.size))


def categorical_feature_stats(train, test, name):
    train_col = read_column(train, name)
    test_col = read_column(test, name)
    train_unique = pc.drop_null(pc.unique(train_col))
    test_counts = pc.value_counts(test_col)
    test_unique = test_counts.field("values")
    # 先计算测试编码频次，再把 OOV 编码对应的行数加总。
    unseen_mask = pc.and_(pc.is_valid(test_unique), pc.invert(pc.is_in(test_unique, value_set=train_unique)))
    unseen_counts = pc.filter(test_counts.field("counts"), unseen_mask)
    unseen_rows = pc.sum(unseen_counts).as_py() or 0
    return (count(len(train_unique)), count(len(test_unique) - test_unique.null_count),
            percent(train_col.null_count, len(train_col)), percent(test_col.null_count, len(test_col)),
            count(len(unseen_counts)), percent(unseen_rows, len(test_col)))


def inspect_features(report, train, test):
    report.section("5. 共有特征的缺失、分布和 OOV")
    feature_names = test.schema_arrow.names[1:21]
    report.line(f"按 test 第 2–21 列统计，共 {len(feature_names)} 列。"
                "缺失率、≤0 比例和 OOV 行占比均以所在数据集总行数为分母。"
                "唯一编码和 OOV 编码仅统计非空值。")
    report.line()
    numeric_rows, categorical_rows = [], []
    for name in feature_names:
        if name in NUMERIC_FEATURES:
            for split, file in (("train", train), ("test", test)):
                numeric_rows.append((name, split, *numeric_feature_stats(file, name)))
        else:
            categorical_rows.append((name, *categorical_feature_stats(train, test, name)))
    report.table(("数值特征", "数据", "缺失 %", "min", "P50", "P99", "max", "≤0 %"), numeric_rows)
    report.line()
    report.table(("类别特征", "train 唯一值数", "test 唯一值数", "train 缺失 %", "test 缺失 %",
                  "test OOV 编码数", "test OOV 行 %"), categorical_rows)


def inspect_stages(report, train, issue):
    report.section("6. 全链路时间戳覆盖率与倒挂")
    report.line("按 train 第 24–66 列统计。非空率以全部 train 行为分母。"
                "倒挂率以该节点非空行数为分母。"
                "分位数只取该节点与 issue_time 均非空且节点时间 ≥ issue_time 的行，单位为小时。")
    report.line()
    rows = []
    for name in train.schema_arrow.names[23:66]:
        stage = read_array(train, name)
        nonnull = np.count_nonzero(~np.isnat(stage))
        inverted = np.count_nonzero(stage < issue)
        on_or_after_issue = stage >= issue
        delays = (stage[on_or_after_issue] - issue[on_or_after_issue]) / ONE_HOUR
        p50, p90 = distribution(delays, [0.50, 0.90])
        rows.append((nonnull, name, percent(nonnull, issue.size), percent(inverted, nonnull),
                     decimal(p50), decimal(p90)))
    rows.sort(key=lambda row: -row[0])
    report.table(("时间戳", "非空 %", "倒挂 %", "P50", "P90"), (row[1:] for row in rows))


def analyze(report, train, test):
    report.line("# 2026 AI 创新挑战赛 F4 全量 EDA")
    report.line()
    report.line("分位数采用线性插值，std 为样本标准差（ddof=1）。"
                "表格显示 4 位小数，— 表示无可计算值。")
    environment(report)

    train_pay = read_array(train, "pay_time")
    train_issue = read_array(train, "issue_time")
    train_sign = read_array(train, "sign_time")
    test_pay = read_array(test, "pay_time")
    test_issue = read_array(test, "issue_time")
    y = read_array(train, TARGET)
    inspect_targets(report, train, test, train_pay, train_issue, train_sign, test_pay, test_issue, y)
    inspect_carriers(report, train, test, y)
    inspect_pay_dates(report, train_pay, test_pay, train_sign, y)
    del train_pay, train_sign, test_pay, test_issue, y
    inspect_features(report, train, test)
    inspect_stages(report, train, train_issue)
    report.line()
    report.line(f"EDA 进程峰值驻留内存：{gibibytes(peak_resident_memory())}。")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    destination = OUTPUT_DIR / "eda_summary.txt"
    train, test = pq.ParquetFile(TRAIN_PARQUET), pq.ParquetFile(TEST_PARQUET)
    # 全部计算成功后再替换正式报告，避免失败时留下半份结果。
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=OUTPUT_DIR, prefix=".eda_summary_",
            suffix=".tmp", delete=False,
        ) as file:
            temp_path = Path(file.name)
            analyze(Report(file), train, test)
        temp_path.replace(destination)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        train.close()
        test.close()


if __name__ == "__main__":
    main()

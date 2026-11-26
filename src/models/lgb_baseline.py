"""F4 LightGBM v0.1，运行方式：python -m src.models.lgb_baseline。"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from configs.paths import OOF_DIR, OUTPUT_DIR, SUBMISSION_DIR, TEST_PARQUET, TRAIN_PARQUET
from src.cv import RollingFold, get_rolling_folds, get_split_indices
from src.metrics import compute_f4_score, per_lsp_diagnostics, validate_submission_df

TARGET = "y_total_hours"
CARRIER = "lgs_company_nm"
CAT_FEATURES = (
    "shpp_prvn_nm", "shpp_city_nm", "stk_cate_tp_nm", "shpp_chnl", CARRIER,
    "combine_flag", "combine_type", "start_airport_cd", "end_airport_cd",
    "mode_category", "business_tp", "operation_type", "route_cat", "sale_area",
)
SOURCE_FEATURES = ("pay_time", "issue_time", "pkg_goods_cnt", "weight",
                   "send_country_nm", *CAT_FEATURES)
ONE_HOUR = np.timedelta64(1, "h")
NUM_ROUNDS = 1500
STOPPING_ROUNDS = 50
SCORE_COLUMNS = ("ME", "pen_ontime", "pen_severe", "B", "A", "mean_y", "mean_T")
OOF_SCHEMA = pa.schema([
    ("pkg_no", pa.string()), ("fold", pa.int8()), (CARRIER, pa.string()),
    (TARGET, pa.float64()), ("pay_to_issue", pa.float32()),
    ("pred_raw", pa.float64()), ("pred_shift", pa.float64()),
])


def stream_run_log(command: list[str], report) -> None:
    """合并子进程的输出，包含 LightGBM 原生线程直接写出的日志。"""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="backslashreplace", env=env) as process:
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            report.write(line)
            report.flush()
        status = process.wait()
    if status:
        raise subprocess.CalledProcessError(status, command)


def numpy_column(table: pa.Table, name: str) -> np.ndarray:
    return table[name].to_numpy(zero_copy_only=False)


def read_rows(file: pq.ParquetFile, columns: tuple[str, ...], indices: np.ndarray) -> pa.Table:
    """按原始行号读取指定行，跳过不涉及此切分的 Parquet 行组。"""
    selected = []
    offset = 0
    for group_index in range(file.num_row_groups):
        end = offset + file.metadata.row_group(group_index).num_rows
        left, right = np.searchsorted(indices, (offset, end))
        if left < right:
            group = file.read_row_group(group_index, columns=columns, use_threads=False)
            local = pa.array(indices[left:right] - offset, type=pa.int32())
            selected.append(group.take(local))
        offset = end
    table = pa.concat_tables(selected)
    if table.num_rows != len(indices):
        raise ValueError("读取的行数与切分索引不一致")
    return table


def fit_categories(train: pa.Table) -> dict[str, pa.Array]:
    """只对当前折训练行取唯一值，其下标就是类别编码。"""
    return {name: pc.drop_null(pc.unique(train[name])) for name in CAT_FEATURES}


def build_features(table: pa.Table, dictionaries: dict[str, pa.Array]) -> tuple[pa.Table, np.ndarray]:
    pay_time = numpy_column(table, "pay_time")
    issue_time = numpy_column(table, "issue_time")
    elapsed = ((issue_time - pay_time) / ONE_HOUR).astype(np.float32)
    item_count = pc.cast(table["pkg_goods_cnt"], pa.int32())
    weight = pc.cast(table["weight"], pa.float32())
    item_values = item_count.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    weight_values = weight.to_numpy(zero_copy_only=False)
    features = {
        "pay_to_issue": pa.array(elapsed),
        "pay_hour": pc.cast(pc.hour(table["pay_time"]), pa.int32()),
        "pay_dayofweek": pc.cast(pc.day_of_week(table["pay_time"]), pa.int32()),
        "issue_hour": pc.cast(pc.hour(table["issue_time"]), pa.int32()),
        "issue_dayofweek": pc.cast(pc.day_of_week(table["issue_time"]), pa.int32()),
        "pkg_goods_cnt": item_count,
        "weight": weight,
        "log1p_weight": pa.array(np.log1p(weight_values)),
        "weight_per_item": pa.array(weight_values / np.maximum(item_values, np.float32(1))),
        "send_country_isna": pc.cast(pc.is_null(table["send_country_nm"]), pa.int8()),
        "has_airport": pc.cast(pc.is_valid(table["start_airport_cd"]), pa.int8()),
    }
    # index_in 返回连续 int32 编码；未见值和空值均使用 -1。
    # 直接把 Arrow 表传给 LightGBM，保留列类型并避免拼成 float64 大矩阵。
    for name, categories in dictionaries.items():
        matches = pc.index_in(table[name], value_set=categories)
        features[name] = pc.fill_null(matches, -1)
    return pa.table(features), elapsed


def remaining_target(table: pa.Table, elapsed: np.ndarray) -> np.ndarray:
    return (numpy_column(table, TARGET) - elapsed).astype(np.float32)


def predict_raw(model: lgb.Booster, features: pa.Table, elapsed: np.ndarray) -> np.ndarray:
    prediction = model.predict(features, num_iteration=model.best_iteration)
    return np.maximum(prediction, 1.0) + elapsed


def fit_shifts(carriers: np.ndarray, y: np.ndarray, raw: np.ndarray) -> dict[str, float]:
    """按经验分布选择第 ceil(q*n) 小的残差，使两个比例在有限样本上成立。"""
    shifts = {}
    for carrier in np.unique(carriers):
        mask = carriers == carrier
        residuals = y[mask] - raw[mask]
        n = residuals.size
        ontime_rank = (905 * n + 999) // 1000 - 1
        severe_rank = (975 * n + 999) // 1000 - 1
        residuals.partition((ontime_rank, severe_rank))
        # 极小余量覆盖浮点回加的舍入误差，避免恰好相等的行被误判。
        shifts[carrier] = float(max(residuals[ontime_rank], residuals[severe_rank] - 24.0)) + 1e-9
    return shifts


def predict_shift(
    carriers: np.ndarray, raw: np.ndarray, elapsed: np.ndarray, shifts: dict[str, float],
) -> np.ndarray:
    adjusted = np.empty_like(raw)
    for carrier in np.unique(carriers):
        mask = carriers == carrier
        adjusted[mask] = raw[mask] + shifts[carrier]
    return np.maximum(adjusted, elapsed.astype(np.float64) + 1.0)


def print_table(headers, rows) -> None:
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        print("| " + " | ".join(str(value) for value in row) + " |")


def print_split(fold: RollingFold, indices: dict[str, np.ndarray],
                pay: np.ndarray, sign: np.ndarray) -> None:
    print(f"\n## Fold {fold.number}（切分时刻 {fold.split_time} 00:00:00）")
    print()
    rows = []
    for name, start, end in (
        ("train", fold.train_start, fold.calib_start),
        ("calib", fold.calib_start, fold.calib_end),
        ("val", fold.split_time, fold.val_end),
    ):
        in_window = np.count_nonzero((pay >= start) & (pay < end))
        selected = indices[name]
        last_sign = np.datetime_as_string(sign[selected].max(), unit="s").replace("T", " ")
        rows.append((name, str(start), str(end), f"{len(selected):,}", f"{in_window - len(selected):,}",
                     last_sign))
    print_table(("数据", "支付日开始（含）", "支付日结束（不含）", "样本数",
                 "窗口内因签收条件剔除", "最大签收时间"), rows)


def print_calibration(diag: pd.DataFrame, shifts: dict[str, float]) -> None:
    if not ((diag["ontime_rate"] >= 0.905) & (diag["severe_rate"] <= 0.025)).all():
        raise RuntimeError("校准集的服务商准时率或严重超时率未达到校准目标")
    print("\n校准集各服务商偏移量与达标情况")
    print()
    print_table(
        (CARRIER, "calib 样本数", "delta_g（小时）", "准时 %", "严重超时 %"),
        ((name, f"{n:,}", f"{shifts[name]:.6f}", f"{r:.6%}", f"{s:.6%}")
         for name, n, r, s in diag[[CARRIER, "count", "ontime_rate", "severe_rate"]]
         .itertuples(index=False, name=None)),
    )


def print_validation(carriers: np.ndarray, y: np.ndarray, raw: np.ndarray,
                     shifted: np.ndarray) -> None:
    print("\n验证集总分（分数越低越好，A 为严格版）")
    print()
    scores = [(name, compute_f4_score(carriers, y, pred))
              for name, pred in (("Baseline-Raw", raw), ("Baseline-Shift", shifted))]
    print_table(("方案", *SCORE_COLUMNS),
                ((name, *(f"{score[key]:.6f}" for key in SCORE_COLUMNS)) for name, score in scores))

    print("\n验证集 Baseline-Shift 服务商诊断")
    print()
    diag = per_lsp_diagnostics(carriers, y, shifted)
    columns = (CARRIER, "count", "mean_y", "mean_T", "mean_diff", "ontime_rate", "severe_rate",
               "pen_ontime", "pen_severe")
    print_table(
        (*columns[:5], "准时 %", "严重超时 %", *columns[7:]),
        ((name, f"{n:,}", f"{actual:.6f}", f"{pred:.6f}", f"{diff:.6f}",
          f"{r:.6%}", f"{s:.6%}", f"{p_on:.6f}", f"{p_sev:.6f}")
         for name, n, actual, pred, diff, r, s, p_on, p_sev in diag[list(columns)]
         .itertuples(index=False, name=None)),
    )


def print_importance(model: lgb.Booster) -> None:
    names = model.feature_name()
    gains = model.feature_importance(importance_type="gain")
    splits = model.feature_importance(importance_type="split")
    order = np.argsort(-gains, kind="stable")[:15]
    print("\nTop 15 特征重要性（按增益排序）")
    print()
    print_table(("排名", "特征", "gain", "split 次数"),
                ((rank, names[index], f"{gains[index]:.4f}", f"{splits[index]:,}")
                 for rank, index in enumerate(order, 1)))


def train_model(file: pq.ParquetFile, indices: dict[str, np.ndarray], params: dict):
    train = read_rows(file, (*SOURCE_FEATURES, TARGET), indices["train"])
    dictionaries = fit_categories(train)
    train_x, train_elapsed = build_features(train, dictionaries)
    train_y = remaining_target(train, train_elapsed)
    del train, train_elapsed

    calib = read_rows(file, (*SOURCE_FEATURES, TARGET), indices["calib"])
    calib_x, calib_elapsed = build_features(calib, dictionaries)
    calib_y = remaining_target(calib, calib_elapsed)
    calib_total = numpy_column(calib, TARGET)
    calib_carriers = numpy_column(calib, CARRIER)
    del calib
    gc.collect()

    train_set = lgb.Dataset(train_x, label=train_y, categorical_feature=list(CAT_FEATURES),
                            feature_name=train_x.column_names)
    calib_set = train_set.create_valid(calib_x, label=calib_y)
    print(f"\n开始训练。特征数 {train_x.num_columns}，原生类别特征数 {len(CAT_FEATURES)}。")
    del train_x, train_y
    model = lgb.train(
        params, train_set, num_boost_round=NUM_ROUNDS, valid_sets=[calib_set], valid_names=["calib"],
        callbacks=[lgb.early_stopping(STOPPING_ROUNDS, first_metric_only=True),
                   lgb.log_evaluation(period=50)],
    )
    del train_set, calib_set, calib_y
    gc.collect()
    print(f"最佳迭代 {model.best_iteration}，calib 剩余时效 RMSE "
          f"{model.best_score['calib']['rmse']:.6f} 小时。")

    calib_raw = predict_raw(model, calib_x, calib_elapsed)
    shifts = fit_shifts(calib_carriers, calib_total, calib_raw)
    calib_adjusted = predict_shift(calib_carriers, calib_raw, calib_elapsed, shifts)
    print_calibration(per_lsp_diagnostics(calib_carriers, calib_total, calib_adjusted), shifts)
    return model, dictionaries, shifts


def evaluate_fold(file: pq.ParquetFile, val_indices: np.ndarray, fold: RollingFold,
                  model: lgb.Booster, dictionaries: dict[str, pa.Array],
                  shifts: dict[str, float]) -> pa.Table:
    val = read_rows(file, (*SOURCE_FEATURES, TARGET, "pkg_no"), val_indices)
    val_x, elapsed = build_features(val, dictionaries)
    total = numpy_column(val, TARGET)
    carriers = numpy_column(val, CARRIER)
    raw = predict_raw(model, val_x, elapsed)
    del val_x
    shifted = predict_shift(carriers, raw, elapsed, shifts)
    print_validation(carriers, total, raw, shifted)
    print_importance(model)

    return pa.Table.from_arrays(
        [val["pkg_no"], np.full(len(total), fold.number, dtype=np.int8), val[CARRIER],
         total, elapsed, raw, shifted],
        schema=OOF_SCHEMA,
    )


def smoke_test(model: lgb.Booster, dictionaries: dict[str, pa.Array],
               shifts: dict[str, float], destination: Path) -> None:
    """保留测试集原始行序，验证 Fold 2 报价能按官方格式落盘。"""
    test = pq.read_table(TEST_PARQUET, columns=[*SOURCE_FEATURES, "pkg_no"], use_threads=False)
    features, elapsed = build_features(test, dictionaries)
    raw = predict_raw(model, features, elapsed)
    shifted = predict_shift(numpy_column(test, CARRIER), raw, elapsed, shifts)
    pkg_nos = numpy_column(test, "pkg_no")
    del features, test, raw, elapsed
    gc.collect()
    submission = pd.DataFrame({"pkg_no": pkg_nos, "pred_hours": shifted})
    errors = validate_submission_df(submission, pkg_nos)
    if errors:
        raise ValueError("提交格式校验失败：" + "；".join(errors))
    submission.to_csv(destination, index=False, encoding="utf-8")

    print("\n## 测试集推理冒烟测试")
    print()
    print(f"Fold 2 模型与偏移量，{len(submission):,} 行，通过 validate_submission_df。")
    print()
    stats = np.quantile(shifted, [0, .01, .10, .25, .50, .75, .90, .95, .97, .99, 1])
    print_table(("报价统计", "小时"),
                [(name, f"{value:.6f}") for name, value in
                 zip(("mean", "min", "P01", "P10", "P25", "P50", "P75",
                      "P90", "P95", "P97", "P99", "max"), (shifted.mean(), *stats))])


def cpu_threads() -> int:
    try:
        import psutil
    except ImportError:
        return os.cpu_count() or 1
    return psutil.cpu_count(logical=False) or os.cpu_count() or 1


def print_peak_memory() -> None:
    if sys.platform == "win32":
        try:
            import psutil
        except ImportError:
            return
        peak_bytes = psutil.Process().memory_info().peak_wset
    else:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_bytes = peak if sys.platform == "darwin" else peak * 1024
    print(f"进程峰值驻留内存：{peak_bytes / 1024**3:.3f} GiB。")


def baseline_params() -> dict:
    """均值模型公共配置，供后续消融保持 v0.1 的训练口径。"""
    return {
        "objective": "regression", "metric": "rmse", "learning_rate": 0.05,
        "num_leaves": 63, "min_child_samples": 200, "subsample": 0.8,
        "subsample_freq": 1, "colsample_bytree": 0.8, "num_threads": cpu_threads(),
        "force_col_wise": True, "histogram_pool_size": 256, "deterministic": True, "seed": 42,
    }


def run(oof_file: Path, submission_file: Path) -> None:
    start = perf_counter()
    params = baseline_params()
    try:
        catboost_version = version("catboost")
    except PackageNotFoundError:
        catboost_version = "未安装"
    print("# F4 LightGBM 基线 v0.1")
    print()
    print(f"Python {sys.version.split()[0]}，LightGBM {lgb.__version__}，CatBoost {catboost_version}。")
    print(f"参数 {params}")
    print(f"最多 {NUM_ROUNDS:,} 轮，calib 早停耐心值 {STOPPING_ROUNDS} 轮。")
    print("模型预测剩余时效。类别字典逐折从 train 拟合，缺失与未见值编码为 -1。")
    print("train 和 calib 仅用切分前已签收包裹。val 保留支付窗口中的全部真实标签。")
    print("Shift 使用 calib 的分服务商残差次序统计量，目标为准时率 ≥90.5%、严重超时率 ≤2.5%。")

    folds = get_rolling_folds()
    with pq.ParquetFile(TRAIN_PARQUET) as file:
        timeline = file.read(columns=["pay_time", "sign_time"], use_threads=False)
        pay, sign = numpy_column(timeline, "pay_time"), numpy_column(timeline, "sign_time")
        del timeline
        with pq.ParquetWriter(oof_file, OOF_SCHEMA, compression="zstd") as writer:
            for fold in folds:
                fold_start = perf_counter()
                indices = get_split_indices(pay, sign, fold)
                print_split(fold, indices, pay, sign)
                model, dictionaries, shifts = train_model(file, indices, params)
                oof = evaluate_fold(file, indices["val"], fold, model, dictionaries, shifts)
                writer.write_table(oof)
                print(f"\nFold {fold.number} 写入 {len(oof):,} 行 OOF，用时 {perf_counter() - fold_start:.1f} 秒。")
                del oof, indices
                if fold != folds[-1]:
                    del model, dictionaries, shifts
                gc.collect()
        del pay, sign

    smoke_test(model, dictionaries, shifts, submission_file)
    print()
    print(f"OOF 文件：{OOF_DIR / oof_file.name}")
    print(f"冒烟提交文件：{SUBMISSION_DIR / submission_file.name}")
    print_peak_memory()
    print(f"端到端用时 {perf_counter() - start:.1f} 秒。")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    summary = OUTPUT_DIR / "baseline_v01_summary.txt"
    oof = OOF_DIR / "lgb_baseline_v01.parquet"
    submission = SUBMISSION_DIR / "smoke_v01.csv"
    for output in (summary, oof, submission):
        output.parent.mkdir(parents=True, exist_ok=True)
    # 整个流程通过后再发布本次产物，失败时保留此前已经完成的版本。
    with TemporaryDirectory(prefix=".baseline_v01-", dir=OUTPUT_DIR) as staging:
        path = Path(staging)
        with (path / summary.name).open("w", encoding="utf-8") as report:
            stream_run_log(
                [sys.executable, "-u", "-m", "src.models.lgb_baseline", "--worker",
                 str(path / oof.name), str(path / submission.name)],
                report,
            )
        for output in (oof, submission, summary):
            (path / output.name).replace(output)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        run(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        main()

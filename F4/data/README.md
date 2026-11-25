# F4 数据工程记录

这里存放 F4「包裹何时到？」的 Parquet 数据。来源是同级赛题资料包中的 [原始 CSV 目录](../F4_包裹何时到_资料包/data/)。

| 文件 | 用途 | 行数 | 列数 | 文件大小 |
| --- | --- | ---: | ---: | ---: |
| `train_202608_0920.parquet` | 历史训练数据，含环节记录和实际总时效 | 5,267,074 | 67 | 506.6 MB |
| `test_202609.parquet` | 正式待预测包裹，含流入时点可用字段 | 911,415 | 23 | 20.6 MB |

## 转换口径

- 用 PyArrow 14.0.2 分批读取 CSV，按原行列顺序写入 Parquet，压缩方式为 Zstandard。
- `pkg_no` 和匿名类别编码按字符串保存，`pkg_goods_cnt` 为整数，`weight` 和 `y_total_hours` 为双精度数值。
- 时间列用毫秒为单位存储，保留原来的秒级时间值。CSV 空字段写为 Parquet 空值。
- 两个 Parquet 文件均已与源 CSV 全量对照，行列顺序、字段类型和解析后的字段值一致。

## 建模时读取

在项目根目录运行 Python。用 `columns` 选择本次需要的字段：

```python
import pyarrow.parquet as pq

train = pq.read_table(
    "F4/data/train_202608_0920.parquet",
    columns=["pkg_no", "pay_time", "issue_time", "sign_time", "y_total_hours"],
)
```

`sign_time` 用于按时间切分训练数据，`y_total_hours` 是从支付到签收的实际总时效，单位为小时。43 个后续环节时间按题包要求用于历史统计。已耗时和剩余时效由后续建模步骤按需计算。

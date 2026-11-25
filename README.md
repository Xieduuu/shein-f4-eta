# F4 包裹何时到？—— 跨境包裹送达时效承诺（双人共建仓库）

本项目面向 **2026 AI 创新挑战赛 · 全球智能履约赛道 F4（包裹何时到？）**，目标是在订单流入仓库（`issue_time`）时点预测每个包裹从支付到签收的全链路承诺时效（单位：小时），在守住各物流服务商 **90% 准时率** 与 **3% 严重超时（超承诺 24h）** 红线的同时，最小化整体均值绝对偏差 `ME`。

> **重要合规声明**：本仓库为 **Private 私有仓库**，仅托管代码、配置与实验记录。赛题原始数据、Parquet 数据文件、模型权重与提交结果均已通过 `.gitignore` 严格屏蔽，**严禁将任何数据文件上传至 GitHub**。

---

## 一、目录结构

```text
.
├── .gitignore                        # 严格屏蔽数据、Parquet、模型权重与提交结果
├── README.md                         # 项目总览与双人协作指南（本文件）
├── requirements.txt                  # Python 依赖清单
├── configs/
│   └── paths.py                      # 统一相对路径管理（支持环境变量覆盖）
├── docs/
│   └── experiment_log.md             # 实验迭代与消融记录（支撑最终 10 页报告）
├── scripts/
│   └── convert_csv_to_parquet.py     # 原始 CSV → Parquet（Zstandard）复现脚本
├── src/
│   ├── metrics.py                    # 官方口径评分函数、8 服务商诊断与提交校验
│   ├── features/                     # 特征工程模块（待扩展）
│   ├── models/                       # 分布预测模型：LightGBM / CatBoost / PyTorch（待扩展）
│   └── calibration/                  # 约束校准与最优承诺策略（待扩展）
├── outputs/                          # 本地模型产物与提交文件目录（Git 已忽略）
└── F4/
    ├── data/
    │   ├── README.md                 # Parquet 数据工程说明（纳入 Git 追踪）
    │   ├── train_202608_0920.parquet # (本地生成，Git 忽略)
    │   └── test_202609.parquet       # (本地生成，Git 忽略)
    └── F4_包裹何时到_资料包/           # (本地放置官方资料包，Git 忽略)
```

---

## 二、协作者快速上手（Clone 后必做）

### 1. 克隆仓库并安装依赖

```bash
git clone <你的私有仓库地址>
cd <仓库目录>
pip install -r requirements.txt
```

> 建议使用 Python 3.10+（已在 Python 3.11.7 + PyArrow 14.0.2 下核验）。如需在 GPU 上训练神经网络，请按本机 CUDA 版本安装对应 PyTorch。

### 2. 放置赛题数据并生成本地 Parquet

1. 将官方赛题资料包放到 `F4/F4_包裹何时到_资料包/`，确保存在：
   - `F4/F4_包裹何时到_资料包/data/train_202608_0920.csv`
   - `F4/F4_包裹何时到_资料包/data/test_202609.csv`
   - `F4/F4_包裹何时到_资料包/tools/score.py`
2. 在**项目根目录**运行转换脚本，生成与团队完全一致的 Zstandard 压缩 Parquet 文件（详见 [F4/data/README.md](F4/data/README.md)）：

```bash
python scripts/convert_csv_to_parquet.py
```

运行成功后将在 `F4/data/` 下生成：
- `train_202608_0920.parquet`（5,267,074 行 × 67 列，约 506.6 MB）
- `test_202609.parquet`（911,415 行 × 23 列，约 20.6 MB）

### 3. 运行路径与评分自检

```bash
python -m src.metrics
```

---

## 三、双人 Git 协作规范（防冲突、防误传大文件）

1. **分支约定**：
   - `main` 分支始终保持可运行、已核验的稳定代码；
   - 两人各自从 `main` 切功能分支开发，例如：
     - `feat/cv-baseline`（验证框架与基线）
     - `feat/stage-features`（43 节点分环节历史特征）
     - `feat/lgb-catboost`（树模型分布预测）
     - `feat/nn-distribution`（PyTorch 分布网络）
     - `feat/calibration`（约束最优校准器）
   - 开发完成后先 `git pull origin main` 同步最新代码，再推送个人分支并在 GitHub 发起 Pull Request 合并。
2. **提交前必查**：
   - 每次 `git commit` 前务必执行 `git status`，确认列表中**没有 `.csv`、`.parquet`、模型权重或 `outputs/` 下的文件**；
   - 严禁在代码中写死个人电脑的绝对路径（如 `C:\Users\...`、`E:\DeskTop\...`），统一从 `configs/paths.py` 导入路径。
3. **实验记录同步**：
   - 每次有意义的 CV 提升或消融实验，及时登记到 `docs/experiment_log.md`，方便两人同步进度并直接沉淀为最终 10 页方案报告。

---

## 四、整体技术路线（5 阶段）

1. **数据标准化与物理拆解**：统一读 Parquet；将预测目标拆分为精确已知的 `pay_to_issue` 与待预测的剩余耗时 `y_rem = sign_time - issue_time`。
2. **严格时间切分验证**：搭建多窗口滚动时间 CV（遵循防穿越与右删失口径），对接官方 `score.py`。
3. **全链路动态特征工程**：利用 43 个历史节点时间戳按因果滑窗构造仓内、头程、清关、尾程 4 段耗时及近期拥堵趋势与单量压力特征。
4. **多范式条件分布建模**：LightGBM 多分位数 + CatBoost 不确定度/多分位数为主力，融合 PyTorch 表格分布网络。
5. **面向评分函数的约束校准**：按 8 家服务商做安全垫校准与带业务下界的最优风险分配，同时守住 90%/3% 红线并压低 `ME`。

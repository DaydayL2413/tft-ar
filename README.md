# TFT-AR：耦合时序融合变换器与自回归误差校正的坝下水温日尺度多步预报

本仓库为论文 *TFT-AR: A temporal fusion transformer with autoregressive error correction for daily multi-step forecasting of water temperature downstream of large reservoirs* 的配套代码，实现该框架的两个核心环节：时序融合变换模型（Temporal Fusion Transformer，TFT）直接多步预报，以及分预见期的自回归（AR）误差校正。

---

## 1 方法框架

工作流划分为三个环节。

| 环节 | 脚本 | 内容 | 
|---|---|---|
| 阶段① | `TFT.py` | TFT 训练、精度评估、可解释性分析与结果导出 | 
| 阶段② | `make_ar_input.py` | 将阶段①的逐预见期结果整理为 CC1—CC7 工作表 | 
| 阶段③ | `TFT-AR.py` | 分预见期 AR 误差校正、校正前后精度对比 | 

---

## 2 目录结构

```
tft-ar/
├── TFT.py             # 阶段①：预处理 → TFT 训练 → 精度评估 → 可解释性分析 → 导出结果与 run_meta.json
├── make_ar_input.py   # 阶段②：逐预见期结果整理为 CC1—CC7，并完成日期对齐自检
├── TFT-AR.py          # 阶段③：各预见期残差 AR 建模 → 校正 → 校正前后精度对比
├── run_all.py         # 串联三个环节
├── data/
│   ├── demo/
│   │   └── demo_input.xlsx   # 2010—2013 年真实观测子集（1461 行），用于跑通全流程
│   └── README.md      # 数据字典、时间切分与数据可用性说明
├── requirements.txt
├── LICENSE            # MIT 许可证
└── outputs/           # 运行结果（不纳入版本控制）
```

## 3 运行环境

```bash
python >= 3.9
pip install -r requirements.txt
```

PyTorch 建议按本机 CUDA 版本单独安装（见 https://pytorch.org ）。脚本自动检测 CUDA，无 GPU 时回退 CPU。

代码的实测运行环境如下，可作为版本对照的基准：

| 组件 | 实测版本 |
|---|---|
| Python | 3.13.0 |
| torch | 2.6.0 |
| pytorch-forecasting | 1.3.0 |
| lightning | 2.5.1 |
| numpy / pandas / scikit-learn / matplotlib | 2.2.4 / 2.2.3 / 1.6.1 / 3.10.1 |

> 图件中的中文标签固定使用 `SimSun`（Windows 自带）。在 Linux 或 macOS 上运行前，须将 `TFT.py` 中 `matplotlib.rcParams["font.sans-serif"]` 改为本机可用字体，否则中文将显示为方框。

## 4 快速开始

### 4.1 演示模式（无需完整数据）

```bash
python run_all.py --demo
```

使用 `data/demo/demo_input.xlsx`（2010—2013 年真实观测子集，1461 行），结果写入 `outputs/demo/`，不覆盖完整序列产生的 `outputs/tft/`。首次运行需训练 TFT，CPU 上约 3—5 min；再次运行可加 `--skip-tft` 跳过训练。

> 演示子集仅用于验证代码可安装、可运行、三个环节的接口自洽，其精度指标不具备评价意义。

### 4.2 完整数据运行

需自备 `data/CT-YC.xlsx`（2010—2024 年全序列，字段与切分见 `data/README.md` 第 1 节）：

```bash
python run_all.py
```

### 4.3 分步执行

上述两条命令等价于依次执行（以演示模式为例）：

```bash
python TFT.py --data data/demo/demo_input.xlsx --out outputs/demo/tft \
              --train-cutoff 730 --test-cutoff 1095
python make_ar_input.py --out-tft outputs/demo/tft --data data/demo/demo_input.xlsx \
                        --out outputs/demo/ar_input/TFT-AR-SR.xlsx
python TFT-AR.py --input outputs/demo/ar_input/TFT-AR-SR.xlsx \
                 --out outputs/demo/ar/TFT-AR-SR_Results.xlsx \
                 --train-years 2012 --test-years 2013
```

## 5 输出文件

### 5.1 阶段①（`outputs/tft/`）

| 文件 | 内容 |
|---|---|
| `testing_predictions_by_day_TFT.xlsx` | 测试期逐预见期预报值，含 `预报结果` 与 `逐预见期精度` 两个工作表 |
| `validation_predictions_by_day_TFT.xlsx` | 验证期，结构同上 |
| `training_predictions_by_day_TFT.xlsx` | 训练期，结构同上 |
| `run_meta.json` | 切分点、样本数、编码器与解码器长度、数据起止日期等元信息，供阶段②推算目标日期 |
| `variable_importance.png` | 变量重要性柱状图 |
| `variable_selection_weights.xlsx` | 变量选择权重矩阵（5 × 30）与总体平均权重 |
| `attention_lag_analysis.xlsx` | 总体平均注意力与分预见期注意力滞后分布 |
| `scatter_training.png` 等 | 训练期、验证期、测试期的实测—预报散点图 |
| `lr_finder.png` | 学习率查找曲线 |
| `result_best_model.zip` | 验证损失最优的模型权重 |
| `normalization_reference.xlsx` | 各变量的标准化参考统计量 |

预测表字段为 `Day_k_actual_degC`、`Day_k_predict_degC`（k = 1—7），单位为 ℃。

### 5.2 阶段②（`outputs/ar_input/TFT-AR-SR.xlsx`）

7 个工作表 `CC1`—`CC7`，每个表三列：`Time`（预报目标日，由 `run_meta.json` 与原始数据的 `time_index → 日期` 映射推算）、`Observed`（实测值）、`Forecasted`（TFT 预报值）。读入后执行对齐自检，核查各表行数、起始日平移量、共同日期上的观测一致性以及日期断档情况。

> **关于日期断档**：验证期末尾有 6 个样本因不足以容纳 7 d 解码窗口而被剔除，故 2021-12-26—2021-12-31 无预测值，`CC*` 表中对应一处 6 d 断档。此为模型截面结构的必然结果，并非数据缺失。

### 5.3 阶段③（`outputs/ar/TFT-AR-SR_Results.xlsx`）

| 工作表 | 内容 |
|---|---|
| `最优阶数` | 各预见期的 p、q、各项系数、常数项与校正方程 |
| `指标_校正前` | 校正前各指标，行为指标、列为 CC1—CC7 |
| `指标_校正后` | 校正后各指标，结构同上 |
| `校正序列` | 各预见期残差、校正量与校正后预报值的时间序列 |

阶段①报告平均绝对误差（MAE）、最大绝对误差（MaxAE）、均方根误差（RMSE）、相关系数（R）、决定系数（R²）与纳什效率系数（NSE）；峰值相对误差与 KGE 由阶段③计算并报告，以便在统一口径下比较校正前后的变化。

## 6 关键参数

| Model | Hyperparameter | Value |
|---|---|---|
| TFT | Encoder_length | 30 d |
| | Prediction_length | 7 d |
| | Batch_size | 128 |
| | Hidden_size | 64 |
| | Hidden_continuous_size | 64 |
| | Attention_head_size | 4 |
| | Lstm_layers | 1 |
| | Dropout | 0.15 |
| | Learning_rate |  LR Finder  |
| | Weight_decay | 2 × 10⁻⁴ |
| | Gradient_clip_val | 0.5 |
| | Early_stopping_patience | 30 |
| | Early_stopping_min_delta | 1 × 10⁻⁴ |
| | LR_scheduler_patience | 10 |
| | Max_epochs | 1000 |
| | Loss | `QuantileLoss()`，默认分位数，点预测取中位数 |
| | Random_seed | 42 |
| | Train/Val/Test_cutoff | 默认 `< 3652`、`3652—4382`、`> 4382`（time_index），可由 `--train-cutoff`、`--test-cutoff` 覆盖 |
| TFT-AR | Max_p | 5（AR 项 φ 的阶数上限） |
| | Max_q | 3（跨预见期项 ψ 的阶数上限；k = 1 时取 0） |
| | Criterion | BIC |
| | Train_years | 2020—2021（示例数据 2012） |
| | Test_years | 2022—2024（示例数据 2013） |


> 阶段③默认按年份划分拟合期与检验期（`SPLIT_MODE = 'year'`）。更换数据区间时须同步调整 `--train-years`、`--test-years` 与阶段①的切分点，四者需相互匹配，否则拟合样本与检验样本的年份归属将与预期不符。

## 7 术语对照

| 中文 | 英文 |
|---|---|
| 坝下水温 | downstream water temperature |
| 沿程平均气温 | reach-averaged air temperature |
| 入库流量 / 入库水温 | inflow discharge / inflow water temperature |
| 坝下流量 | downstream discharge |
| 预见期 | forecast horizon |
| 起报时刻 | forecast origin |
| 编码器 / 解码器 | encoder / decoder |
| 残差 | residual error |
| 自回归误差校正 | autoregressive (AR) error correction |
| 分预见期 | horizon-specific |
| 变量选择网络 / 变量重要性 | variable selection network / variable importance |
| 多头注意力 / 注意力滞后分布 | multi-head attention / attention lag distribution |
| 记忆时间尺度 | memory timescale |

## 8 数据可用性

完整实测序列 `data/CT-YC.xlsx`（2010—2024 年，5479 行）受数据共享协议限制，不随仓库发布。仓库仅提供 2010—2013 年真实观测子集用于验证流程可执行。气象数据来源于美国国家海洋和大气管理局（NOAA）国家环境信息中心发布的全球地面日值数据集（GSOD），水文数据取自《长江流域水文年鉴》。完整数据的获取请联系通讯作者。


## 9 许可证

本项目采用 [MIT License](LICENSE) 发布。

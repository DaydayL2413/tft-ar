import sys
import os
import json
import argparse
import warnings
import zipfile

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import lightning.pytorch as pl

from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.tuner import Tuner

from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss

import matplotlib
from matplotlib import pyplot as plt

from sklearn.metrics import mean_squared_error, r2_score

pl.seed_everything(42, workers=True)
torch.set_float32_matmul_precision("high")

def parse_args():
    ap = argparse.ArgumentParser(description="阶段①：TFT 训练、评估与结果导出")
    ap.add_argument("--data", default=os.path.join("data", "CT-YC.xlsx"),
                    help="原始数据 xlsx（默认 data/CT-YC.xlsx）")
    ap.add_argument("--sheet", default="data", help="原始数据的工作表名")
    ap.add_argument("--out", default=os.path.join("outputs", "tft"), help="输出目录")
    ap.add_argument("--train-cutoff", type=int, default=3652,
                    help="训练集截止 time_index（默认 3652，即 2010-01-01 起第 3652 行；换用子集时需同步改）")
    ap.add_argument("--test-cutoff", type=int, default=4382,
                    help="验证集截止 time_index（默认 4382；换用子集时需同步改）")
    return ap.parse_args()


ARGS = parse_args()
file_path = os.path.abspath(os.getcwd())
print("Current working file path:", file_path)

data_file_path = os.path.abspath(ARGS.data)
output_dir = os.path.abspath(ARGS.out)
os.makedirs(output_dir, exist_ok=True)
print(f"数据文件: {data_file_path}")
print(f"输出结果文件夹: {output_dir}")

if torch.cuda.is_available():
    USE_ACCELERATOR = "gpu"
    print(f"检测到 GPU: {torch.cuda.get_device_name(0)}，将使用 GPU 训练和推理。")
else:
    USE_ACCELERATOR = "cpu"
    print("未检测到 GPU，将使用 CPU 训练和推理。")


set_encoder_length = 30
set_prediction_length = 7
set_train_cutoff = ARGS.train_cutoff    # 默认 3652（2010–2019 训练）
set_test_cutoff = ARGS.test_cutoff      # 默认 4382（2020–2021 验证，2022–2024 测试）
set_max_epochs = 1000

# ===== 模型容量与训练超参 =====
set_hidden_size = 64                 # 24 -> 64
set_hidden_continuous_size = 64      # 同步增大
set_gradient_clip_val = 0.5          # 0.1 -> 0.5
set_early_stop_patience = 30         # 早停 patience 适当增大
set_batch_size = 128

set_time_idx = "time_index"
set_group_ids = ["group"]
# 目标变量使用原始列名（不再手动 z-score）
set_target = "坝下水温"

set_time_varying_known_reals = []
set_time_varying_known_categoricals = []

# 输入变量使用原始列名，归一化交由 TFT/TimeSeriesDataSet 内部完成
set_time_varying_unknown_reals = [
    "沿程平均气温",
    "入库流量",
    "入库水温",
    "坝下流量",
    "坝下水温"
]

print("=" * 60)
print("步骤1：加载原始数据")
print("=" * 60)

data = pd.read_excel(
    data_file_path,
    sheet_name=ARGS.sheet,
    header=0
)

print(f"原始列名: {data.columns.tolist()}")
print(f"原始数据形状: {data.shape}")
print(data.head())

time_col = data.columns[0]
print(f"识别到时间列: '{time_col}'")

data[time_col] = pd.to_datetime(data[time_col], format="%Y/%m/%d", errors="coerce")
if data[time_col].isnull().any():
    data[time_col] = pd.to_datetime(data.iloc[:, 0], errors="coerce")

if data[time_col].isnull().any():
    bad_rows = data[data[time_col].isnull()]
    raise ValueError(f"存在无法解析的时间数据，请检查原始表。\n{bad_rows}")

col_names = [time_col, "沿程平均气温", "入库流量", "入库水温", "坝下流量", "坝下水温"]

if len(data.columns) == 6:
    data.columns = col_names
elif len(data.columns) > 6:
    data = data.iloc[:, :6].copy()
    data.columns = col_names
else:
    raise ValueError(f"数据列数为 {len(data.columns)}，期望至少 6 列。")

print(f"\n重命名后列名: {data.columns.tolist()}")

data = data.sort_values(by=time_col).reset_index(drop=True)

if not data[time_col].is_monotonic_increasing:
    raise ValueError("时间列未按升序排列，请检查原始数据。")

if data[time_col].duplicated().any():
    dup_rows = data[data[time_col].duplicated(keep=False)]
    raise ValueError(f"发现重复日期，请确保日尺度序列唯一。\n{dup_rows}")

print(f"数据时间范围: {data[time_col].min()} ~ {data[time_col].max()}")
print(f"数据行数: {len(data)}")
print(data.head())

min_required_len = set_test_cutoff + set_prediction_length + 1
if len(data) < min_required_len:
    raise ValueError(
        f"数据长度不足。当前行数={len(data)}，至少需要 > {set_test_cutoff + set_prediction_length}。"
    )

date_diff = data[time_col].diff().dropna()
if not (date_diff == pd.Timedelta(days=1)).all():
    print("\n[警告] 日期序列并非严格逐日连续。")

print("\n" + "=" * 60)
print("步骤3：变量归一化交由 TFT 内部完成（不再手动 z-score）")
print("=" * 60)
print("  - 协变量：TimeSeriesDataSet 默认对连续变量使用 StandardScaler（仅在训练数据上拟合）")
print("  - 目标变量：使用 GroupNormalizer 进行标准化，预测结果由模型自动反标准化")

print("\n" + "=" * 60)
print("步骤4：构建TFT模型输入数据")
print("=" * 60)

data.insert(0, "time_index", np.arange(data.shape[0], dtype=int))
data.insert(1, "group", "station")

print(f"数据总行数: {len(data)}")
print(f"训练集截止点: {set_train_cutoff}")
print(f"测试集截止点: {set_test_cutoff}")
print(f"数据列: {data.columns.tolist()}")

data_training = data[data.time_index < set_train_cutoff].copy()
data_validation = data[(data.time_index >= set_train_cutoff) &
                       (data.time_index <= set_test_cutoff)].copy()
data_testing = data[data.time_index > set_test_cutoff].copy()

print(f"\n打印用区间：")
print(f"  训练期行数: {len(data_training)}")
print(f"  验证期行数: {len(data_validation)}")
print(f"  测试期行数: {len(data_testing)}")

print("\n" + "=" * 60)
print("步骤5：创建 TimeSeriesDataSet")
print("=" * 60)

set_data = TimeSeriesDataSet(
    data_training,
    time_idx=set_time_idx,
    target=set_target,
    group_ids=set_group_ids,
    min_encoder_length=set_encoder_length,
    max_encoder_length=set_encoder_length,
    min_prediction_length=set_prediction_length,
    max_prediction_length=set_prediction_length,
    static_categoricals=[],
    static_reals=[],
    time_varying_known_categoricals=set_time_varying_known_categoricals,
    time_varying_unknown_categoricals=[],
    time_varying_known_reals=set_time_varying_known_reals,
    time_varying_unknown_reals=set_time_varying_unknown_reals,
    add_relative_time_idx=False,                 # 关闭相对时间索引
    add_target_scales=False,
    add_encoder_length=False,
    target_normalizer=GroupNormalizer(           # 由模型内部完成标准化/反标准化
        groups=set_group_ids,
        transformation=None
    ),
    allow_missing_timesteps=False
)

training = TimeSeriesDataSet.from_dataset(
    set_data,
    data_training,
    stop_randomization=True
)

validation = TimeSeriesDataSet.from_dataset(
    set_data,
    data[data.time_index <= set_test_cutoff].copy(),
    min_prediction_idx=set_train_cutoff,
    stop_randomization=True
)

testing = TimeSeriesDataSet.from_dataset(
    set_data,
    data.copy(),
    min_prediction_idx=set_test_cutoff + 1,
    stop_randomization=True
)

train_dataloader = training.to_dataloader(
    train=True, batch_size=set_batch_size, num_workers=0)
val_dataloader = validation.to_dataloader(
    train=False, batch_size=set_batch_size, num_workers=0)
test_dataloader = testing.to_dataloader(
    train=False, batch_size=set_batch_size, num_workers=0)

print(f"训练集样本数: {len(training)}")
print(f"验证集样本数: {len(validation)}")
print(f"测试集样本数: {len(testing)}")

if len(training) == 0 or len(validation) == 0 or len(testing) == 0:
    raise ValueError("训练/验证/测试集样本数中存在 0。")

print("\n" + "=" * 60)
print("步骤6：配置TFT网络和训练器")
print("=" * 60)

early_stop_callback = EarlyStopping(
    monitor="val_loss",
    min_delta=1e-4,
    patience=set_early_stop_patience,
    verbose=False,
    mode="min"
)

lr_logger = LearningRateMonitor()

checkpoint_callback = ModelCheckpoint(
    dirpath=os.path.join(output_dir, "checkpoints"),
    filename="best-{epoch:03d}-{val_loss:.6f}",
    monitor="val_loss",
    mode="min",
    save_top_k=1,
    save_last=False
)

logger = TensorBoardLogger("lightning_logs")

# ===== 先构建模型（先给一个初始学习率，后续由 LR Finder 覆盖）=====
tft = TemporalFusionTransformer.from_dataset(
    training,
    learning_rate=0.003,
    hidden_size=set_hidden_size,
    attention_head_size=4,
    dropout=0.15,
    hidden_continuous_size=set_hidden_continuous_size,
    loss=QuantileLoss(),
    log_interval=10,
    optimizer="adam",
    weight_decay=2e-4,
    reduce_on_plateau_patience=10
)

print(f"Number of parameters in network: {tft.size() / 1e3:.1f}k")

print("\n" + "=" * 60)
print("步骤6.5：学习率查找器（LR Finder）确定初始学习率")
print("=" * 60)

suggested_lr = 0.003
try:
    lr_find_trainer = pl.Trainer(
        accelerator=USE_ACCELERATOR,
        devices=1,
        gradient_clip_val=set_gradient_clip_val,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=True
    )
    tuner = Tuner(lr_find_trainer)
    lr_finder = tuner.lr_find(
        tft,
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader,
        min_lr=1e-6,
        max_lr=1.0,
        num_training=100
    )

    found_lr = lr_finder.suggestion()
    if found_lr is not None and np.isfinite(found_lr) and found_lr > 0:
        suggested_lr = float(found_lr)

    print(f"  LR Finder 建议学习率: {suggested_lr:.6g}")

    try:
        fig_lr = lr_finder.plot(suggest=True)
        lr_plot_path = os.path.join(output_dir, "lr_finder.png")
        fig_lr.savefig(lr_plot_path, dpi=300, bbox_inches="tight")
        plt.close(fig_lr)
        print(f"  LR Finder 曲线已保存: {lr_plot_path}")
    except Exception as e_plot:
        print(f"  [提示] LR Finder 曲线保存失败：{e_plot}")

except Exception as e_lr:
    print(f"  [提示] LR Finder 运行失败，使用默认学习率 {suggested_lr}。原因：{e_lr}")

# 将查找到的学习率写回模型超参
tft.hparams.learning_rate = suggested_lr
print(f"  实际采用学习率: {tft.hparams.learning_rate:.6g}")

# ===== 正式训练用的 Trainer（含全部回调）=====
trainer = pl.Trainer(
    max_epochs=set_max_epochs,
    accelerator=USE_ACCELERATOR,
    devices=1,
    enable_model_summary=True,
    gradient_clip_val=set_gradient_clip_val,
    callbacks=[lr_logger, early_stop_callback, checkpoint_callback],
    logger=logger,
    deterministic=False,
    limit_train_batches=1.0,
    enable_progress_bar=True
)

print("\n" + "=" * 60)
print("步骤7：训练TFT模型")
print("=" * 60)

trainer.fit(
    tft,
    train_dataloaders=train_dataloader,
    val_dataloaders=val_dataloader
)

best_model_path = checkpoint_callback.best_model_path
if best_model_path is None or best_model_path == "":
    raise ValueError("未找到最佳模型 checkpoint，请检查训练是否成功。")

print("\n最佳模型路径为：", best_model_path)
best_tft = TemporalFusionTransformer.load_from_checkpoint(best_model_path)


def safe_corrcoef(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    if len(y_true) < 2:
        return np.nan
    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        return np.nan
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def nse_metric(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    mean_true = np.mean(y_true)
    numerator = np.sum((y_true - y_pred) ** 2)
    denominator = np.sum((y_true - mean_true) ** 2)
    if denominator == 0:
        return np.nan
    return 1 - numerator / denominator


def evaluate_performance(dataloader, dataset_name, best_model):
    # 已启用内置归一化：y[0] 与 predict 输出均为原始量纲，无需手动反标准化
    actual = torch.cat([y[0] for x, y in iter(dataloader)])
    actual_array = actual.cpu().numpy()

    prediction = best_model.predict(
        dataloader,
        trainer_kwargs=dict(
            accelerator=USE_ACCELERATOR,
            devices=1
        )
    )
    prediction_array = prediction.cpu().numpy()

    min_len = min(len(actual_array), len(prediction_array))
    actual_orig = actual_array[:min_len]
    prediction_orig = prediction_array[:min_len]

    actual_flat = actual_orig.reshape(-1)
    pred_flat = prediction_orig.reshape(-1)

    MeanAE = float(np.mean(np.abs(actual_flat - pred_flat)))
    MaxAE = float(np.max(np.abs(actual_flat - pred_flat)))
    RMSE = float(np.sqrt(mean_squared_error(actual_flat, pred_flat)))
    R = safe_corrcoef(actual_flat, pred_flat)
    R2 = float(r2_score(actual_flat, pred_flat))
    NSE = nse_metric(actual_flat, pred_flat)

    print(f"\n--- {dataset_name} 性能评估（单位°C）---")
    print(f"  平均绝对误差 (MAE):    {MeanAE:.4f} °C")
    print(f"  最大绝对误差 (MaxAE):  {MaxAE:.4f} °C")
    print(f"  均方根误差 (RMSE):     {RMSE:.4f} °C")
    print(f"  相关系数 (R):          {R:.4f}")
    print(f"  决定系数 (R²):         {R2:.4f}")
    print(f"  纳什效率系数 (NSE):    {NSE:.4f}")

    return actual_orig, prediction_orig, {
        "MAE": MeanAE,
        "MaxAE": MaxAE,
        "RMSE": RMSE,
        "R": R,
        "R2": R2,
        "NSE": NSE
    }


print("\n" + "=" * 60)
print("步骤8：评估模型性能")
print("=" * 60)

train_dataloader_test = training.to_dataloader(
    train=False, batch_size=set_batch_size, num_workers=0)

train_actual, train_pred, train_metrics = evaluate_performance(
    train_dataloader_test, "训练期", best_tft)

val_actual, val_pred, val_metrics = evaluate_performance(
    val_dataloader, "验证期", best_tft)

test_actual, test_pred, test_metrics = evaluate_performance(
    test_dataloader, "测试期", best_tft)

print("\n" + "=" * 60)
print("步骤9：绘制精度评价散点图")
print("=" * 60)

matplotlib.rcParams["font.sans-serif"] = ["SimSun"]
matplotlib.rcParams["font.family"] = ["sans-serif"]
matplotlib.rcParams["axes.unicode_minus"] = False

BASE_FONTSIZE = 14
matplotlib.rcParams["font.size"] = BASE_FONTSIZE
matplotlib.rcParams["axes.titlesize"] = BASE_FONTSIZE + 2
matplotlib.rcParams["axes.labelsize"] = BASE_FONTSIZE
matplotlib.rcParams["xtick.labelsize"] = BASE_FONTSIZE
matplotlib.rcParams["ytick.labelsize"] = BASE_FONTSIZE
matplotlib.rcParams["legend.fontsize"] = BASE_FONTSIZE

SCATTER_COLOR = "#1F77B4"


def plot_scatter(actual, predicted, title, metrics, save_name):
    actual_flat = actual.reshape(-1)
    predicted_flat = predicted.reshape(-1)

    fig, ax = plt.subplots(figsize=(6, 6))

    ax.scatter(
        actual_flat, predicted_flat,
        alpha=1.0, s=15, c=SCATTER_COLOR,
        linewidths=0.3, label="水温值"
    )

    all_vals = np.concatenate([actual_flat, predicted_flat])
    min_val = float(all_vals.min())
    max_val = float(all_vals.max())
    span = max(max_val - min_val, 1e-6)
    margin = span * 0.05
    lower = min_val - margin
    upper = max_val + margin

    ax.plot([lower, upper], [lower, upper], "r--", linewidth=1.0, label="1:1线")

    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel("实测水温 (°C)", fontsize=BASE_FONTSIZE)
    ax.set_ylabel("预报水温 (°C)", fontsize=BASE_FONTSIZE)
    ax.set_title(title, fontsize=BASE_FONTSIZE + 2)

    ax.legend(
        loc="lower right", fontsize=BASE_FONTSIZE,
        framealpha=0.9, edgecolor="gray",
        handletextpad=0.5, borderaxespad=0.8
    )

    plt.tight_layout()
    save_path = os.path.join(output_dir, save_name)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"  散点图已保存: {save_path}")


plot_scatter(train_actual, train_pred, "训练期", train_metrics, "scatter_training.png")
plot_scatter(val_actual, val_pred, "验证期", val_metrics, "scatter_validation.png")
plot_scatter(test_actual, test_pred, "测试期", test_metrics, "scatter_testing.png")

print("\n" + "=" * 60)
print("步骤10：模型解释（一）- 变量选择网络权重（5×30 权重矩阵 + 总体平均权重）")
print("=" * 60)

# 用于解释的数据集：使用测试集（与正文报告的测试期精度口径一致）
interp_dataloader = test_dataloader

raw_predictions = best_tft.predict(
    interp_dataloader,
    mode="raw",
    return_x=True,
    trainer_kwargs=dict(accelerator=USE_ACCELERATOR, devices=1)
)
raw_output = raw_predictions.output

# ---- 1) 提取编码器变量选择权重 [batch, enc_len, 1, n_vars] -> [batch, enc_len, n_vars] ----
encoder_var_names = list(best_tft.encoder_variables)
ev = raw_output["encoder_variables"]
if ev.dim() == 4:
    ev = ev.squeeze(-2)
ev = ev.detach().cpu().numpy()             # [batch, enc_len, n_vars]

# 对样本(batch)取平均 -> [enc_len, n_vars]，再转置 -> [n_vars, enc_len] = [5, 30]
mean_over_batch = ev.mean(axis=0)          # [enc_len, n_vars]
n_steps = mean_over_batch.shape[0]
n_vars = mean_over_batch.shape[1]

if len(encoder_var_names) != n_vars:
    encoder_var_names = [f"var_{i}" for i in range(n_vars)]

weight_matrix = mean_over_batch.T          # [n_vars, enc_len]
overall_avg_weight = weight_matrix.mean(axis=1)  # [n_vars]

# 编码器时间步标签：索引 0 为最早(t-30)，最后一个为最近(t-1)
step_labels = [f"t-{n_steps - i}" for i in range(n_steps)]

df_weight_matrix = pd.DataFrame(
    weight_matrix, index=encoder_var_names, columns=step_labels
)
df_weight_matrix.index.name = "变量"

df_overall_weight = pd.DataFrame({
    "变量": encoder_var_names,
    "平均权重": overall_avg_weight,
    "平均权重(%)": overall_avg_weight / overall_avg_weight.sum() * 100.0
}).sort_values(by="平均权重", ascending=False).reset_index(drop=True)

print("\n变量总体平均权重(%)：")
print(df_overall_weight.round(4))

# ---- 2) 变量重要性条形图 ----
imp_series = pd.Series(
    overall_avg_weight / overall_avg_weight.sum() * 100.0,
    index=encoder_var_names
).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(imp_series.index, imp_series.values, color=SCATTER_COLOR)
ax.set_title("Encoder variables importance", fontsize=BASE_FONTSIZE + 2)
ax.set_xlabel("Importance in %", fontsize=BASE_FONTSIZE)
ax.tick_params(axis="both", labelsize=BASE_FONTSIZE)
plt.tight_layout()
imp_png_path = os.path.join(output_dir, "variable_importance.png")
plt.savefig(imp_png_path, dpi=300, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"变量重要性图已保存: {imp_png_path}")

# ---- 3) 写入 Excel ----
vsn_excel_path = os.path.join(output_dir, "variable_selection_weights.xlsx")
with pd.ExcelWriter(vsn_excel_path, engine="openpyxl") as writer:
    df_weight_matrix.to_excel(writer, sheet_name="权重矩阵5x30")
    df_overall_weight.to_excel(writer, sheet_name="总体平均权重", index=False)
print(f"变量选择网络权重已保存: {vsn_excel_path}")

print("\n" + "=" * 60)
print("步骤11：模型解释（二）- 多头注意力权重分布（特征滞后天数分析）")
print("=" * 60)

# 注意力滞后分析约定：
#   注意力向量索引 i=0 对应编码器最早时刻(t-encoder_length)，最后一个对应最近时刻(t-1)
#   因此 滞后天数 lag = encoder_length - i （i=enc_len-1 -> lag=1，i=0 -> lag=enc_len）
#   仅取编码器部分并在该部分内归一化为概率分布，便于不同预见期之间比较。

enc_len = set_encoder_length
per_horizon_attn = {}   # horizon(0-based) -> 长度 enc_len 的注意力分布（索引: 0=最早 ... enc_len-1=最近）

for h in range(set_prediction_length):
    interp_h = best_tft.interpret_output(
        raw_output, reduction="mean", attention_prediction_horizon=h
    )
    att = interp_h["attention"].detach().cpu().numpy().reshape(-1).astype(float)
    enc_att = att[:enc_len]
    if enc_att.shape[0] < enc_len:
        enc_att = np.pad(enc_att, (0, enc_len - enc_att.shape[0]), constant_values=np.nan)
    s = np.nansum(enc_att)
    if s > 0:
        enc_att = enc_att / s
    per_horizon_attn[h] = enc_att

# 总体平均（对 1-7 天预见期求平均）
overall_attn = np.nanmean(np.vstack([per_horizon_attn[h] for h in range(set_prediction_length)]), axis=0)

# 按滞后天数(1..enc_len)组织：lag = enc_len - i  =>  i = enc_len - lag
lag_days = np.arange(1, enc_len + 1)         # 1,2,...,enc_len
idx_for_lag = enc_len - lag_days             # lag=1 -> i=enc_len-1（最近）

# 总体平均注意力表
df_attn_overall = pd.DataFrame({
    "滞后天数": lag_days,
    "注意力权重(总体平均)": overall_attn[idx_for_lag]
})

# 分预见期注意力表
df_attn_by_day = pd.DataFrame({"滞后天数": lag_days})
for h in range(set_prediction_length):
    df_attn_by_day[f"Day_{h + 1}"] = per_horizon_attn[h][idx_for_lag]

print("\n总体平均注意力（前若干滞后天数）：")
print(df_attn_overall.head(10).round(4))

attn_excel_path = os.path.join(output_dir, "attention_lag_analysis.xlsx")
with pd.ExcelWriter(attn_excel_path, engine="openpyxl") as writer:
    df_attn_overall.to_excel(writer, sheet_name="总体平均注意力", index=False)
    df_attn_by_day.to_excel(writer, sheet_name="分预见期注意力", index=False)
print(f"注意力滞后分析已保存: {attn_excel_path}")

print("\n" + "=" * 60)
print("步骤12：保存模型和结果")
print("=" * 60)

zip_path = os.path.join(output_dir, "result_best_model.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zip_model:
    if os.path.exists(best_model_path):
        zip_model.write(
            best_model_path,
            arcname=os.path.relpath(best_model_path, start=file_path)
        )
    if os.path.exists("lightning_logs"):
        for root, dirs, files in os.walk("lightning_logs"):
            for f in files:
                full_path = os.path.join(root, f)
                zip_model.write(
                    full_path,
                    arcname=os.path.relpath(full_path, start=file_path)
                )

print(f"最佳模型已保存为: {zip_path}")

txt_path = os.path.join(output_dir, "result_best_model_path.txt")
with open(txt_path, "w", encoding="utf-8") as txt_file:
    txt_file.write(best_model_path)
print(f"最佳模型路径已保存为: {txt_path}")

print("\n" + "=" * 60)
print("步骤13：测试期逐预见期预报结果与精度输出")
print("=" * 60)

best_model = best_tft

# 内置归一化：predict 与 y[0] 均为原始量纲
predictions_orig = best_model.predict(
    test_dataloader,
    trainer_kwargs=dict(accelerator=USE_ACCELERATOR, devices=1)
).cpu().numpy()

actuals_orig = torch.cat([y[0] for _, y in iter(test_dataloader)]).cpu().numpy()

predictions_orig = predictions_orig.reshape(-1, set_prediction_length)
actuals_orig = actuals_orig.reshape(-1, set_prediction_length)

df_results = pd.DataFrame()
for day in range(set_prediction_length):
    df_results[f"Day_{day + 1}_actual_degC"] = actuals_orig[:, day]
    df_results[f"Day_{day + 1}_predict_degC"] = predictions_orig[:, day]

print("\n测试期逐预见期精度统计（单位°C）：")
summary_rows = []
for day in range(set_prediction_length):
    act = actuals_orig[:, day]
    pred = predictions_orig[:, day]
    mae = float(np.mean(np.abs(act - pred)))
    rmse = float(np.sqrt(mean_squared_error(act, pred)))
    r = safe_corrcoef(act, pred)
    r2 = float(r2_score(act, pred))
    nse = nse_metric(act, pred)
    print(f"  Day {day + 1}: MAE={mae:.4f}°C, RMSE={rmse:.4f}°C, "
          f"R={r:.4f}, R²={r2:.4f}, NSE={nse:.4f}")
    summary_rows.append({
        "预见期": f"Day_{day + 1}",
        "MAE(°C)": round(mae, 4),
        "RMSE(°C)": round(rmse, 4),
        "R": round(r, 4),
        "R²": round(r2, 4),
        "NSE": round(nse, 4)
    })

df_summary = pd.DataFrame(summary_rows)

output_file = "testing_predictions_by_day_TFT.xlsx"
output_file_path = os.path.join(output_dir, output_file)

with pd.ExcelWriter(output_file_path, engine="openpyxl") as writer:
    df_results.to_excel(writer, sheet_name="预报结果", index=False)
    df_summary.to_excel(writer, sheet_name="逐预见期精度", index=False)

print(f"\n测试期预报值已保存为: {output_file_path}")

print("\n" + "=" * 60)
print("步骤13B：训练期/验证期逐预见期预报结果与精度输出")
print("=" * 60)

# 与测试期同一输出口径：均使用非乱序 dataloader（train=False），predict 与 y[0] 均为原始量纲
def export_by_day(dataloader, period_name, out_file_name):
    pred = best_model.predict(
        dataloader,
        trainer_kwargs=dict(accelerator=USE_ACCELERATOR, devices=1)
    ).cpu().numpy()
    act = torch.cat([y[0] for _, y in iter(dataloader)]).cpu().numpy()

    pred = pred.reshape(-1, set_prediction_length)
    act = act.reshape(-1, set_prediction_length)

    df_res = pd.DataFrame()
    for day in range(set_prediction_length):
        df_res[f"Day_{day + 1}_actual_degC"] = act[:, day]
        df_res[f"Day_{day + 1}_predict_degC"] = pred[:, day]

    print(f"\n{period_name}逐预见期精度统计（单位°C）：")
    rows = []
    for day in range(set_prediction_length):
        a = act[:, day]
        p = pred[:, day]
        mae = float(np.mean(np.abs(a - p)))
        rmse = float(np.sqrt(mean_squared_error(a, p)))
        r = safe_corrcoef(a, p)
        r2 = float(r2_score(a, p))
        nse = nse_metric(a, p)
        print(f"  Day {day + 1}: MAE={mae:.4f}°C, RMSE={rmse:.4f}°C, "
              f"R={r:.4f}, R²={r2:.4f}, NSE={nse:.4f}")
        rows.append({
            "预见期": f"Day_{day + 1}",
            "MAE(°C)": round(mae, 4),
            "RMSE(°C)": round(rmse, 4),
            "R": round(r, 4),
            "R²": round(r2, 4),
            "NSE": round(nse, 4)
        })

    df_sum = pd.DataFrame(rows)
    out_path = os.path.join(output_dir, out_file_name)
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        df_res.to_excel(writer, sheet_name="预报结果", index=False)
        df_sum.to_excel(writer, sheet_name="逐预见期精度", index=False)
    print(f"\n{period_name}预报值已保存为: {out_path}")


# 训练期：复用 step8 中已创建的非乱序 train_dataloader_test
output_file_train = "training_predictions_by_day_TFT.xlsx"
export_by_day(train_dataloader_test, "训练期", output_file_train)

# 验证期：val_dataloader 本身即 train=False（非乱序），口径与测试期一致
output_file_val = "validation_predictions_by_day_TFT.xlsx"
export_by_day(val_dataloader, "验证期", output_file_val)

print("\n" + "=" * 60)
print("步骤14：保存归一化参考统计（目标变量训练集均值/标准差，仅供参考）")
print("=" * 60)
# 说明：模型已使用内置 GroupNormalizer 完成标准化/反标准化，
#       此处仅导出训练集目标变量的均值与标准差作为参考记录。
ref_mean = float(data_training[set_target].mean())
ref_std = float(data_training[set_target].std())
df_ref = pd.DataFrame({
    "变量": [set_target],
    "训练集均值": [ref_mean],
    "训练集标准差": [ref_std]
})
ref_path = os.path.join(output_dir, "normalization_reference.xlsx")
df_ref.to_excel(ref_path, index=False)
print(f"目标变量训练集参考统计已保存为: {ref_path}")
print(df_ref)

print("\n" + "=" * 60)
print("Congratulations for success !")
print("=" * 60)
print(f"\n所有输出文件统一保存在文件夹: {output_dir}")
print(f"\n输出文件清单:")
print(f"  1. lr_finder.png                     - 学习率查找曲线")
print(f"  2. scatter_training.png              - 训练期散点图")
print(f"  3. scatter_validation.png            - 验证期散点图")
print(f"  4. scatter_testing.png               - 测试期散点图")
print(f"  5. variable_importance.png           - 变量重要性图")
print(f"  6. variable_selection_weights.xlsx   - 变量权重矩阵(5×30)+总体平均权重")
print(f"  7. attention_lag_analysis.xlsx       - 注意力滞后分析(总体平均/分预见期)")
print(f"  8. result_best_model.zip             - 最佳模型文件")
print(f"  9. result_best_model_path.txt        - 最佳模型路径")
print(f" 10. {output_file} - 测试期逐预见期预报结果+精度")
print(f" 11. {output_file_train} - 训练期逐预见期预报结果+精度")
print(f" 12. {output_file_val} - 验证期逐预见期预报结果+精度")
print(f" 13. normalization_reference.xlsx      - 归一化参考统计")

print("\n" + "=" * 60)
print("步骤15：导出运行元信息（供阶段②桥接脚本推算目标日期）")
print("=" * 60)

run_meta = {
    "data_file": data_file_path,
    "sheet": ARGS.sheet,
    "n_rows": int(len(data)),
    "time_col": str(time_col),
    "encoder_length": int(set_encoder_length),
    "prediction_length": int(set_prediction_length),
    "train_cutoff": int(set_train_cutoff),
    "test_cutoff": int(set_test_cutoff),
    "target": set_target,
    "group_ids": list(set_group_ids),
    "n_val_samples": int(len(validation)),
    "n_test_samples": int(len(testing)),
    "first_date": str(pd.to_datetime(data[time_col].iloc[0]).date()),
    "last_date": str(pd.to_datetime(data[time_col].iloc[-1]).date()),
    "seed": 42,
    "prediction_files": {
        "training": "training_predictions_by_day_TFT.xlsx",
        "validation": "validation_predictions_by_day_TFT.xlsx",
        "testing": "testing_predictions_by_day_TFT.xlsx",
    },
}
meta_path = os.path.join(output_dir, "run_meta.json")
with open(meta_path, "w", encoding="utf-8") as f_meta:
    json.dump(run_meta, f_meta, ensure_ascii=False, indent=2)

print(f"运行元信息已保存: {meta_path}")
print(f"  样本数: 验证期={run_meta['n_val_samples']}  测试期={run_meta['n_test_samples']}")
print(f"  切分点: train_cutoff={run_meta['train_cutoff']}  test_cutoff={run_meta['test_cutoff']}")
print("  下一步: python make_ar_input.py  （把上述预测整理为 CC1–CC7）")
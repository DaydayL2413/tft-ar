# -*- coding: utf-8 -*-
"""
阶段① → 阶段② 的桥接脚本。

把 TFT 导出的逐预见期预测（宽表）整理成 AR 校正所需的 CC1–CC7 工作表。

对应关系（逐值可核对）
---------------------
    Observed   = Day_k_actual_degC
    Forecasted = Day_k_predict_degC
    Time       = 第 (min_prediction_idx + i + k - 1) 行的日期

其中 i 为样本序号，k 为预见期（1–7 天）；日期由原始数据表按行号映射得到，
因此即使日历上存在空档（如验证期末尾丢弃的样本），也不会错位。

输入来源
--------
默认读取 `outputs/tft/`（`TFT.py` 本次运行的产物）；也可用 `--val` / `--test`
直接指定两份预测文件。脚本不会在文件缺失时静默改用别处的结果。

用法
----
    python make_ar_input.py
    python make_ar_input.py --val a.xlsx --test b.xlsx
    python make_ar_input.py --verify path/to/TFT-AR-SR.xlsx   # 逐值比对
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

SHEET_NAME = "预报结果"
OUT_SHEET_PREFIX = "CC"

PRED_VAL = "validation_predictions_by_day_TFT.xlsx"
PRED_TEST = "testing_predictions_by_day_TFT.xlsx"

SOURCE_LABEL = {
    "tft": "本次运行生成的结果（TFT.py 输出）",
    "manual": "命令行显式指定的文件",
}


def parse_args():
    p = argparse.ArgumentParser(
        description="把 TFT 的逐预见期预测整理为 AR 校正的输入表（CC1–CC7）")
    p.add_argument("--out-tft", default=os.path.join("outputs", "tft"),
                   help="TFT.py 的输出目录（默认 outputs/tft）")
    p.add_argument("--val", default=None, help="手动指定验证期预测文件（与 --test 同时给出）")
    p.add_argument("--test", default=None, help="手动指定测试期预测文件（与 --val 同时给出）")
    p.add_argument("--data", default=os.path.join("data", "CT-YC.xlsx"),
                   help="原始数据 xlsx（提供 time_index → 日期的映射）")
    p.add_argument("--sheet", default="data", help="原始数据的工作表名")
    p.add_argument("--meta", default=None,
                   help="run_meta.json；缺省时在预测文件同目录查找，再退回命令行参数")
    p.add_argument("--train-cutoff", type=int, default=3652, help="训练集截止 time_index")
    p.add_argument("--test-cutoff", type=int, default=4382, help="测试集起始前的 time_index")
    p.add_argument("--out", default=os.path.join("outputs", "ar_input", "TFT-AR-SR.xlsx"),
                   help="输出文件")
    p.add_argument("--verify", default=None,
                   help="可选：与一份已有的 CC1–CC7 表逐值比对，输出最大偏差")
    p.add_argument("--tol", type=float, default=1e-6, help="比对容差")
    return p.parse_args()


def files_in(directory):
    """目录下 val/test 两个预测文件都存在时返回路径对，否则返回 None。"""
    val = os.path.join(directory, PRED_VAL)
    test = os.path.join(directory, PRED_TEST)
    if os.path.exists(val) and os.path.exists(test):
        return val, test
    return None


def resolve_source(args):
    """决定本次到底读哪一份预测结果，返回 (val, test, 来源标签)。"""
    if args.val or args.test:
        if not (args.val and args.test):
            sys.exit("[错误] --val 与 --test 必须同时给出")
        for f in (args.val, args.test):
            if not os.path.exists(f):
                sys.exit(f"[错误] 文件不存在：{f}")
        return args.val, args.test, "manual"

    got = files_in(args.out_tft)
    if not got:
        sys.exit(
            f"[错误] {args.out_tft} 下没有预测结果：{PRED_VAL} / {PRED_TEST}\n"
            f"      请先运行训练：python TFT.py（或 python run_all.py）\n"
            f"      若只想验证阶段②，请用 --val / --test 显式指定两份预测文件")
    return got[0], got[1], "tft"


def describe_file(path, tag):
    df = pd.read_excel(path, sheet_name=SHEET_NAME)
    size = os.path.getsize(path) / 1024
    mtime = pd.Timestamp(os.path.getmtime(path), unit="s", tz="Asia/Shanghai")
    print(f"      {tag}期: {path}  ({size:.0f} KB, 修改于 {mtime:%Y-%m-%d %H:%M}, 样本 {len(df)})")
    return df


def find_meta(args, val_path):
    """定位并读取 run_meta.json；找不到时返回空字典。"""
    for cand in (args.meta,
                 os.path.join(os.path.dirname(os.path.abspath(val_path)), "run_meta.json")):
        if cand and os.path.exists(cand):
            with open(cand, encoding="utf-8") as f:
                meta = json.load(f)
            print(f"[meta] 已读取 {cand}")
            return meta
    print("[meta] 未找到 run_meta.json，改用命令行参数或默认值推导时间索引")
    return {}


def check_meta_consistent(meta, n_val, n_test, n_rows):
    """run_meta 与实际输入文件必须对得上，否则日期映射一定错位。"""
    problems = []
    if "n_val_samples" in meta and int(meta["n_val_samples"]) != n_val:
        problems.append(f"验证期样本数：run_meta={meta['n_val_samples']}  实际文件={n_val}")
    if "n_test_samples" in meta and int(meta["n_test_samples"]) != n_test:
        problems.append(f"测试期样本数：run_meta={meta['n_test_samples']}  实际文件={n_test}")
    if problems:
        sys.exit("[错误] 预测文件与 run_meta.json 不属于同一次运行：\n        "
                 + "\n        ".join(problems)
                 + "\n      请确认没有混用示例文件与本次训练结果。")
    if "n_rows" in meta and int(meta["n_rows"]) != n_rows:
        print(f"[警告] run_meta 记录的数据行数 {meta['n_rows']} 与当前数据文件 {n_rows} 不一致，"
              f"请确认 --data 指向训练时使用的同一份数据")


def lead_columns(columns):
    """从宽表列名中提取预见期序号集合，并校验成对出现。"""
    actual, predict = set(), set()
    for c in columns:
        m = re.match(r"Day_(\d+)_actual_degC$", str(c))
        if m:
            actual.add(int(m.group(1)))
            continue
        m = re.match(r"Day_(\d+)_predict_degC$", str(c))
        if m:
            predict.add(int(m.group(1)))
    missing = actual.symmetric_difference(predict)
    if missing:
        raise ValueError(f"预测文件中 actual / predict 列不成对：{sorted(missing)}")
    if not actual:
        raise ValueError("预测文件中未找到 Day_k_actual_degC 列，请确认输入文件是否正确")
    return sorted(actual)


def check_sample_count(n_rows, min_pred_idx, last_allowed_idx, pred_len, n_samples, tag):
    """样本数是否与「逐日连续、步长 1」的假设相符。"""
    n_expected = (last_allowed_idx - min_pred_idx + 1) - pred_len + 1
    if n_expected != n_samples:
        print(f"[警告] {tag}：样本数 {n_samples} 与预期 {n_expected} 不一致，"
              f"说明存在被丢弃的窗口，日期映射可能错位")
        return False
    return True


def main():
    args = parse_args()
    val_path, test_path, source = resolve_source(args)

    print("=" * 72)
    print(f"[来源] {SOURCE_LABEL[source]}")
    val = describe_file(val_path, "验证")
    test = describe_file(test_path, "测试")
    print("=" * 72)

    meta = find_meta(args, val_path)
    train_cutoff = int(meta.get("train_cutoff", args.train_cutoff))
    test_cutoff = int(meta.get("test_cutoff", args.test_cutoff))

    data = pd.read_excel(args.data, sheet_name=args.sheet, header=0)
    if data.shape[1] < 1:
        raise ValueError("原始数据为空")
    dates = pd.to_datetime(data.iloc[:, 0], errors="coerce").reset_index(drop=True)
    if dates.isna().any():
        raise ValueError("原始数据第一列存在无法解析的日期")
    n_rows = len(dates)
    print(f"[data] {args.data}  行数={n_rows}  "
          f"时间范围={dates.iloc[0].date()} ~ {dates.iloc[-1].date()}")

    check_meta_consistent(meta, len(val), len(test), n_rows)

    if source == "tft":
        for f in (val_path, test_path):
            if os.path.getmtime(f) < os.path.getmtime(args.data):
                print(f"[提示] {f} 的修改时间早于数据文件，若非刻意如此，建议重新训练后再转换")

    leads = lead_columns(val.columns)
    if leads != lead_columns(test.columns):
        raise ValueError("验证期与测试期的预见期列不一致")
    pred_len = max(leads)
    print(f"[pred] 验证期样本={len(val)}  测试期样本={len(test)}  预见期={leads}")

    min_pred_val = train_cutoff
    min_pred_test = test_cutoff + 1

    ok = check_sample_count(n_rows, min_pred_val, test_cutoff, pred_len, len(val), "验证期")
    ok &= check_sample_count(n_rows, min_pred_test, n_rows - 1, pred_len, len(test), "测试期")
    if not ok:
        print("[警告] 请核对 --train-cutoff / --test-cutoff 是否与训练时一致")

    frames = {}
    for k in leads:
        idx_val = min_pred_val + np.arange(len(val)) + (k - 1)
        idx_test = min_pred_test + np.arange(len(test)) + (k - 1)
        if idx_val.max() >= n_rows or idx_test.max() >= n_rows:
            raise ValueError(f"CC{k}: 时间索引越界（最大 {max(idx_val.max(), idx_test.max())} ≥ 行数 {n_rows}）")

        time_col = pd.concat([pd.Series(dates.iloc[idx_val].values),
                              pd.Series(dates.iloc[idx_test].values)],
                             ignore_index=True).dt.normalize()
        obs = np.concatenate([val[f"Day_{k}_actual_degC"].to_numpy(float),
                              test[f"Day_{k}_actual_degC"].to_numpy(float)])
        fc = np.concatenate([val[f"Day_{k}_predict_degC"].to_numpy(float),
                             test[f"Day_{k}_predict_degC"].to_numpy(float)])
        frames[f"{OUT_SHEET_PREFIX}{k}"] = pd.DataFrame(
            {"Time": time_col, "Observed": obs, "Forecasted": fc})

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with pd.ExcelWriter(args.out, engine="openpyxl") as writer:
        for name, df in frames.items():
            df.to_excel(writer, sheet_name=name, index=False)

    print(f"\n[输出] {args.out}   （来源：{SOURCE_LABEL[source]}）")
    print(f"{'表':<6}{'行数':>6}{'起':>13}{'止':>13}{'缺失日期':>10}")
    for name, df in frames.items():
        span = (df["Time"].iloc[-1] - df["Time"].iloc[0]).days + 1
        print(f"{name:<6}{len(df):>6}{str(df['Time'].iloc[0].date()):>13}"
              f"{str(df['Time'].iloc[-1].date()):>13}{span - len(df):>10}")

    if args.verify:
        compare_with_reference(frames, args.verify, args.tol)


def compare_with_reference(frames, ref_path, tol):
    """与已有的 CC1–CC7 表逐值比对，用于证明转换关系正确。"""
    print(f"\n[校验] 与参照表逐值比对：{ref_path}")
    ref_sheets = pd.ExcelFile(ref_path).sheet_names
    all_pass = True
    print(f"{'表':<6}{'行数一致':>9}{'日期差异':>10}{'Observed偏差':>16}{'Forecasted偏差':>17}")
    for name, df in frames.items():
        if name not in ref_sheets:
            print(f"{name:<6}  参照表中不存在该工作表")
            all_pass = False
            continue
        ref = pd.read_excel(ref_path, sheet_name=name)
        same_len = len(ref) == len(df)
        if not same_len:
            print(f"{name:<6}{'否':>9}  行数 {len(df)} vs {len(ref)}")
            all_pass = False
            continue
        d_time = int((pd.to_datetime(ref["Time"]).to_numpy() != df["Time"].to_numpy()).sum())
        d_obs = float(np.nanmax(np.abs(ref["Observed"].to_numpy(float) - df["Observed"].to_numpy(float))))
        d_fc = float(np.nanmax(np.abs(ref["Forecasted"].to_numpy(float) - df["Forecasted"].to_numpy(float))))
        all_pass &= (d_time == 0 and d_obs <= tol and d_fc <= tol)
        print(f"{name:<6}{'是':>9}{d_time:>10}{d_obs:>16.3e}{d_fc:>17.3e}")
    print("校验结果：" + ("全部一致 ✅" if all_pass else "存在差异 ❌"))


if __name__ == "__main__":
    main()

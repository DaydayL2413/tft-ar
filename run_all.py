# -*- coding: utf-8 -*-
"""
一键串联三个阶段：

    ① TFT.py            训练 + 预测，导出逐预见期结果（耗时取决于硬件）
    ② make_ar_input.py  把结果整理成 AR 校正的输入表（CC1–CC7）
    ③ TFT-AR.py         残差自回归校正与精度对比

用法
----
    python run_all.py                 # 完整流程，读 data/CT-YC.xlsx（需自备，不随仓库发布）
    python run_all.py --demo          # 用 data/demo 的四年子集跑通全链路
    python run_all.py --skip-tft      # 跳过训练，用已有的 outputs/tft 结果

`--demo` 会一并切换数据文件、切分点、AR 的训练/测试年份与输出目录，
因此演示结果写在 outputs/demo/ 下，不会覆盖完整数据产生的 outputs/tft。

子集只有 2010–2013，跑出的精度不可与论文表 1–2 的数值对比。
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

# 演示模式：四年真实子集，能切出 训练/验证/测试 三段且满足年份划分
DEMO = {
    "data": os.path.join("data", "demo", "demo_input.xlsx"),
    "train_cutoff": 730,      # 2010-01-01 ~ 2011-12-31
    "test_cutoff": 1095,      # 验证 2012 全年，测试 2013 全年
    "train_years": "2012",
    "test_years": "2013",
    "out_tft": os.path.join("outputs", "demo", "tft"),
    "ar_input": os.path.join("outputs", "demo", "ar_input", "TFT-AR-SR.xlsx"),
    "ar_out": os.path.join("outputs", "demo", "ar", "TFT-AR-SR_Results.xlsx"),
}


def parse_args():
    p = argparse.ArgumentParser(description="TFT → 桥接 → AR 校正 一键运行")
    p.add_argument("--data", default=os.path.join("data", "CT-YC.xlsx"))
    p.add_argument("--sheet", default="data")
    p.add_argument("--out-tft", default=os.path.join("outputs", "tft"))
    p.add_argument("--ar-input", default=os.path.join("outputs", "ar_input", "TFT-AR-SR.xlsx"))
    p.add_argument("--ar-out", default=os.path.join("outputs", "ar", "TFT-AR-SR_Results.xlsx"))
    p.add_argument("--train-cutoff", type=int, default=3652, help="训练集截止 time_index")
    p.add_argument("--test-cutoff", type=int, default=4382, help="验证集截止 time_index")
    p.add_argument("--train-years", default="2020,2021", help="AR 拟合年份，逗号分隔")
    p.add_argument("--test-years", default="2022,2023,2024", help="AR 检验年份，逗号分隔")
    p.add_argument("--skip-tft", action="store_true", help="跳过 TFT 训练阶段")
    p.add_argument("--demo", action="store_true",
                   help="用 data/demo 的四年子集跑通全链路（自动设定数据、切分点与输出目录）")
    args = p.parse_args()

    if args.demo:
        for key, value in DEMO.items():
            setattr(args, key, value)
    return args


def banner(text):
    print("\n" + "=" * 72)
    print(text)
    print("=" * 72, flush=True)


def run(cmd, desc):
    banner(desc)
    print(" ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, cwd=ROOT, check=True)
    print(f"—— 完成，用时 {time.time() - t0:.1f}s", flush=True)


def main():
    args = parse_args()

    val = os.path.join(args.out_tft, "validation_predictions_by_day_TFT.xlsx")
    test = os.path.join(args.out_tft, "testing_predictions_by_day_TFT.xlsx")

    if args.demo:
        banner("演示模式：data/demo 四年子集（2010–2013）")
        print("  子集仅用于验证流程可执行，精度不可与论文数值对比\n", flush=True)

    if not args.skip_tft:
        run([PY, "TFT.py",
             "--data", args.data, "--sheet", args.sheet, "--out", args.out_tft,
             "--train-cutoff", str(args.train_cutoff), "--test-cutoff", str(args.test_cutoff)],
            "阶段① TFT：训练、评估与结果导出")
    else:
        banner("阶段① 已跳过（--skip-tft）")
        for f in (val, test):
            if not os.path.exists(os.path.join(ROOT, f)):
                sys.exit(f"缺少预测文件：{f}\n先运行 `python run_all.py`"
                         f"（或用 `python run_all.py --demo` 直接跑通）")

    run([PY, "make_ar_input.py",
         "--out-tft", args.out_tft,
         "--data", args.data, "--sheet", args.sheet,
         "--out", args.ar_input],
        "阶段② 桥接：TFT 结果 → CC1–CC7")

    run([PY, "TFT-AR.py",
         "--input", args.ar_input, "--out", args.ar_out,
         "--train-years", args.train_years, "--test-years", args.test_years],
        "阶段③ AR：残差自回归校正")

    banner("全部完成")
    print(f"  数据        : {args.data}")
    print(f"  TFT 结果    : {args.out_tft}")
    print(f"  AR 输入     : {args.ar_input}")
    print(f"  AR 结果     : {args.ar_out}")


if __name__ == "__main__":
    main()

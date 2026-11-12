# -*- coding: utf-8 -*-
import argparse
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import hydroeval as he
from permetrics.regression import RegressionMetric

warnings.filterwarnings('ignore', category=FutureWarning)

# ===================== 参数 =====================
def _parse_args():
    ap = argparse.ArgumentParser(description="阶段②：TFT 残差自回归校正")
    ap.add_argument("--input", default=os.path.join("outputs", "ar_input", "TFT-AR-SR.xlsx"),
                    help="make_ar_input.py 生成的 CC1–CC7 工作表")
    ap.add_argument("--out", default=os.path.join("outputs", "ar", "TFT-AR-SR_Results.xlsx"),
                    help="输出文件")
    ap.add_argument("--train-years", default="2020,2021", help="训练年份，逗号分隔")
    ap.add_argument("--test-years", default="2022,2023,2024", help="测试年份，逗号分隔")
    return ap.parse_args()


ARGS = _parse_args()
file_path = ARGS.input
save_path = ARGS.out
os.makedirs(os.path.dirname(os.path.abspath(save_path)) or ".", exist_ok=True)
sheets      = ['CC1', 'CC2', 'CC3', 'CC4', 'CC5', 'CC6', 'CC7']
LEAD_MAP    = {'CC1': 1, 'CC2': 2, 'CC3': 3, 'CC4': 4, 'CC5': 5, 'CC6': 6, 'CC7': 7}
REF_SHEET   = 'CC1'      # 统一分界行号以该表为准
LEAD1_SHEET = 'CC1'      # 提供 ε_1 因子

SPLIT_MODE  = 'year'     # 'year' 按年份数行数；'row' 直接给行号
TRAIN_YEARS = [int(y) for y in ARGS.train_years.split(',') if y.strip()]
TEST_YEARS  = [int(y) for y in ARGS.test_years.split(',') if y.strip()]
TRAIN_ROWS  = 725        # SPLIT_MODE='row' 时生效

USE_INTERCEPT = True
RPE_PER_YEAR  = True
CRITERION     = 'BIC'    # 'AIC' / 'BIC' / 'CV'
MAX_P         = 5        # φ 阶数上限
MAX_Q         = 3        # ψ 阶数上限
CV_FIT_RATIO  = 2 / 3
ISSUE_OFFSET  = 0

DAY = pd.Timedelta(days=1)
SUBSCRIPT = '₀₁₂₃₄₅₆₇₈₉'
METRIC_ORDER = ['MeanAE', 'MaxAE', 'RMSE', 'Pearson_R', 'R2', 'NSE', 'KGE', 'RPE(%)']


# ===================== 指标 =====================
def peak_relative_error(times, obs, pred):
    """RPE：各年实测峰值日上的相对误差，按 RPE_PER_YEAR 决定逐年取峰还是全局取峰。"""
    df = pd.DataFrame({'t': pd.to_datetime(pd.Series(times).values),
                       'obs': np.asarray(obs, float),
                       'pred': np.asarray(pred, float)}).dropna().reset_index(drop=True)
    if df.empty:
        return np.nan
    if RPE_PER_YEAR:
        idx = [g['obs'].idxmax() for _, g in df.groupby(df['t'].dt.year)]
    else:
        idx = [df['obs'].idxmax()]
    sel = df.loc[sorted(set(idx))]
    nz = sel['obs'].abs() > 1e-8
    if not nz.any():
        return np.nan
    rel = (sel.loc[nz, 'obs'] - sel.loc[nz, 'pred']).abs() / sel.loc[nz, 'obs'].abs()
    return round(float(rel.mean()) * 100, 4)


def calc_metrics(observation, regression, times):
    observation = np.asarray(observation, float)
    regression = np.asarray(regression, float)
    ok = ~(np.isnan(observation) | np.isnan(regression))
    obs, reg, tim = observation[ok], regression[ok], np.asarray(times)[ok]
    if len(obs) == 0:
        return {m: np.nan for m in METRIC_ORDER}
    return {
        'MeanAE': round(mean_absolute_error(obs, reg), 4),
        'MaxAE': round(float(np.max(np.abs(obs - reg))), 4),
        'RMSE': round(float(np.sqrt(mean_squared_error(obs, reg))), 4),
        'Pearson_R': round(float(np.corrcoef(obs, reg)[0, 1]), 4),
        'R2': round(r2_score(obs, reg), 4),
        'NSE': round(float(he.evaluator(he.nse, reg, obs)[0]), 4),
        'KGE': round(float(RegressionMetric(obs, reg).kling_gupta_efficiency()), 4),
        'RPE(%)': peak_relative_error(tim, obs, reg),
    }


# ===================== 读数据：按目标日期建索引 =====================
raw, err_by_date, obs_by_date = {}, {}, {}
for sn in sheets:
    d = pd.read_excel(file_path, sheet_name=sn)
    d['Time'] = pd.to_datetime(d['Time']).dt.normalize()
    d['Observed'] = d['Observed'].astype(float)
    d['Forecasted'] = d['Forecasted'].astype(float)
    d = d.sort_values('Time').reset_index(drop=True)
    raw[sn] = d
    idx = pd.DatetimeIndex(d['Time'].values)
    e = pd.Series((d['Observed'] - d['Forecasted']).values, index=idx)
    o = pd.Series(d['Observed'].values, index=idx)
    err_by_date[sn] = e[~e.index.duplicated(keep='first')].sort_index()
    obs_by_date[sn] = o[~o.index.duplicated(keep='first')].sort_index()


def get_err(sn, dates):
    """按目标日期取误差；缺失返回 NaN，不会错位到相邻日期。"""
    return err_by_date[sn].reindex(pd.DatetimeIndex(dates)).to_numpy(dtype=float)


# ---------- 对齐自检 ----------
N_TOTAL = len(raw[REF_SHEET])
ref_time = raw[REF_SHEET]['Time']
print("【对齐自检】")
for sn in sheets:
    if len(raw[sn]) != N_TOTAL:
        print(f"  ⚠ {sn} 行数 {len(raw[sn])} 与 {REF_SHEET} 的 {N_TOTAL} 不一致")
    shift = (raw[sn]['Time'].iloc[0] - ref_time.iloc[0]).days
    exp = LEAD_MAP[sn] - LEAD_MAP[REF_SHEET]
    if shift != exp:
        print(f"  ⚠ {sn} 起始日相对 {REF_SHEET} 平移 {shift} 天，期望 {exp} 天")
    off = (raw[sn]['Time'] - ref_time).dt.days
    if not (off == exp).all():
        print(f"  ⚠ {sn} 有 {int((off != exp).sum())} 行发布时刻不对齐")
for sn in sheets[1:]:
    common = obs_by_date[REF_SHEET].index.intersection(obs_by_date[sn].index)
    if len(common) == 0:
        print(f"  ⚠ {sn} 与 {REF_SHEET} 无共同日期")
    elif np.nanmax(np.abs(obs_by_date[REF_SHEET].loc[common].values
                          - obs_by_date[sn].loc[common].values)) > 1e-6:
        print(f"  ⚠ {sn} 与 {REF_SHEET} 在共同日期上 Observed 不一致")
gap = ref_time.diff().dt.days
for i in np.where(gap.values > 1)[0]:
    print(f"  · {REF_SHEET} 日期断档：{ref_time.iloc[i-1].date()} → {ref_time.iloc[i].date()}"
          f"（缺 {int(gap.iloc[i]) - 1} 天，该处附近保持原预报）")
print("  完成")

# ---------- 统一分界行号 ----------
if SPLIT_MODE == 'row':
    SPLIT_IDX = int(TRAIN_ROWS)
elif SPLIT_MODE == 'year':
    SPLIT_IDX = int(ref_time.dt.year.isin(TRAIN_YEARS).sum())
else:
    raise ValueError("SPLIT_MODE 只能是 'row' / 'year'")
if not 0 < SPLIT_IDX < N_TOTAL:
    raise ValueError(f"SPLIT_IDX={SPLIT_IDX} 越界，数据共 {N_TOTAL} 行")

print(f"\n【年份切分核对】训练年 {TRAIN_YEARS}，测试年 {TEST_YEARS}")
for sn in sheets:
    yr = raw[sn]['Time'].dt.year
    bad_tr = int((~yr[:SPLIT_IDX].isin(TRAIN_YEARS)).sum())
    bad_te = int((~yr[SPLIT_IDX:].isin(TEST_YEARS)).sum())
    flag = '' if bad_tr == 0 and bad_te == 0 else f"  ⚠ 训练段混入 {bad_tr} 行 / 测试段混入 {bad_te} 行"
    print(f"  {sn}: 训练 {raw[sn]['Time'].iloc[0].date()}~{raw[sn]['Time'].iloc[SPLIT_IDX-1].date()}"
          f" | 测试 {raw[sn]['Time'].iloc[SPLIT_IDX].date()}~{raw[sn]['Time'].iloc[-1].date()}{flag}")

print(f"\n【划分】训练 第 0~{SPLIT_IDX-1} 行（{SPLIT_IDX} 行），"
      f"测试 第 {SPLIT_IDX}~{N_TOTAL-1} 行（{N_TOTAL-SPLIT_IDX} 行）")
print(f"【定阶】{CRITERION}，MAX_P={MAX_P}，MAX_Q={MAX_Q}\n")


# ===================== 设计矩阵 =====================
def build_design(sn, k, p, q, target_dates, check=True):
    """
    发布日 issue = 目标日 - k - ISSUE_OFFSET
    φ 部分：ε_k(issue), ε_k(issue-1), ...
    ψ 部分：ε_1(issue), ε_1(issue-1), ...
    """
    tgt = pd.DatetimeIndex(target_dates)
    issue = tgt - (k + ISSUE_OFFSET) * DAY
    ek, e1 = f'ε{SUBSCRIPT[k]}', 'ε₁'
    cols, names = [], []
    for j in range(p):
        cols.append(get_err(sn, issue - j * DAY))
        names.append(f'{ek}(t-{j})' if j else f'{ek}(t)')
    for m in range(q):
        cols.append(get_err(LEAD1_SHEET, issue - m * DAY))
        names.append(f'{e1}(t-{m})' if m else f'{e1}(t)')
    if check:
        assert bool((issue < tgt).all()), "因果性检查失败：发布日未早于目标日"
    n = len(tgt)
    if USE_INTERCEPT:
        X = np.column_stack([np.ones(n)] + cols) if cols else np.ones((n, 1))
        names = ['c'] + names
    else:
        X = np.column_stack(cols)
    return X, get_err(sn, tgt), names


def _solve(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def _inner_split(m, ncol):
    """训练期内部时序切分点；样本不足返回 None。"""
    n1 = int(m * CV_FIT_RATIO)
    if n1 < ncol + 5 or m - n1 < 10:
        return None
    return n1


def score_candidate(X, y):
    m = len(y)
    if CRITERION == 'CV':
        n1 = _inner_split(m, X.shape[1])
        if n1 is None:
            return np.inf
        return float(np.sqrt(np.mean((y[n1:] - X[n1:] @ _solve(X[:n1], y[:n1])) ** 2)))
    npar = X.shape[1] + 1                      # 系数 + σ²
    if m <= npar + 2:
        return np.inf
    rss = float(np.sum((y - X @ _solve(X, y)) ** 2))
    if rss <= 0:
        return np.inf
    return m * np.log(rss / m) + (2 * npar if CRITERION == 'AIC' else np.log(m) * npar)


def inner_val_rmse(X, y):
    """训练期内部时序切分的样本外 RMSE，不接触测试期。"""
    n1 = _inner_split(len(y), X.shape[1])
    if n1 is None:
        return np.nan
    return float(np.sqrt(np.mean((y[n1:] - X[n1:] @ _solve(X[:n1], y[:n1])) ** 2)))


def fit_model(sn, k, p_grid, q_grid, train_tgt, all_tgt, forecasted, test_slice):
    # 用最大滞后构造公共样本，保证各候选被解释样本一致、准则可比
    Xm, ym, _ = build_design(sn, k, max(p_grid), max(q_grid), train_tgt)
    ok = np.isfinite(Xm).all(axis=1) & np.isfinite(ym)
    tgt_c = pd.DatetimeIndex(train_tgt)[ok]
    if len(tgt_c) < 30:
        raise RuntimeError(f"{sn}: 训练期公共有效样本仅 {len(tgt_c)} 条，无法定阶")

    grid = [(p, q, score_candidate(*build_design(sn, k, p, q, tgt_c, check=False)[:2]))
            for p in p_grid for q in q_grid if not (p == 0 and q == 0)]
    bp, bq, bscore = min(grid, key=lambda z: z[2])

    # 选定阶数后在各自可用的全部训练样本上重新拟合
    Xf, yf, names = build_design(sn, k, bp, bq, train_tgt)
    okf = np.isfinite(Xf).all(axis=1) & np.isfinite(yf)
    beta = _solve(Xf[okf], yf[okf])
    Xv, yv, _ = build_design(sn, k, bp, bq, tgt_c, check=False)

    # 全序列校正：因子凑不齐的行保留原预报
    Xa, _, _ = build_design(sn, k, bp, bq, all_tgt)
    oka = np.isfinite(Xa).all(axis=1) & np.isfinite(forecasted)
    corrected = forecasted.copy()
    corrected[oka] = forecasted[oka] + Xa[oka] @ beta

    return {'p': bp, 'q': bq, 'score': bscore, 'beta': beta, 'names': names,
            'n_fit': int(okf.sum()), 'n_select': len(tgt_c),
            'inner_rmse': inner_val_rmse(Xv, yv),
            'corrected': corrected,
            'n_corrected': int(oka.sum()),
            'n_corrected_test': int(oka[test_slice].sum())}


def eq_str(beta, names, k):
    return f"ε̂(t+{k}) = " + " ".join(
        f"{b:+.4f}" if nm == 'c' else f"{b:+.4f}·{nm}" for b, nm in zip(beta, names))


# ===================== 主流程 =====================
order_rows = []
pre_cols, post_cols, series_blocks = {}, {}, []

for sn in sheets:
    d, k = raw[sn], LEAD_MAP[sn]
    time = d['Time']
    all_tgt = pd.DatetimeIndex(time.values)
    observed, forecasted = d['Observed'].values, d['Forecasted'].values
    train_tgt = all_tgt[:SPLIT_IDX]
    issue_dates = all_tgt - (k + ISSUE_OFFSET) * DAY
    set_label = np.where(np.arange(len(d)) < SPLIT_IDX, '训练期', '测试期')
    te = slice(SPLIT_IDX, None)

    # k=1：ψ 与 φ 共线，q 只能取 0
    q_grid = [0] if k == 1 else range(1, MAX_Q + 1)
    r = fit_model(sn, k, range(1, MAX_P + 1), q_grid,
                  train_tgt, all_tgt, forecasted, te)

    m_pre = calc_metrics(observed[te], forecasted[te], time.values[te])
    m_post = calc_metrics(observed[te], r['corrected'][te], time.values[te])
    pre_cols[sn] = [m_pre[m] for m in METRIC_ORDER]
    post_cols[sn] = [m_post[m] for m in METRIC_ORDER]

    row = {'Lead': sn, '预见期k(天)': k,
           '训练期行数': SPLIT_IDX, '测试期行数': N_TOTAL - SPLIT_IDX,
           '训练期起止': f"{time.iloc[0].date()}~{time.iloc[SPLIT_IDX-1].date()}",
           '测试期起止': f"{time.iloc[SPLIT_IDX].date()}~{time.iloc[-1].date()}",
           '定阶准则': CRITERION, '准则值': round(float(r['score']), 4),
           '定阶样本数': r['n_select'], '建模样本数': r['n_fit'],
           '最优阶数p(φ)': r['p'], '最优阶数q(ψ)': r['q'],
           '内验证RMSE': round(float(r['inner_rmse']), 4)
           if np.isfinite(r['inner_rmse']) else np.nan,
           '实际校正行数': r['n_corrected'],
           '测试期校正行数': r['n_corrected_test']}
    beta = np.asarray(r['beta'], float)
    off = 1 if USE_INTERCEPT else 0
    if USE_INTERCEPT:
        row['常数项c'] = round(float(beta[0]), 6)
    for j in range(r['p']):
        row[f'φ{j+1}'] = round(float(beta[off + j]), 6)
    for m in range(r['q']):
        row[f'ψ{m+1}'] = round(float(beta[off + r['p'] + m]), 6)
    row['方程'] = eq_str(r['beta'], r['names'], k)
    row['校正公式'] = f"T_corr(t+{k}) = T_TFT(t+{k}) + ε̂(t+{k}|t)"
    row['备注'] = 'k=1：ψ 与 φ 共线，取 q=0' if k == 1 else ''
    order_rows.append(row)

    series_blocks.append(pd.DataFrame({
        f'{sn}_Time': all_tgt,
        f'{sn}_IssueTime': issue_dates,
        f'{sn}_Set': set_label,
        f'{sn}_Observed': observed,
        f'{sn}_校正前': forecasted,
        f'{sn}_校正后': r['corrected'],
    }))

    print(f"[{sn}] k={k}  p={r['p']}, q={r['q']}  "
          f"RMSE {m_pre['RMSE']}→{m_post['RMSE']}  "
          f"测试期校正 {r['n_corrected_test']}/{N_TOTAL - SPLIT_IDX} 行")

# ===================== 输出 =====================
HEAD = ['Lead', '预见期k(天)', '训练期行数', '测试期行数', '训练期起止', '测试期起止',
        '定阶准则', '准则值', '定阶样本数', '建模样本数', '最优阶数p(φ)', '最优阶数q(ψ)',
        '内验证RMSE', '实际校正行数', '测试期校正行数', '常数项c']
TAIL = ['方程', '校正公式', '备注']

with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
    od = pd.DataFrame(order_rows)
    ph = sorted([c for c in od.columns if c.startswith('φ')], key=lambda s: int(s[1:]))
    ps = sorted([c for c in od.columns if c.startswith('ψ')], key=lambda s: int(s[1:]))
    od = od.reindex(columns=[c for c in HEAD if c in od.columns] + ph + ps + TAIL)
    od.to_excel(writer, sheet_name='最优阶数', index=False)

    for dct, name in ((pre_cols, '校正前'), (post_cols, '校正后')):
        df = pd.DataFrame(dct, index=METRIC_ORDER).reindex(columns=sheets)
        df.index.name = f'指标({name})'
        df.to_excel(writer, sheet_name=f'指标_{name}')

    pd.concat(series_blocks, axis=1).to_excel(writer, sheet_name='校正序列', index=False)

print("\n===== 最优阶数 =====")
print("  " + "  ".join(f"{r['Lead']}(p={r['最优阶数p(φ)']},q={r['最优阶数q(ψ)']})"
                       for r in order_rows))

_test_span = f"{TEST_YEARS[0]}—{TEST_YEARS[-1]}" if len(TEST_YEARS) > 1 else str(TEST_YEARS[0])
print(f"\n===== 测试期({_test_span}) RMSE 校正前 → 校正后 =====")
i = METRIC_ORDER.index('RMSE')
for sn in sheets:
    a, b = pre_cols[sn][i], post_cols[sn][i]
    print(f"  {sn}: {a} → {b}  ({(a - b) / a * 100:+.2f}%)")

print(f"\n文件已保存：{save_path}")
"""
Q-Commerce Demand Planning & Stock Optimization Pipeline
- Data Preparation, Cleaning, EDA, Trend/Seasonality/Outlier & Root Cause Analysis
- Feature Engineering & 5 Forecasting Models per Category:
  Linear Regression, Decomposition Moving Average (DMA), Prophet, XGBoost, SARIMA
- Chronological Train/Test Split (Jan-Jun 2022 Train / Jul 2022 Test)
- Evaluation: MAPE, MAE, RMSE
- August 2022 Weekly & Monthly Forecast (Refit on Full Jan-Jul 2022)
- Category-Specific Safety Stock (SS), Reorder Point (ROP), and Hub A-E Stock Allocation
"""
import warnings
warnings.filterwarnings("ignore")
import logging
logging.getLogger('prophet').setLevel(logging.ERROR)
logging.getLogger('cmdstanpy').setLevel(logging.ERROR)

import json
import math
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from xgboost import XGBRegressor
from prophet import Prophet

EXCEL_PATH = Path('/home/antigravity/upload/1784053e-1894-409b-bf37-db19ea5c09fa/Demand_Planning_Analysis_(Data).xlsx')
OUT_JSON = Path('/home/antigravity/qcommerce-demand-planning/analysis/forecast_results.json')

# 1. Inspect raw XML rows (to document trailing empty formatted rows)
with zipfile.ZipFile(EXCEL_PATH) as z:
    ws_xml = ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
    ns_m = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    raw_xml_rows = len(ws_xml.findall(f'.//{ns_m}row')) - 1  # minus header

df_raw = pd.read_excel(EXCEL_PATH, sheet_name='Final Weekly View')
df = df_raw.dropna(how='all').copy()
df['Month_dt'] = pd.to_datetime(df['Month'])
df['Month_str'] = df['Month_dt'].dt.strftime('%Y-%m')
df['Month_num'] = df['Month_dt'].dt.month
df['Week_num'] = df['Week'].str.replace('W', '').astype(int)
df['Time_idx'] = (df['Month_num'] - 1) * 4 + df['Week_num']
df['Shipped Qty'] = df['Shipped Qty'].astype(float)

MONTH_LABELS = {1: 'Jan 22', 2: 'Feb 22', 3: 'Mar 22', 4: 'Apr 22', 5: 'May 22', 6: 'Jun 22', 7: 'Jul 22', 8: 'Aug 22'}

# Category domain metadata for Q-Commerce Stock Planning
CATEGORY_META = {
    'H. Sayur & Buah': {
        'short': 'Sayur & Buah', 'storage': 'Chilled / Fresh (2–8°C)', 'perishability': 'Ultra-Perishable',
        'shelf_life_days': 3, 'lead_time_days': 1, 'service_level': 0.95, 'z_score': 1.645,
        'restock_freq': 'Daily (H-1)', 'restock_strategy': 'Daily JIT replenishment; split W4 orders into 2x/day drops at Hub D & E to prevent spoilage.'
    },
    'J. Susu & Olahan Susu': {
        'short': 'Susu & Olahan', 'storage': 'Chilled (2–6°C)', 'perishability': 'Perishable',
        'shelf_life_days': 10, 'lead_time_days': 2, 'service_level': 0.95, 'z_score': 1.645,
        'restock_freq': 'Every 2 Days', 'restock_strategy': 'FEFO (First-Expired-First-Out) rotation; pre-position chiller stock at Hub E, D, C before W4.'
    },
    'A. Bahan & Bumbu Masak': {
        'short': 'Bahan & Bumbu', 'storage': 'Ambient / Dry', 'perishability': 'Semi-Perishable',
        'shelf_life_days': 60, 'lead_time_days': 3, 'service_level': 0.95, 'z_score': 1.645,
        'restock_freq': '2x / Week', 'restock_strategy': 'Build buffer by W3 end for W4 Payday surge; Hub C holds largest allocation (28.7%).'
    },
    'F. Paket Masak': {
        'short': 'Paket Masak', 'storage': 'Chilled / Fresh (2–6°C)', 'perishability': 'Ultra-Perishable',
        'shelf_life_days': 2, 'lead_time_days': 1, 'service_level': 0.95, 'z_score': 1.645,
        'restock_freq': 'Daily (Make-to-Plan)', 'restock_strategy': 'Assemble-to-forecast daily based on W1–W4 curve; prioritize Hub C (26.0%) & Hub B (24.4%).'
    },
    'I. Snack': {
        'short': 'Snack', 'storage': 'Ambient / Dry', 'perishability': 'Non-Perishable',
        'shelf_life_days': 180, 'lead_time_days': 3, 'service_level': 0.92, 'z_score': 1.405,
        'restock_freq': 'Weekly (Mon & Thu)', 'restock_strategy': 'High promo/event elasticity (Ramadan +38%); maintain lean W1–W2 stock, boost W4 at Hub C, D, E.'
    },
    'B. Daging Beku': {
        'short': 'Daging Beku', 'storage': 'Frozen (-18°C)', 'perishability': 'Frozen',
        'shelf_life_days': 180, 'lead_time_days': 3, 'service_level': 0.95, 'z_score': 1.645,
        'restock_freq': 'Weekly', 'restock_strategy': 'Fast-growing frozen category (+21% Jul MoM); expand freezer bay allocation at Hub B (30.9%) & Hub A (29.4%).'
    },
    'E. Minuman': {
        'short': 'Minuman', 'storage': 'Ambient / Bulky', 'perishability': 'Non-Perishable',
        'shelf_life_days': 270, 'lead_time_days': 3, 'service_level': 0.92, 'z_score': 1.405,
        'restock_freq': 'Weekly', 'restock_strategy': 'Uniform demand (~20% across all 5 hubs); use consolidated pallet deliveries to optimize freight cost.'
    },
    'D. Makanan Beku': {
        'short': 'Makanan Beku', 'storage': 'Frozen (-18°C)', 'perishability': 'Frozen',
        'shelf_life_days': 180, 'lead_time_days': 3, 'service_level': 0.95, 'z_score': 1.645,
        'restock_freq': 'Weekly', 'restock_strategy': 'Strongest post-Ramadan structural uptrend; increase standing PO volume at Hub B (29.7%) & Hub A (28.1%).'
    },
    'G. Protein (Ayam & Telur)': {
        'short': 'Protein (Ayam & Telur)', 'storage': 'Chilled (0–4°C)', 'perishability': 'Ultra-Perishable',
        'shelf_life_days': 4, 'lead_time_days': 1, 'service_level': 0.95, 'z_score': 1.645,
        'restock_freq': 'Daily (H-1)', 'restock_strategy': 'Stable baseline demand (~14.5k/mo); strict cold-chain SLA with daily top-up across all hubs (lead: Hub D 23.3%).'
    },
    'C. Kebutuhan Pokok': {
        'short': 'Kebutuhan Pokok', 'storage': 'Ambient / Heavy Bulk', 'perishability': 'Non-Perishable',
        'shelf_life_days': 365, 'lead_time_days': 4, 'service_level': 0.90, 'z_score': 1.282,
        'restock_freq': 'Bi-Weekly', 'restock_strategy': 'Smallest & declining category (-19% Jul MoM); prevent overstocking, hold lean buffer concentrated at Hub A & B (57.1%).'
    }
}

# 2. Aggregate Category-Week series
cat_week = df.groupby(['Category', 'Time_idx', 'Month_num', 'Week_num'])['Shipped Qty'].sum().reset_index()
cat_week = cat_week.sort_values(['Category', 'Time_idx']).reset_index(drop=True)

# 3. EDA Computations
total_qty = float(df['Shipped Qty'].sum())
monthly_agg = df.groupby('Month_num')['Shipped Qty'].sum().to_dict()
weekly_agg = df.groupby('Time_idx')['Shipped Qty'].sum().to_dict()
week_pattern = df.groupby('Week_num')['Shipped Qty'].sum()
week_pattern_pct = (week_pattern / week_pattern.sum() * 100).round(2).to_dict()

hub_totals = df.groupby('Hub')['Shipped Qty'].sum().to_dict()
cat_totals = df.groupby('Category')['Shipped Qty'].sum().sort_values(ascending=False)

# ABC Classification (Pareto)
abc_map = {}
cum_pct = 0.0
for cat, val in cat_totals.items():
    share = val / total_qty * 100
    cum_pct += share
    if cum_pct <= 78:
        cls = 'A'
    elif cum_pct <= 94:
        cls = 'B'
    else:
        cls = 'C'
    abc_map[cat] = {'total': float(val), 'share_pct': round(share, 2), 'cum_pct': round(cum_pct, 2), 'abc': cls}

# Outliers detection (IQR & Z-score at Category-Week level)
outliers_list = []
for cat, grp in cat_week.groupby('Category'):
    q1, q3 = grp['Shipped Qty'].quantile([0.25, 0.75])
    iqr = q3 - q1
    hi = q3 + 1.5 * iqr
    mu = grp['Shipped Qty'].mean()
    sd = grp['Shipped Qty'].std()
    for _, r in grp.iterrows():
        z = (r['Shipped Qty'] - mu) / sd
        is_iqr = r['Shipped Qty'] > hi
        if is_iqr or abs(z) >= 2.0:
            cause = 'Ramadan / Pre-Lebaran Peak + W4 Payday' if r['Month_num'] == 4 else (
                'Organic Structural Growth + W4 Payday' if r['Month_num'] >= 6 else 'Pre-Ramadan Stock-Up + W4 Payday'
            )
            outliers_list.append({
                'category': cat,
                'short': CATEGORY_META[cat]['short'],
                'period': f"{MONTH_LABELS[int(r['Month_num'])]} W{int(r['Week_num'])}",
                'qty': int(round(r['Shipped Qty'])),
                'iqr_upper': int(round(hi)),
                'z_score': round(float(z), 2),
                'iqr_flag': bool(is_iqr),
                'root_cause': cause
            })

# 4. Feature Engineering & 5 Forecasting Models
base_date = pd.Timestamp('2022-01-03')

def mape(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.maximum(np.array(y_pred, dtype=float), 0)
    return float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-6))) * 100)

def calc_metrics(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.maximum(np.array(y_pred, dtype=float), 0)
    return {
        'MAPE': round(mape(y_true, y_pred), 2),
        'MAE': round(float(mean_absolute_error(y_true, y_pred)), 1),
        'RMSE': round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 1)
    }

def build_features(series_df, add_aug=False):
    d = series_df[['Time_idx', 'Month_num', 'Week_num', 'Shipped Qty']].copy().reset_index(drop=True)
    if add_aug:
        aug_rows = pd.DataFrame({
            'Time_idx': [29, 30, 31, 32],
            'Month_num': [8, 8, 8, 8],
            'Week_num': [1, 2, 3, 4],
            'Shipped Qty': [np.nan, np.nan, np.nan, np.nan]
        })
        d = pd.concat([d, aug_rows], ignore_index=True)
    d['log_t'] = np.log1p(d['Time_idx'])
    d['is_jan'] = (d['Month_num'] == 1).astype(int)
    d['is_apr'] = (d['Month_num'] == 4).astype(int)
    for w in [1, 2, 3, 4]:
        d[f'w{w}'] = (d['Week_num'] == w).astype(int)
    d['lag_4'] = d['Shipped Qty'].shift(4)
    d['lag_8'] = d['Shipped Qty'].shift(8)
    m_avg = d.groupby('Month_num')['Shipped Qty'].mean().shift(1)
    d['prev_m_avg'] = d['Month_num'].map(m_avg)
    return d

def model_lr(train_df, test_df):
    feats = ['log_t', 'w2', 'w3', 'w4', 'is_jan', 'is_apr']
    m = LinearRegression()
    m.fit(train_df[feats].values, np.log1p(train_df['Shipped Qty'].values))
    return np.maximum(np.expm1(m.predict(test_df[feats].values)), 0)

def model_dma(train_df, test_df):
    # Classical Multiplicative Seasonal Decomposition (CMA-4 interior points, no edge extrapolation)
    y = train_df['Shipped Qty'].values.astype(float)
    decomp = seasonal_decompose(y, model='multiplicative', period=4, extrapolate_trend=0)
    seasonal = decomp.seasonal
    s_idx = {}
    for w in [1, 2, 3, 4]:
        s_idx[w] = float(np.nanmean(seasonal[train_df['Week_num'].values == w]))
    # Normalize seasonal indices so mean = 1.0
    s_mean = np.mean(list(s_idx.values()))
    s_idx = {w: v / s_mean for w, v in s_idx.items()}
    deseas = y / np.array([s_idx[w] for w in train_df['Week_num'].values])
    # 8-week (2-month) recency-weighted moving average on deseasonalized trend
    ma_window = deseas[-8:]
    weights = np.array([1, 1, 1, 1, 2, 2, 2, 2], dtype=float)
    ma_level = float(np.sum(ma_window * weights) / np.sum(weights))
    preds = np.array([ma_level * s_idx[w] for w in test_df['Week_num'].values])
    return np.maximum(preds, 0)

def model_prophet(train_df, test_df):
    tr_p = pd.DataFrame({
        'ds': [base_date + pd.Timedelta(days=7*(int(t)-1)) for t in train_df['Time_idx']],
        'y': train_df['Shipped Qty'].values,
        'is_apr': (train_df['Month_num'] == 4).astype(float).values,
        'is_jan': (train_df['Month_num'] == 1).astype(float).values,
    })
    te_p = pd.DataFrame({
        'ds': [base_date + pd.Timedelta(days=7*(int(t)-1)) for t in test_df['Time_idx']],
        'is_apr': (test_df['Month_num'] == 4).astype(float).values,
        'is_jan': (test_df['Month_num'] == 1).astype(float).values,
    })
    m = Prophet(
        growth='linear',
        yearly_seasonality=False,
        weekly_seasonality=False,
        daily_seasonality=False,
        seasonality_mode='multiplicative',
        changepoint_prior_scale=0.12,
    )
    m.add_seasonality(name='monthly_4w', period=28, fourier_order=2)
    m.add_regressor('is_apr', mode='multiplicative')
    m.add_regressor('is_jan', mode='multiplicative')
    m.fit(tr_p)
    fc = m.predict(te_p)
    return np.maximum(fc['yhat'].values, 0)

def model_xgb(train_df, test_df):
    feats = ['Time_idx', 'Week_num', 'w1', 'w2', 'w3', 'w4', 'is_apr', 'lag_4', 'prev_m_avg']
    tr = train_df.dropna(subset=['lag_4', 'prev_m_avg']).copy()
    m = XGBRegressor(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.07,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        verbosity=0
    )
    m.fit(tr[feats].values, tr['Shipped Qty'].values)
    return np.maximum(m.predict(test_df[feats].values), 0)

def model_sarima(train_df, test_df):
    y_tr = np.log1p(train_df['Shipped Qty'].values)
    exog_tr = train_df[['is_apr', 'is_jan']].values
    exog_te = test_df[['is_apr', 'is_jan']].values
    best_aic = np.inf
    best_pred = None
    best_spec = None
    for order in [(1,0,0), (0,1,0), (1,1,0), (0,1,1)]:
        for sorder in [(0,1,0,4), (1,1,0,4)]:
            try:
                mod = SARIMAX(y_tr, exog=exog_tr, order=order, seasonal_order=sorder,
                              enforce_stationarity=False, enforce_invertibility=False)
                res = mod.fit(disp=False, maxiter=100)
                if res.aic < best_aic:
                    fc = res.forecast(steps=len(test_df), exog=exog_te)
                    if np.all(np.isfinite(fc)):
                        pred_val = np.expm1(fc)
                        # Guardrail against numerical explosion on tiny 24-pt samples
                        if np.max(pred_val) < np.max(train_df['Shipped Qty'].values) * 3:
                            best_aic = res.aic
                            best_pred = pred_val
                            best_spec = f"SARIMAX{order}x{sorder}"
            except Exception:
                pass
    if best_pred is None:
        best_pred = train_df['Shipped Qty'].values[-4:]
        best_spec = "SeasonalNaive(4)"
    return np.maximum(best_pred, 0), best_spec

MODEL_NAMES = ['Linear Regression', 'Decomposition MA', 'Prophet', 'XGBoost', 'SARIMA']

# Hub-Category exact historical shares
hub_cat_piv = df.groupby(['Category', 'Hub'])['Shipped Qty'].sum().unstack()
hub_cat_share = hub_cat_piv.div(hub_cat_piv.sum(axis=1), axis=0)

categories_out = {}
model_summary_accum = {m: {'MAPE': [], 'MAE': [], 'RMSE': [], 'wins': 0} for m in MODEL_NAMES}

for cat in sorted(df['Category'].unique()):
    grp = cat_week[cat_week['Category'] == cat].copy()
    full_feat = build_features(grp, add_aug=True)
    train_cv = full_feat[full_feat['Month_num'] <= 6].copy()
    test_cv = full_feat[full_feat['Month_num'] == 7].copy()
    train_full = full_feat[full_feat['Month_num'] <= 7].copy()
    aug_fut = full_feat[full_feat['Month_num'] == 8].copy()

    y_test = test_cv['Shipped Qty'].values

    # Evaluate all 5 models on July 2022 chronological holdout
    preds_test = {}
    preds_test['Linear Regression'] = model_lr(train_cv, test_cv)
    preds_test['Decomposition MA'] = model_dma(train_cv, test_cv)
    preds_test['Prophet'] = model_prophet(train_cv, test_cv)
    preds_test['XGBoost'] = model_xgb(train_cv, test_cv)
    sar_test, sar_spec = model_sarima(train_cv, test_cv)
    preds_test['SARIMA'] = sar_test

    metrics_by_model = {}
    for mname in MODEL_NAMES:
        met = calc_metrics(y_test, preds_test[mname])
        metrics_by_model[mname] = {
            **met,
            'test_preds': [int(round(v)) for v in preds_test[mname]]
        }
        model_summary_accum[mname]['MAPE'].append(met['MAPE'])
        model_summary_accum[mname]['MAE'].append(met['MAE'])
        model_summary_accum[mname]['RMSE'].append(met['RMSE'])

    # Select champion model (lowest MAPE, tie-break by RMSE)
    champion = min(MODEL_NAMES, key=lambda m: (metrics_by_model[m]['MAPE'], metrics_by_model[m]['RMSE']))
    model_summary_accum[champion]['wins'] += 1

    # Refit ALL 5 models on full 28 weeks (Jan-Jul) to forecast August 2022 (W1-W4)
    preds_aug = {}
    preds_aug['Linear Regression'] = model_lr(train_full, aug_fut)
    preds_aug['Decomposition MA'] = model_dma(train_full, aug_fut)
    preds_aug['Prophet'] = model_prophet(train_full, aug_fut)
    preds_aug['XGBoost'] = model_xgb(train_full, aug_fut)
    sar_aug, sar_spec_full = model_sarima(train_full, aug_fut)
    preds_aug['SARIMA'] = sar_aug

    for mname in MODEL_NAMES:
        metrics_by_model[mname]['aug_preds'] = [int(round(v)) for v in preds_aug[mname]]
        metrics_by_model[mname]['aug_total'] = int(round(float(np.sum(preds_aug[mname]))))

    champ_aug_weekly = [int(round(v)) for v in preds_aug[champion]]
    champ_aug_total = int(sum(champ_aug_weekly))
    jul_total = int(round(float(y_test.sum())))
    mom_aug_vs_jul = round((champ_aug_total - jul_total) / jul_total * 100, 2)

    # Safety Stock & Reorder Point Calculation (Category-Specific)
    meta = CATEGORY_META[cat]
    L = meta['lead_time_days']
    Z = meta['z_score']
    avg_daily_demand = champ_aug_total / 28.0
    w4_daily_demand = champ_aug_weekly[3] / 7.0

    # Demand std dev: combine historical post-ramp-up (Feb-Jul) weekly volatility (converted to daily)
    # and champion forecast RMSE (daily) — using historical post-launch weekly std dev / sqrt(7)
    # as standard demand variability sigma_d, plus also storing forecast-error sigma_fe
    post_launch = grp[grp['Month_num'] >= 2]['Shipped Qty'].values
    weekly_std = float(np.std(post_launch, ddof=1))
    daily_std = weekly_std / math.sqrt(7.0)
    # Also deseasonalized monthly-to-daily variability for comparison
    champ_rmse_daily = metrics_by_model[champion]['RMSE'] / math.sqrt(7.0)

    # Standard SS = Z * sigma_d * sqrt(L), ROP = (avg_daily * L) + SS
    # Peak W4 ROP = (w4_daily * L) + SS
    ss_total = int(math.ceil(Z * daily_std * math.sqrt(L)))
    rop_base = int(math.ceil(avg_daily_demand * L + ss_total))
    rop_w4_peak = int(math.ceil(w4_daily_demand * L + ss_total))
    # Recommended Monthly Order Qty (Forecast + Safety Stock Buffer for start of month)
    # And W1..W4 weekly order plan
    hub_alloc = {}
    for hub in ['A', 'B', 'C', 'D', 'E']:
        share = float(hub_cat_share.loc[cat, hub])
        h_aug = int(round(champ_aug_total * share))
        h_w = [int(round(w * share)) for w in champ_aug_weekly]
        h_daily = h_aug / 28.0
        h_w4_daily = h_w[3] / 7.0
        # Hub-level sigma scales proportionally (correlated demand across hubs -> linear scaling preserves sum)
        h_ss = int(math.ceil(ss_total * share))
        h_rop = int(math.ceil(h_daily * L + h_ss))
        h_rop_w4 = int(math.ceil(h_w4_daily * L + h_ss))
        hub_alloc[hub] = {
            'share_pct': round(share * 100, 2),
            'aug_forecast': h_aug,
            'aug_weekly': h_w,
            'avg_daily': round(h_daily, 1),
            'safety_stock': h_ss,
            'rop_base': h_rop,
            'rop_w4_peak': h_rop_w4
        }

    # Monthly historical totals
    m_hist = grp.groupby('Month_num')['Shipped Qty'].sum()
    monthly_series = [int(round(m_hist.get(m, 0))) for m in range(1, 8)]

    categories_out[cat] = {
        'category': cat,
        'short': meta['short'],
        'abc': abc_map[cat]['abc'],
        'hist_total': int(round(abc_map[cat]['total'])),
        'hist_share_pct': abc_map[cat]['share_pct'],
        'monthly_hist': monthly_series,
        'weekly_hist': [int(round(v)) for v in grp['Shipped Qty'].values],
        'jul_actual_weekly': [int(round(v)) for v in y_test],
        'jul_total': jul_total,
        'champion_model': champion,
        'champion_mape': metrics_by_model[champion]['MAPE'],
        'champion_mae': metrics_by_model[champion]['MAE'],
        'champion_rmse': metrics_by_model[champion]['RMSE'],
        'sarima_spec': sar_spec_full,
        'models': metrics_by_model,
        'aug_forecast_weekly': champ_aug_weekly,
        'aug_forecast_total': champ_aug_total,
        'mom_aug_vs_jul_pct': mom_aug_vs_jul,
        'inventory': {
            'storage': meta['storage'],
            'perishability': meta['perishability'],
            'shelf_life_days': meta['shelf_life_days'],
            'lead_time_days': L,
            'service_level_pct': int(round(meta['service_level'] * 100)),
            'z_score': Z,
            'avg_daily_demand': round(avg_daily_demand, 1),
            'w4_daily_demand': round(w4_daily_demand, 1),
            'weekly_std': round(weekly_std, 1),
            'daily_std': round(daily_std, 1),
            'forecast_rmse_daily': round(champ_rmse_daily, 1),
            'safety_stock': ss_total,
            'rop_base': rop_base,
            'rop_w4_peak': rop_w4_peak,
            'restock_freq': meta['restock_freq'],
            'restock_strategy': meta['restock_strategy']
        },
        'hub_allocation': hub_alloc
    }

# Aggregate Hub Summary for August 2022
hub_summary = {}
HUB_PROFILES = {
    'A': {'tier': 'Tier 2 — Frozen & Staple Specialist', 'focus': 'Daging Beku (29.4%), Kebutuhan Pokok (28.6%), Makanan Beku (28.1%)',
          'capacity_action': 'Prioritize -18°C freezer expansion (+20% buffer) & palletized dry storage; keep fresh chiller lean.'},
    'B': {'tier': 'Tier 2 — Frozen & Meal-Kit Hub', 'focus': 'Daging Beku (30.9%), Makanan Beku (29.7%), Kebutuhan Pokok (28.6%)',
          'capacity_action': 'Highest frozen meat share across network; maintain dedicated freezer staging for W4 surge & Paket Masak assembly.'},
    'C': {'tier': 'Tier 1 — Culinary & Snack Hub', 'focus': 'Bahan & Bumbu Masak (28.7%), Snack (26.5%), Paket Masak (26.0%)',
          'capacity_action': 'Balanced Tier-1 hub; pre-stage dry cooking staples & snacks by W3 Day 5 to absorb 2.67x W4 Payday spike.'},
    'D': {'tier': 'Tier 1 — High-Velocity Fresh & Protein Hub', 'focus': 'Sayur & Buah (27.2%), Snack (26.5%), Susu (25.2%), Protein (23.3%)',
          'capacity_action': 'Enforce daily H-1 fresh supplier SLA & 2–8°C chiller monitoring; implement dynamic W4 split-shift picking.'},
    'E': {'tier': 'Tier 1 — Flagship Fresh & Chilled Hub (#1 Volume)', 'focus': 'Sayur & Buah (29.3%), Susu & Olahan (26.7%), Snack (23.5%)',
          'capacity_action': 'Largest network hub (22.7% volume); deploy 2x daily produce replenishment during W4 & FEFO cold-chain audits.'}
}

for h in ['A', 'B', 'C', 'D', 'E']:
    h_aug_total = sum(c['hub_allocation'][h]['aug_forecast'] for c in categories_out.values())
    h_ss_total = sum(c['hub_allocation'][h]['safety_stock'] for c in categories_out.values())
    h_rop_total = sum(c['hub_allocation'][h]['rop_base'] for c in categories_out.values())
    h_rop_w4_total = sum(c['hub_allocation'][h]['rop_w4_peak'] for c in categories_out.values())
    h_w = [sum(c['hub_allocation'][h]['aug_weekly'][i] for c in categories_out.values()) for i in range(4)]
    h_jul = int(round(float(df[(df['Hub'] == h) & (df['Month_num'] == 7)]['Shipped Qty'].sum())))
    # Storage breakdown at this hub for Aug 2022
    storage_mix = {'Fresh/Chilled': 0, 'Frozen': 0, 'Ambient': 0}
    for cat, cdata in categories_out.items():
        st = cdata['inventory']['storage']
        qty = cdata['hub_allocation'][h]['aug_forecast']
        if 'Frozen' in st:
            storage_mix['Frozen'] += qty
        elif 'Chilled' in st:
            storage_mix['Fresh/Chilled'] += qty
        else:
            storage_mix['Ambient'] += qty
    hub_summary[h] = {
        'hub': f'Hub {h}',
        'code': h,
        'hist_total': int(round(hub_totals[h])),
        'hist_share_pct': round(hub_totals[h] / total_qty * 100, 2),
        'jul_actual': h_jul,
        'aug_forecast': h_aug_total,
        'aug_share_pct': round(h_aug_total / sum(c['aug_forecast_total'] for c in categories_out.values()) * 100, 2),
        'mom_pct': round((h_aug_total - h_jul) / h_jul * 100, 2),
        'aug_weekly': h_w,
        'total_safety_stock': h_ss_total,
        'total_rop_base': h_rop_total,
        'total_rop_w4': h_rop_w4_total,
        'storage_mix': storage_mix,
        **HUB_PROFILES[h]
    }

# Overall model benchmark table
model_benchmark = []
for mname in MODEL_NAMES:
    acc = model_summary_accum[mname]
    model_benchmark.append({
        'model': mname,
        'avg_mape': round(float(np.mean(acc['MAPE'])), 2),
        'median_mape': round(float(np.median(acc['MAPE'])), 2),
        'avg_mae': round(float(np.mean(acc['MAE'])), 1),
        'avg_rmse': round(float(np.mean(acc['RMSE'])), 1),
        'category_wins': acc['wins']
    })

champ_mapes = [c['champion_mape'] for c in categories_out.values()]
aug_grand_total = sum(c['aug_forecast_total'] for c in categories_out.values())
jul_grand_total = int(round(monthly_agg[7]))
total_ss_all = sum(c['inventory']['safety_stock'] for c in categories_out.values())
total_rop_all = sum(c['inventory']['rop_base'] for c in categories_out.values())
total_rop_w4_all = sum(c['inventory']['rop_w4_peak'] for c in categories_out.values())

# Aggregate weekly history + August forecast
agg_weekly_hist = [int(round(weekly_agg[t])) for t in range(1, 29)]
agg_aug_weekly = [sum(c['aug_forecast_weekly'][i] for c in categories_out.values()) for i in range(4)]

output = {
    'meta': {
        'dataset_name': 'Demand_Planning_Analysis_(Data).xlsx',
        'raw_xml_rows': raw_xml_rows,
        'empty_ghost_rows_removed': raw_xml_rows - len(df),
        'clean_rows': len(df),
        'missing_values': int(df.isna().sum().sum()),
        'duplicates': int(df.duplicated(subset=['Month', 'Category', 'Week', 'Hub']).sum()),
        'date_range': 'Jan 2022 – Jul 2022 (28 Weekly Periods)',
        'train_split': 'Jan – Jun 2022 (24 Weeks | 85.7%)',
        'test_split': 'Jul 2022 (4 Weeks | 14.3%)',
        'forecast_horizon': 'Aug 2022 (W1 – W4 | 4 Weeks)',
        'total_hist_qty': int(round(total_qty)),
        'jul_total_qty': jul_grand_total,
        'aug_forecast_qty': aug_grand_total,
        'aug_vs_jul_pct': round((aug_grand_total - jul_grand_total) / jul_grand_total * 100, 2),
        'champion_avg_mape': round(float(np.mean(champ_mapes)), 2),
        'total_safety_stock': total_ss_all,
        'total_rop_base': total_rop_all,
        'total_rop_w4_peak': total_rop_w4_all
    },
    'eda': {
        'monthly_labels': [MONTH_LABELS[m] for m in range(1, 8)] + ['Aug 22 (Fcst)'],
        'monthly_actuals': [int(round(monthly_agg[m])) for m in range(1, 8)],
        'weekly_labels': [f"{MONTH_LABELS[(t-1)//4 + 1]} W{(t-1)%4 + 1}" for t in range(1, 33)],
        'agg_weekly_hist': agg_weekly_hist,
        'agg_aug_weekly': agg_aug_weekly,
        'week_seasonality_pct': {f'W{k}': v for k, v in week_pattern_pct.items()},
        'outliers': outliers_list
    },
    'model_benchmark': model_benchmark,
    'categories': categories_out,
    'hubs': hub_summary
}

with open(OUT_JSON, 'w') as f:
    json.dump(output, f, indent=2)

print("=== PIPELINE COMPLETE ===")
print(f"Total Hist Qty: {output['meta']['total_hist_qty']:,} | Jul 2022: {jul_grand_total:,} | Aug 2022 Forecast: {aug_grand_total:,} ({output['meta']['aug_vs_jul_pct']:+.2f}%)")
print(f"Champion Ensemble Avg MAPE across 10 Categories: {output['meta']['champion_avg_mape']:.2f}%")
print("\nModel Benchmark:")
print(pd.DataFrame(model_benchmark).to_string(index=False))
print("\nCategory Champions, Jul Actual vs Aug Forecast, SS & ROP:")
rows_p = []
for cat, c in categories_out.items():
    rows_p.append({
        'Category': c['short'],
        'ABC': c['abc'],
        'Champion': c['champion_model'],
        'MAPE%': c['champion_mape'],
        'Jul_Act': c['jul_total'],
        'Aug_Fcst': c['aug_forecast_total'],
        'MoM%': c['mom_aug_vs_jul_pct'],
        'L(d)': c['inventory']['lead_time_days'],
        'SL%': c['inventory']['service_level_pct'],
        'SS': c['inventory']['safety_stock'],
        'ROP_Base': c['inventory']['rop_base'],
        'ROP_W4': c['inventory']['rop_w4_peak']
    })
print(pd.DataFrame(rows_p).to_string(index=False))

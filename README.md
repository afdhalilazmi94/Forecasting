# Q-Commerce Demand Planning & Stock Optimization Dashboard

An interactive, self-contained **GitHub Pages** dashboard and reproducible Python forecasting pipeline built to answer end-to-end Q-Commerce stock planning questions from `Demand_Planning_Analysis_(Data).xlsx` (Jan–Jul 2022 actuals → Aug 2022 restock plan).

## Key Findings & Answers

| Metric | Value | Notes |
|---|---|---|
| **Clean Balanced Dataset** | **1,400 rows** (2,152,036 units) | 720 blank trailing XML rows removed; 0 nulls, 0 duplicates |
| **Intra-Month Seasonality** | **W1: 15% / W2: 20% / W3: 25% / W4: 40%** | Payday surge (W4 = 2.67× W1) identical across all 10 categories |
| **Macro Root Cause / Outliers** | **Apr 2022 Peak (446,512 units, +42% MoM)** | Ramadan/Lebaran peak + W4 Payday; 14 category-week outliers flagged |
| **Chronological Split** | **Train: Jan–Jun (24 wks) / Test: Jul (4 wks)** | Zero target leakage; exact 1-month W1–W4 holdout horizon |
| **Champion-per-Category MAPE** | **6.03% Avg MAPE** | Beats every standalone model (10.00% – 13.54% avg MAPE) |
| **August 2022 Total Forecast** | **416,706 units (+5.70% vs Jul)** | W1: 64,737 · W2: 83,763 · W3: 103,896 · W4: 164,310 |
| **Network Safety Stock & ROP** | **33,466 SS / 62,877 Base ROP** | **79,657 W4 Payday Peak ROP** |

## 5-Model Chronological Benchmark (Jul 2022 Holdout)

| Model | Avg MAPE (%) | Median MAPE (%) | Avg MAE | Avg RMSE | Category Wins |
|---|---:|---:|---:|---:|---:|
| **Champion Ensemble (Best/Cat)** | **6.03%** | **4.78%** | **511.3** | **567.8** | **10 / 10** |
| Linear Regression (Log-Engineered) | 10.00% | 5.51% | 1,070.2 | 1,131.8 | 5 |
| XGBoost (`lag_4`, `prev_m_avg`, calendar) | 10.45% | 8.42% | 815.1 | 926.8 | 2 |
| Prophet (28-day multiplicative + Ramadan) | 10.83% | 9.07% | 906.5 | 967.4 | 0 |
| Decomposition Moving Average (CMA-4) | 12.64% | 12.10% | 1,313.5 | 1,659.1 | 1 |
| SARIMA (Log-SARIMAX `s=4` + Event Exog) | 13.54% | 10.47% | 991.2 | 1,053.6 | 2 |

## August 2022 Category Forecast, Safety Stock & Reorder Point

| Category | ABC | Champion | MAPE | Aug 2022 Fcst | MoM | L (d) | SL | Safety Stock | Base ROP | W4 Peak ROP | Cadence |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| H. Sayur & Buah | A | XGBoost | 6.45% | 131,998 | +5.35% | 1 | 95% | 8,571 | 13,286 | 16,052 | Daily (H-1) |
| J. Susu & Olahan Susu | A | SARIMA | 3.22% | 65,498 | +9.82% | 2 | 95% | 5,088 | 9,767 | 12,574 | Every 2 Days |
| A. Bahan & Bumbu Masak | A | SARIMA | 0.91% | 54,134 | +9.93% | 3 | 95% | 5,449 | 11,250 | 14,729 | 2× / Week |
| F. Paket Masak | A | Linear Reg. | 3.34% | 36,135 | -1.65% | 1 | 95% | 2,420 | 3,711 | 4,481 | Daily (Make-to-Plan) |
| B. Daging Beku | B | Linear Reg. | 6.66% | 32,666 | +3.01% | 3 | 95% | 3,057 | 6,557 | 8,410 | Weekly |
| D. Makanan Beku | C | Linear Reg. | 8.50% | 31,702 | +13.73% | 3 | 95% | 2,934 | 6,331 | 7,963 | Weekly |
| I. Snack | A | XGBoost | 3.31% | 25,788 | +1.85% | 3 | 92% | 2,684 | 5,447 | 7,007 | Weekly (Mon & Thu) |
| E. Minuman | B | Linear Reg. | 6.13% | 18,537 | -2.64% | 3 | 92% | 1,829 | 3,816 | 4,987 | Weekly |
| G. Protein (Ayam & Telur) | C | Linear Reg. | 2.53% | 15,077 | +3.55% | 1 | 95% | 852 | 1,391 | 1,702 | Daily (H-1) |
| C. Kebutuhan Pokok | C | Decomp. MA | 19.20% | 5,171 | +7.42% | 4 | 90% | 582 | 1,321 | 1,752 | Bi-Weekly |

## Hub A–E Allocation & Operational Specialization

Hub demand shares within every product category exhibit **0.00% drift across all 7 months**, making hierarchical top-down disaggregation lossless:

- **Hub E (93,741 units | 22.5%) — Flagship Fresh & Chilled Hub**: 70.0% Fresh/Chilled (leads *Sayur & Buah* 29.3%, *Susu* 26.7%). Deploy 2×/day produce replenishment in W4 and FEFO cold-chain audits.
- **Hub C (90,666 units | 21.8%) — Culinary & Snack Hub**: Leads *Bahan & Bumbu* (28.7%), *Snack* (26.5%), *Paket Masak* (26.0%). Pre-stage ambient stock by W3 Day 5 before Payday W4.
- **Hub D (90,245 units | 21.7%) — High-Velocity Fresh & Protein Hub**: 68.1% Fresh/Chilled (*Sayur & Buah* 27.2%, *Protein* 23.3%). Enforce daily H-1 supplier SLA & W4 split-shift picking.
- **Hub B (71,977 units | 17.3%) — Frozen & Meal-Kit Hub**: Leads *Daging Beku* (30.9%) & *Makanan Beku* (29.7%). Expand -18°C freezer staging for W4 surge.
- **Hub A (70,077 units | 16.8%) — Frozen & Staple Specialist**: 26.4% Frozen (*Daging Beku* 29.4%, *Kebutuhan Pokok* 28.6%, *Makanan Beku* 28.1%). Expand -18°C freezer & palletized dry racks.

## Repository Structure

```text
qcommerce-demand-planning/
├── index.html                           # Self-contained GitHub Pages dashboard (zero CDN JS deps)
├── README.md                            # Project summary & deployment guide
├── data/
│   └── Demand_Planning_Analysis_(Data).xlsx
└── analysis/
    ├── forecast_pipeline.py             # Reproducible Python EDA + 5-model + SS/ROP pipeline
    ├── forecast_results.json            # Full analytical JSON output
    ├── dashboard_data.json              # Compact payload embedded in index.html
    └── requirements.txt                 # Python dependencies
```

## Deploy to GitHub Pages

1. Push this repository to GitHub:
   ```bash
   git add .
   git commit -m "Add Q-Commerce demand planning & forecasting dashboard"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
2. In GitHub, open **Settings → Pages → Build and deployment**.
3. Under **Source**, choose **Deploy from a branch**, select **`main`** and **`/ (root)`**, and click **Save**.
4. Your interactive dashboard will be live at `https://<your-username>.github.io/<your-repo>/`.

## Reproduce the Analysis Locally

```bash
pip install -r analysis/requirements.txt
python3 analysis/forecast_pipeline.py
```

---
title: VisiCast XGBoost Weather Visibility
emoji: 🌫️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# VisiCast · Atmospheric Visibility Console (FastAPI + XGBoost-Only)

A weather-only meteorological visibility prediction web application powered strictly by **XGBoost** (`XGBClassifier` + `XGBRegressor`) and served via **FastAPI** + **Uvicorn**, with a **Light / Dark Atmospheric Console** exposing every model parameter:

- **Full-Parameter Inputs**:
  - **Core Atmosphere**: temperature (`°C`), apparent / feels-like temperature (`°C`), humidity (`%`), wind speed (`m/s`), pressure (`hPa`), precipitation (`0/1`)
  - **Time & Wind Advection**: hour (`0–23`), month (`1–12`), day of month (`1–31`), wind bearing (`0–360°` with live compass indicator)
  - **Past Persistence & 1h Trends** (`nowcast_8km`, zero future leakage): `vis_lag1`, `vis_lag2`, `vis_lag3`, `precip_lag1`, and 1h deltas (`temp_delta1`, `rh_delta1`, `pres_delta1`, `spread_delta1`, `wind_delta1`)
- **Two-Stage Boosted XGBoost Engine**:
  - Trained on **95,119 cleaned hourly meteorological records** (Szeged Weather History 2006–2016; duplicates, `pressure <= 0`, and `humidity <= 0` removed)
  - **46 engineered physics & harmonic features** (Magnus-Tetens dewpoint & spread, vapor pressures, VPD, log-VPD, absolute humidity, mixing ratio, air density, Stull wet-bulb temp & depression, LCL cloud base height, fog potential, calm-wind fog risk, RH/wind ratio, pressure anomalies, 1st & 2nd cyclical harmonics, wind-bearing sin/cos, regime flags)
  - **25 past-only persistence & thermodynamic delta features** for `nowcast_8km` (71 total features)
  - **Stage 1**: Tuned `XGBClassifier` (`max_bin=512`, `learning_rate=0.02`, early stopping + validation threshold tuning)
  - **Stage 2**: Specialized Clear & Reduced `XGBRegressor` models (`max_depth=8`, `learning_rate=0.03`, early stopping)
  - **Probability-Blended Output**: API returns smooth probability-weighted expected visibility (`vis_blended_km`) by default alongside the hard-switch value (`vis_hard_km`) and diagnostic warnings

---

## Real Benchmark Results (Boosted XGBoost Only — Existing Saved Bundles)

| XGBoost Mode | Features | Accuracy | ROC-AUC | F1 (Reduced) | E2E MAE | E2E R² | Temporal 2015–16 Holdout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost Nowcast (8 km + Lag)** | 71 | **95.45%** | **0.9865** | **0.8980** | **0.835 km** *(hard: 0.842)* | **0.8765** *(hard: 0.8670)* | **94.37%** |
| **XGBoost Hazard (`<4 km`)** | 46 | **95.95%** | **0.9791** | **0.7794** | **1.467 km** *(hard: 1.478)* | **0.7538** *(hard: 0.7405)* | **92.60%** |
| **XGBoost Instant (8 km)** | 46 | **92.84%** | **0.9716** | **0.8339** | **1.444 km** *(hard: 1.470)* | **0.7490** *(hard: 0.7131)* | **87.58%** |

---

## Model Audit Notes

- **`nowcast_8km` lag dominance**: `vis_lag1_lt8` (72.9%) and `vis_lag1` (12.2%) account for **~85%** of classifier importance (a simple `vis_lag1 < 8` persistence baseline already reaches **93.95%** accuracy). If weather inputs are changed without updating past visibility lags, Nowcast will anchor to the stale lag; VisiCast now surfaces a live warning when this happens.
- **Sensor cap regime shift (2006–2016)**: Only 7–15% of clear observations hit `16.1 km` in 2006–2012 (median `~10 km`), versus 24–35% in 2013–2016. Instant models therefore average `~11 km` on clear days.
- **Sparse `precipitation` label**: Only **112 / 95,119 (0.12%)** cleaned rows have `precipitation=1` in the dataset regex, so rain/snow sensitivity is limited.
- **Local vs. UTC hour (fixed in `train_tabular.py`)**: `Formatted Date` includes `+0100/+0200` offsets; converting to UTC shifted diurnal fog timing backward by 1–2 hours. `train_tabular.py` now preserves local solar hour/month/day while keeping UTC for monotonic 1h lag checks, and uses leak-free `<=2013 / 2014 / 2015–16` temporal early-stopping evaluation. Re-train when running in an environment where `xgboost` native library is allowed.
- **Hard-switch vs. probability-blended visibility**: `/api/predict` now computes both `vis_blended_km` (`E[vis] = p * vis_red + (1 - p) * vis_clear`, default) and `vis_hard_km` to avoid sharp jumps on borderline regimes.

---

## Project Structure

```text
climate-visibility/
├── app.py                     # FastAPI REST API + dashboard server (port 7860)
├── requirements.txt           # Python dependencies (FastAPI + Uvicorn + XGBoost)
├── Dockerfile                 # Docker deployment (Uvicorn)
├── data/
│   └── weatherHistory.csv     # Szeged hourly weather dataset
├── models/                    # Trained boosted XGBoost joblib bundles + tabular_metrics.json
├── scripts/
│   └── train_tabular.py       # Boosted two-stage XGBoost training pipeline
├── templates/
│   └── index.html             # VisiCast Atmospheric Visibility Console UI
└── static/
    ├── style.css              # Light / Dark Observatory styling + responsive grid
    └── app.js                 # Arc gauge, horizon SVG, compass, API client, benchmarks
```

---

## Quick Start (Local)

```powershell
# Activate the project virtual environment
.\.venv\Scripts\Activate.ps1

# Install updated dependencies (FastAPI + Uvicorn)
pip install -r requirements.txt

# Run the FastAPI server (serves on http://localhost:7860)
uvicorn app:app --host 0.0.0.0 --port 7860
# or:
python app.py
```

### Re-training Models

```powershell
python scripts/train_tabular.py
```

## API Endpoints

- `GET /` — VisiCast weather visibility console
- `GET /docs` — Interactive FastAPI Swagger documentation
- `GET /api/health` — Loaded XGBoost models and health status
- `GET /api/metrics` — Full evaluation metrics, confusion matrices, and scenario tables
- `POST /api/predict` — Full-parameter XGBoost visibility prediction (blended + hard-switch + warnings + derived telemetry)

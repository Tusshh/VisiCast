---
title: Vista-range Dual-Mode Weather Visibility
emoji: 🌫️
colorFrom: teal
colorTo: blue
sdk: docker
app_port: 7860
---

# Vista-range · Dual-Mode Weather Visibility Prediction

An end-to-end machine learning web application combining:

1. **Tabular Two-Stage Visibility Engine** (matching the project PDF & Vista-range architecture)
   - Trained on **95,141 cleaned hourly meteorological records** (Szeged Weather History 2006–2016)
   - Uses **8 core weather features**: temperature (°C), pressure (hPa), relative humidity (%), dewpoint spread (°C via Magnus-Tetens), wind speed (m/s), hour of day (0–23), precipitation indicator (0/1), and month (1–12)
   - **Stage 1**: Binary Classifier — Clear (`>= 8 km`) vs. Reduced (`< 8 km`)
   - **Stage 2**: Specialized Regressors for Reduced and Clear regimes
   - Compares **Random Forest** vs. **XGBoost** on a stratified 80/20 split (`76,112` train / `19,029` test)

2. **Image-Based Weather & Visibility Analyzer** (trained on the local `weather_dataset`)
   - **5,500 images** (`1,100` each of `Cloudy`, `Foggy`, `Rainy`, `Snowy`, `Sunny`), `0` skipped
   - Compares **MobileNetV2 transfer learning** (frozen ImageNet backbone + `MLPClassifier` / `LogisticRegression` heads) against a **Classical 72-D Haze/Color/Texture Random Forest** baseline on a stratified 80/20 split (`4,400` train / `1,100` test)
   - Extracts interpretable atmospheric telemetry: **Dark Channel Prior haze index**, contrast, saturation, brightness, and Laplacian edge sharpness
   - *Note*: Because `weather_dataset` provides discrete weather class labels rather than LiDAR/transmissometer km ground truth, the image-mode km readout is clearly labeled as a heuristic combining weather-class probabilities with the Dark Channel haze index.

---

## Real Benchmark Results

### Tabular Two-Stage Models (`19,029` held-out test samples)

| Model | Accuracy | Balanced Acc | Recall (Reduced) | ROC-AUC | Stage-2 Reduced MAE | E2E MAE | E2E R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest (2-stage)** | **88.77%** | 87.73% | 85.83% | **0.9533** | **1.31 km** | **1.91 km** | **0.536** |
| **XGBoost (2-stage)** | 87.86% | **87.86%** | **87.87%** | 0.9523 | 1.37 km | 1.97 km | 0.522 |

Top Stage-1 features (XGBoost): `dewpoint_spread_c` (44.0%), `humidity_pct` (24.4%), `temperature_c` (8.3%), `month` (7.8%), `hour` (5.2%).

### Image Weather Classifiers (`1,100` held-out test images, 220/class)

| Model | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| **MobileNetV2 + MLP Head** | **79.09%** | **0.7910** |
| MobileNetV2 + LogisticRegression | 78.73% | 0.7880 |
| Classical Haze/Color + Random Forest | 69.64% | 0.6929 |

Per-class F1 (`MobileNetV2 + MLP Head`): **Snowy** `0.921`, **Foggy** `0.878`, **Rainy** `0.760`, **Sunny** `0.744`, **Cloudy** `0.653`.

---

## Project Structure

```text
climate-visibility/
├── app.py                     # Flask REST API + dashboard server (port 7860)
├── requirements.txt           # Python dependencies for local & Docker deployment
├── Dockerfile                 # Hugging Face Spaces Docker deployment
├── data/
│   └── weatherHistory.csv     # Szeged hourly weather dataset (ignored in git)
├── models/                    # Trained joblib bundles + real evaluation JSONs
├── scripts/
│   ├── image_features.py      # Shared haze/contrast/texture features (train & serve)
│   ├── train_tabular.py       # Two-stage Random Forest & XGBoost training pipeline
│   └── train_image.py         # MobileNetV2 transfer learning & classical RF baseline
├── templates/
│   └── index.html             # Dual-mode dark-themed Vista-range dashboard
└── static/
    ├── style.css              # Responsive dark teal-slate UI styling
    ├── app.js                 # Live horizon SVG, API client, metrics visualizer
    └── samples/               # 10 sample thumbnails (2/class) for 1-click testing
```

---

## Quick Start (Local)

```powershell
# Activate the project virtual environment
.\.venv\Scripts\Activate.ps1

# Run the Flask dashboard (serves on http://localhost:7860)
python app.py
```

### Re-training Models

```powershell
# Tabular two-stage models (RF + XGBoost)
python scripts/train_tabular.py

# Image models (MobileNetV2 + Classical Haze RF)
python scripts/train_image.py
```

## API Endpoints

- `GET /` — Interactive dual-mode dashboard
- `GET /api/health` — Loaded models and health status
- `GET /api/metrics` — Full evaluation metrics, confusion matrices, feature importances, scenarios, and sample list
- `POST /api/predict` — Tabular two-stage prediction (`model`, `temperature_c`, `humidity_pct`, `wind_speed_ms`, `pressure_hpa`, `hour`, `month`, `precipitation`)
- `POST /api/predict-image` — Multipart file upload (`image`, `model`) or JSON (`sample`, `model`)

## Deploy to Hugging Face Spaces

1. Create a new **Docker** Space on Hugging Face Spaces (set port `7860`).
2. Push this folder (including `models/` and `static/samples/`, excluding `data/*.csv` and `.venv/`).
3. Hugging Face automatically builds `Dockerfile`, pre-caches the MobileNetV2 weights, and serves the app via `gunicorn`.

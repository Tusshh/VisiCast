"""
XGBoost-only two-stage tabular weather visibility prediction pipeline (Boosted Edition).

Algorithm: XGBoost ONLY (XGBClassifier Stage 1 + specialized XGBRegressor Stage 2).
No Random Forest, ExtraTrees, HistGradientBoosting, SVM, LR, or Voting ensembles.

Features (46 meteorological + physics + harmonic features, zero future leakage):
  - Core inputs: temperature (C), apparent temperature (C), pressure (hPa), humidity (%),
    dewpoint spread (C), wind speed (m/s), hour (0-23), precipitation (0/1), month (1-12),
    wind bearing (deg), day of month (1-31).
  - Engineered physics: Magnus-Tetens dewpoint, saturation/actual vapor pressure,
    VPD, log-VPD, absolute humidity, mixing ratio, air density, Stull wet-bulb temp
    and depression, LCL height, radiation-fog potential, calm-wind fog risk, RH/wind ratio,
    pressure anomaly, pressure x RH, temp x RH, temp x wind, spread ratio, RH^2,
    apparent-temp diff, 1st & 2nd cyclical harmonics (hour, month, day-of-year),
    wind-bearing sin/cos, regime flags.

Nowcast extra features (25 strictly past-only persistence & 1h trend features):
  - vis_lag1, vis_lag2, vis_lag3, diffs/mean/min/max/ratio/ewm/std3/accel,
    threshold flags (lt8, lt4, eq_max), precip_lag1, 1h deltas (temp, rh, pres,
    spread, wind, dewpoint, vpd, fog_potential).

Modes exported (all strictly XGBoost):
  - nowcast_8km : 1-Hour Nowcast 8 km Visibility (+ past 1h/2h/3h persistence & deltas)
  - hazard_4km  : Low-Visibility / Dense Fog Alert (< 4 km threshold)
  - xgboost     : Instant 8 km Visibility (single atmospheric snapshot)
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
# xgboost is imported lazily inside training functions so serving helpers stay lightweight.

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "weatherHistory.csv"
MODELS_DIR = ROOT / "models"

RAW_FEATURES = [
    "temperature_c",
    "apparent_temperature_c",
    "pressure_hpa",
    "humidity_pct",
    "dewpoint_spread_c",
    "wind_speed_ms",
    "hour",
    "precipitation",
    "month",
    "wind_bearing_deg",
    "day_of_year",
]

ENGINEERED_FEATURES = [
    "temperature_c",
    "pressure_hpa",
    "humidity_pct",
    "dewpoint_spread_c",
    "wind_speed_ms",
    "hour",
    "precipitation",
    "month",
    "dewpoint_c",
    "sat_vapor_pressure_hpa",
    "act_vapor_pressure_hpa",
    "vpd_hpa",
    "abs_humidity_gm3",
    "fog_potential",
    "wind_calm_fog_risk",
    "pressure_anomaly_hpa",
    "temp_x_humidity",
    "spread_ratio",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "flag_rh_ge_90",
    "flag_subzero",
    "flag_calm_wind",
    "wind_bearing_deg",
    "wind_bearing_sin",
    "wind_bearing_cos",
    "doy_sin",
    "doy_cos",
    # Upgraded physics & harmonic features (46 total)
    "apparent_temp_diff",
    "mixing_ratio_gkg",
    "air_density_kgm3",
    "wet_bulb_c",
    "wet_bulb_dep_c",
    "lcl_m",
    "rh_wind_ratio",
    "doy_2sin",
    "doy_2cos",
    "hour_2sin",
    "hour_2cos",
    "month_x_hour",
    "rh_sq",
    "log_vpd",
    "temp_x_wind",
    "pres_x_rh",
]

NOWCAST_EXTRA_FEATURES = [
    "vis_lag1",
    "vis_lag2",
    "vis_lag_diff",
    "vis_lag_mean",
    "vis_lag_min",
    "vis_lag_max",
    "vis_lag_ratio",
    "vis_lag1_lt8",
    "vis_lag2_lt8",
    "vis_lag1_lt4",
    "vis_lag1_eq_max",
    "temp_delta1",
    "rh_delta1",
    "pres_delta1",
    "spread_delta1",
    "wind_delta1",
    # Upgraded past-only lag3 & thermodynamic deltas (25 total)
    "vis_lag3",
    "vis_lag3_lt8",
    "vis_lag_accel",
    "vis_lag_ewm",
    "vis_lag_std3",
    "precip_lag1",
    "dp_delta1",
    "vpd_delta1",
    "fog_delta1",
]

MONTH_CUM_DAYS = [0, 0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]

TEST_SCENARIOS = [
    {"name": "Default / Clear", "temperature_c": 16.8, "apparent_temperature_c": 16.8, "humidity_pct": 68, "wind_speed_ms": 7.2, "pressure_hpa": 1008, "hour": 12, "precipitation": 0, "month": 5, "wind_bearing_deg": 240, "day_of_month": 15, "vis_lag1": 15.0, "vis_lag2": 15.5, "vis_lag3": 15.5, "precip_lag1": 0},
    {"name": "Perfect Weather", "temperature_c": 20.0, "apparent_temperature_c": 20.0, "humidity_pct": 40, "wind_speed_ms": 3.0, "pressure_hpa": 1025, "hour": 14, "precipitation": 0, "month": 6, "wind_bearing_deg": 210, "day_of_month": 20, "vis_lag1": 16.1, "vis_lag2": 16.1, "vis_lag3": 16.1, "precip_lag1": 0},
    {"name": "Hot & Dry", "temperature_c": 35.0, "apparent_temperature_c": 33.8, "humidity_pct": 20, "wind_speed_ms": 4.0, "pressure_hpa": 1018, "hour": 15, "precipitation": 0, "month": 7, "wind_bearing_deg": 180, "day_of_month": 15, "vis_lag1": 16.0, "vis_lag2": 16.0, "vis_lag3": 16.0, "precip_lag1": 0},
    {"name": "Misty Morning", "temperature_c": 10.0, "apparent_temperature_c": 8.6, "humidity_pct": 85, "wind_speed_ms": 2.0, "pressure_hpa": 1010, "hour": 6, "precipitation": 0, "month": 10, "wind_bearing_deg": 90, "day_of_month": 15, "vis_lag1": 7.2, "vis_lag2": 8.0, "vis_lag3": 8.6, "precip_lag1": 0},
    {"name": "Snowy", "temperature_c": -5.0, "apparent_temperature_c": -11.1, "humidity_pct": 80, "wind_speed_ms": 5.0, "pressure_hpa": 1025, "hour": 9, "precipitation": 1, "month": 1, "wind_bearing_deg": 350, "day_of_month": 15, "vis_lag1": 4.5, "vis_lag2": 5.2, "vis_lag3": 6.0, "precip_lag1": 1},
    {"name": "Extreme Cold", "temperature_c": -15.0, "apparent_temperature_c": -20.5, "humidity_pct": 60, "wind_speed_ms": 2.0, "pressure_hpa": 1030, "hour": 7, "precipitation": 0, "month": 1, "wind_bearing_deg": 20, "day_of_month": 20, "vis_lag1": 12.0, "vis_lag2": 12.5, "vis_lag3": 13.0, "precip_lag1": 0},
    {"name": "Post-Rain", "temperature_c": 18.0, "apparent_temperature_c": 18.0, "humidity_pct": 70, "wind_speed_ms": 6.0, "pressure_hpa": 1015, "hour": 16, "precipitation": 0, "month": 4, "wind_bearing_deg": 270, "day_of_month": 15, "vis_lag1": 11.5, "vis_lag2": 9.0, "vis_lag3": 8.0, "precip_lag1": 1},
    {"name": "Dust Storm", "temperature_c": 30.0, "apparent_temperature_c": 29.0, "humidity_pct": 15, "wind_speed_ms": 18.0, "pressure_hpa": 1000, "hour": 14, "precipitation": 0, "month": 8, "wind_bearing_deg": 150, "day_of_month": 10, "vis_lag1": 11.0, "vis_lag2": 12.0, "vis_lag3": 13.5, "precip_lag1": 0},
    {"name": "Dense Fog", "temperature_c": 2.0, "apparent_temperature_c": 2.0, "humidity_pct": 98, "wind_speed_ms": 0.5, "pressure_hpa": 1000, "hour": 6, "precipitation": 0, "month": 12, "wind_bearing_deg": 110, "day_of_month": 15, "vis_lag1": 1.2, "vis_lag2": 1.8, "vis_lag3": 2.5, "precip_lag1": 0},
    {"name": "Thunderstorm", "temperature_c": 18.0, "apparent_temperature_c": 18.0, "humidity_pct": 96, "wind_speed_ms": 12.0, "pressure_hpa": 985, "hour": 17, "precipitation": 1, "month": 6, "wind_bearing_deg": 290, "day_of_month": 18, "vis_lag1": 4.2, "vis_lag2": 6.8, "vis_lag3": 9.5, "precip_lag1": 1},
]


def month_day_to_doy(month: int, day_of_month: int = 15) -> int:
    m = int(np.clip(month, 1, 12))
    d = int(np.clip(day_of_month, 1, 31))
    return int(np.clip(MONTH_CUM_DAYS[m] + d, 1, 365))


def _thermo_basics(temp: np.ndarray, rh: np.ndarray):
    a, b = 17.625, 243.04
    rh_c = np.clip(rh, 1.0, 100.0)
    gamma = np.log(rh_c / 100.0) + (a * temp) / (b + temp)
    dewpoint = (b * gamma) / (a - gamma)
    spread = np.maximum(0.0, temp - dewpoint)
    es = 6.112 * np.exp((17.67 * temp) / (temp + 243.5))
    ea = es * (rh_c / 100.0)
    vpd = np.maximum(0.0, es - ea)
    fog_pot = rh_c * np.exp(-spread / 3.0)
    return dewpoint, spread, es, ea, vpd, fog_pot


def engineer_features_from_arrays(
    temp_c: np.ndarray,
    pres_hpa: np.ndarray,
    rh_pct: np.ndarray,
    wind_ms: np.ndarray,
    hour: np.ndarray,
    precip: np.ndarray,
    month: np.ndarray,
    wind_bearing_deg: np.ndarray | None = None,
    day_of_year: np.ndarray | None = None,
    apparent_temp_c: np.ndarray | None = None,
) -> np.ndarray:
    """Deterministic 46-feature meteorological matrix (shared by train & serve)."""
    temp = np.asarray(temp_c, dtype=np.float32)
    pres = np.asarray(pres_hpa, dtype=np.float32)
    rh = np.clip(np.asarray(rh_pct, dtype=np.float32), 1.0, 100.0)
    wind = np.maximum(np.asarray(wind_ms, dtype=np.float32), 0.0)
    hr = np.asarray(hour, dtype=np.float32)
    pr = np.asarray(precip, dtype=np.float32)
    mo = np.asarray(month, dtype=np.float32)

    if apparent_temp_c is None:
        app_t = temp
    else:
        app_t = np.asarray(apparent_temp_c, dtype=np.float32)

    if wind_bearing_deg is None:
        bearing = np.full_like(temp, 180.0, dtype=np.float32)
    else:
        bearing = np.mod(np.asarray(wind_bearing_deg, dtype=np.float32), 360.0)

    if day_of_year is None:
        doy = np.array([month_day_to_doy(int(m), 15) for m in mo], dtype=np.float32)
    else:
        doy = np.asarray(day_of_year, dtype=np.float32)

    dewpoint, spread, es, ea, vpd, fog_pot = _thermo_basics(temp, rh)
    abs_hum = 216.7 * (ea / (temp + 273.15))
    wind_fog = np.exp(-wind / 2.5) * np.exp(-spread / 2.5)
    b_rad = np.deg2rad(bearing)

    # Upgraded thermodynamics & harmonics
    mix_ratio = 621.97 * ea / np.maximum(pres - ea, 1.0)
    spec_hum = 621.97 * ea / np.maximum(pres - 0.378 * ea, 1.0)
    air_density = (pres * 100.0) / (287.05 * (temp + 273.15) * (1.0 + 0.61 * spec_hum / 1000.0))
    wb = (
        temp * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(temp + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * np.power(rh, 1.5) * np.arctan(0.023101 * rh)
        - 4.686035
    )
    wb_dep = np.maximum(0.0, temp - wb)
    lcl_m = 125.0 * spread
    rh_wind_ratio = rh / (wind + 0.5)

    return np.column_stack([
        temp, pres, rh, spread, wind, hr, pr, mo,
        dewpoint, es, ea, vpd, abs_hum, fog_pot, wind_fog,
        pres - 1013.25,
        temp * rh / 100.0,
        spread / (np.abs(temp) + 15.0),
        np.sin(2.0 * np.pi * hr / 24.0),
        np.cos(2.0 * np.pi * hr / 24.0),
        np.sin(2.0 * np.pi * mo / 12.0),
        np.cos(2.0 * np.pi * mo / 12.0),
        (rh >= 90.0).astype(np.float32),
        (temp <= 0.0).astype(np.float32),
        (wind < 1.5).astype(np.float32),
        bearing,
        np.sin(b_rad),
        np.cos(b_rad),
        np.sin(2.0 * np.pi * doy / 365.25),
        np.cos(2.0 * np.pi * doy / 365.25),
        # Upgraded features
        app_t - temp,
        mix_ratio,
        air_density,
        wb,
        wb_dep,
        lcl_m,
        rh_wind_ratio,
        np.sin(4.0 * np.pi * doy / 365.25),
        np.cos(4.0 * np.pi * doy / 365.25),
        np.sin(4.0 * np.pi * hr / 24.0),
        np.cos(4.0 * np.pi * hr / 24.0),
        mo * 24.0 + hr,
        (rh / 100.0) ** 2,
        np.log1p(vpd),
        temp * wind,
        (pres - 1013.25) * rh / 100.0,
    ]).astype(np.float32)


def build_lag_extra_row(
    vis_lag1: float,
    vis_lag2: float,
    temp_delta1: float = 0.0,
    rh_delta1: float = 0.0,
    pres_delta1: float = 0.0,
    spread_delta1: float = 0.0,
    wind_delta1: float = 0.0,
    vis_lag3: float | None = None,
    precip_lag1: int = 0,
    temp_c: float | None = None,
    rh_pct: float | None = None,
) -> np.ndarray:
    l1 = float(np.clip(vis_lag1, 0.0, 16.1))
    l2 = float(np.clip(vis_lag2, 0.0, 16.1))
    l3 = l2 if vis_lag3 is None else float(np.clip(vis_lag3, 0.0, 16.1))

    if temp_c is not None and rh_pct is not None:
        dp_now, _, _, _, vpd_now, fog_now = _thermo_basics(
            np.array([temp_c], dtype=np.float32),
            np.array([rh_pct], dtype=np.float32),
        )
        dp_prev, _, _, _, vpd_prev, fog_prev = _thermo_basics(
            np.array([temp_c - temp_delta1], dtype=np.float32),
            np.array([np.clip(rh_pct - rh_delta1, 1.0, 100.0)], dtype=np.float32),
        )
        dp_delta1 = float(dp_now[0] - dp_prev[0])
        vpd_delta1 = float(vpd_now[0] - vpd_prev[0])
        fog_delta1 = float(fog_now[0] - fog_prev[0])
    else:
        dp_delta1, vpd_delta1, fog_delta1 = 0.0, 0.0, 0.0

    return np.array([[
        l1,
        l2,
        l1 - l2,
        0.5 * (l1 + l2),
        min(l1, l2),
        max(l1, l2),
        l1 / (l2 + 0.5),
        float(l1 < 8.0),
        float(l2 < 8.0),
        float(l1 < 4.0),
        float(l1 >= 15.8),
        float(temp_delta1),
        float(rh_delta1),
        float(pres_delta1),
        float(spread_delta1),
        float(wind_delta1),
        # Upgraded lag3 & thermodynamic deltas
        l3,
        float(l3 < 8.0),
        (l1 - l2) - (l2 - l3),
        0.6 * l1 + 0.25 * l2 + 0.15 * l3,
        float(np.std([l1, l2, l3])),
        float(int(bool(precip_lag1))),
        dp_delta1,
        vpd_delta1,
        fog_delta1,
    ]], dtype=np.float32)


def build_single_engineered_row(
    temp_c: float,
    pres_hpa: float,
    rh_pct: float,
    wind_ms: float,
    hour: int,
    precip: int,
    month: int,
    wind_bearing_deg: float = 180.0,
    day_of_month: int = 15,
    apparent_temp_c: float | None = None,
) -> tuple[np.ndarray, float, float]:
    doy = month_day_to_doy(month, day_of_month)
    app_arr = None if apparent_temp_c is None else np.array([apparent_temp_c])
    row = engineer_features_from_arrays(
        np.array([temp_c]),
        np.array([pres_hpa]),
        np.array([rh_pct]),
        np.array([wind_ms]),
        np.array([hour]),
        np.array([precip]),
        np.array([month]),
        np.array([wind_bearing_deg]),
        np.array([doy]),
        app_arr,
    )
    dewpoint_c = float(row[0, 8])
    spread_c = float(row[0, 3])
    return row, dewpoint_c, spread_c


def load_dataset(csv_path: Path) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(csv_path)
    raw_count = len(raw)
    df = raw.drop_duplicates().copy()
    dups_removed = raw_count - len(df)

    raw_date_str = df["Formatted Date"].astype(str)
    dt = pd.to_datetime(raw_date_str, utc=True, errors="coerce")
    # Extract local Szeged solar hour/month/day directly from timestamp text
    # (Formatted Date includes explicit +0100/+0200 offsets), while keeping UTC
    # timestamps for monotonic 1-hour lag differences across DST transitions.
    local_parts = raw_date_str.str.extract(r"^(\d{4})-(\d{2})-(\d{2})\s+(\d{2}):")
    valid_dt = dt.notna() & local_parts.notna().all(axis=1)
    df = df.loc[valid_dt].copy()
    dt = dt.loc[valid_dt]
    local_parts = local_parts.loc[valid_dt]

    invalid_pressure = int((df["Pressure (millibars)"] <= 0).sum())
    invalid_humidity = int((df["Humidity"] <= 0).sum())
    valid_phys = (df["Pressure (millibars)"] > 0) & (df["Humidity"] > 0)
    df = df.loc[valid_phys].copy()
    dt = dt.loc[df.index]
    local_parts = local_parts.loc[df.index]

    temp_c = df["Temperature (C)"].to_numpy(np.float32)
    app_temp_c = df["Apparent Temperature (C)"].to_numpy(np.float32)
    pres_hpa = df["Pressure (millibars)"].to_numpy(np.float32)
    rh_pct = np.clip(df["Humidity"].to_numpy(np.float32) * 100.0, 1.0, 100.0)
    wind_ms = df["Wind Speed (km/h)"].to_numpy(np.float32) / 3.6
    bearing = df["Wind Bearing (degrees)"].to_numpy(np.float32)
    year = local_parts[0].astype(np.int32).to_numpy()
    month = local_parts[1].astype(np.float32).to_numpy()
    local_day = local_parts[2].astype(np.int32).to_numpy()
    hour = local_parts[3].astype(np.float32).to_numpy()
    doy = np.array(
        [month_day_to_doy(int(m), int(d)) for m, d in zip(month, local_day)],
        dtype=np.float32,
    )
    vis_km = df["Visibility (km)"].to_numpy(np.float32)

    precip_type = df["Precip Type"].fillna("none").astype(str).str.lower()
    summary = df["Summary"].fillna("").astype(str).str.lower()
    precip = (
        precip_type.isin(["rain", "snow"])
        & summary.str.contains("rain|drizzle|snow|sleet|hail|storm|shower|flurr", regex=True)
    ).astype(np.float32).to_numpy()

    X_eng = engineer_features_from_arrays(
        temp_c, pres_hpa, rh_pct, wind_ms, hour, precip, month, bearing, doy, app_temp_c
    )
    feat_df = pd.DataFrame(X_eng, columns=ENGINEERED_FEATURES)
    feat_df["dt"] = dt.to_numpy()
    feat_df["year"] = year
    feat_df["visibility_km"] = vis_km
    feat_df = feat_df.dropna().sort_values("dt").reset_index(drop=True)

    # Strictly past-only lag features (zero future leakage)
    d1 = (feat_df["dt"] - feat_df["dt"].shift(1)).dt.total_seconds() / 3600.0
    d2 = (feat_df["dt"].shift(1) - feat_df["dt"].shift(2)).dt.total_seconds() / 3600.0
    d3 = (feat_df["dt"].shift(2) - feat_df["dt"].shift(3)).dt.total_seconds() / 3600.0
    feat_df["valid_lag"] = (d1 == 1.0) & (d2 == 1.0) & (d3 == 1.0)

    l1 = feat_df["visibility_km"].shift(1)
    l2 = feat_df["visibility_km"].shift(2)
    l3 = feat_df["visibility_km"].shift(3)
    feat_df["vis_lag1"] = l1
    feat_df["vis_lag2"] = l2
    feat_df["vis_lag3"] = l3
    feat_df["vis_lag_diff"] = l1 - l2
    feat_df["vis_lag_mean"] = 0.5 * (l1 + l2)
    feat_df["vis_lag_min"] = np.minimum(l1, l2)
    feat_df["vis_lag_max"] = np.maximum(l1, l2)
    feat_df["vis_lag_ratio"] = l1 / (l2 + 0.5)
    feat_df["vis_lag1_lt8"] = (l1 < 8.0).astype(np.float32)
    feat_df["vis_lag2_lt8"] = (l2 < 8.0).astype(np.float32)
    feat_df["vis_lag3_lt8"] = (l3 < 8.0).astype(np.float32)
    feat_df["vis_lag1_lt4"] = (l1 < 4.0).astype(np.float32)
    feat_df["vis_lag1_eq_max"] = (l1 >= 15.8).astype(np.float32)
    feat_df["vis_lag_accel"] = (l1 - l2) - (l2 - l3)
    feat_df["vis_lag_ewm"] = 0.6 * l1 + 0.25 * l2 + 0.15 * l3
    feat_df["vis_lag_std3"] = np.std(
        np.vstack([l1.fillna(0).to_numpy(), l2.fillna(0).to_numpy(), l3.fillna(0).to_numpy()]),
        axis=0,
    ).astype(np.float32)
    feat_df["temp_delta1"] = feat_df["temperature_c"] - feat_df["temperature_c"].shift(1)
    feat_df["rh_delta1"] = feat_df["humidity_pct"] - feat_df["humidity_pct"].shift(1)
    feat_df["pres_delta1"] = feat_df["pressure_hpa"] - feat_df["pressure_hpa"].shift(1)
    feat_df["spread_delta1"] = feat_df["dewpoint_spread_c"] - feat_df["dewpoint_spread_c"].shift(1)
    feat_df["wind_delta1"] = feat_df["wind_speed_ms"] - feat_df["wind_speed_ms"].shift(1)
    feat_df["precip_lag1"] = feat_df["precipitation"].shift(1)
    feat_df["dp_delta1"] = feat_df["dewpoint_c"] - feat_df["dewpoint_c"].shift(1)
    feat_df["vpd_delta1"] = feat_df["vpd_hpa"] - feat_df["vpd_hpa"].shift(1)
    feat_df["fog_delta1"] = feat_df["fog_potential"] - feat_df["fog_potential"].shift(1)

    n_8km = int((feat_df["visibility_km"] < 8.0).sum())
    n_4km = int((feat_df["visibility_km"] < 4.0).sum())
    stats = {
        "source": "Szeged Hourly Weather History (2006-2016)",
        "algorithm": "XGBoost Only",
        "raw_rows": raw_count,
        "duplicates_removed": dups_removed,
        "invalid_pressure_removed": invalid_pressure,
        "invalid_humidity_removed": invalid_humidity,
        "clean_rows": int(len(feat_df)),
        "threshold_km": 8.0,
        "clear_count": int(len(feat_df) - n_8km),
        "reduced_count": n_8km,
        "clear_pct": round(100.0 * (len(feat_df) - n_8km) / len(feat_df), 2),
        "reduced_pct": round(100.0 * n_8km / len(feat_df), 2),
        "hazard_4km_count": n_4km,
        "hazard_4km_pct": round(100.0 * n_4km / len(feat_df), 2),
        "visibility_min_km": round(float(feat_df["visibility_km"].min()), 2),
        "visibility_max_km": round(float(feat_df["visibility_km"].max()), 2),
        "visibility_mean_km": round(float(feat_df["visibility_km"].mean()), 2),
        "raw_features": RAW_FEATURES,
        "engineered_feature_count": len(ENGINEERED_FEATURES),
        "nowcast_rows": int(feat_df["valid_lag"].sum()),
    }
    return feat_df, stats


def tune_threshold_on_val(probs_val: np.ndarray, y_val: np.ndarray) -> float:
    best_t, best_acc = 0.5, -1.0
    for t in np.linspace(0.30, 0.70, 81):
        acc = float(accuracy_score(y_val, probs_val >= t))
        if acc > best_acc:
            best_acc = acc
            best_t = float(t)
    return round(best_t, 3)


def fit_xgb_with_early_stopping(clf_params: dict, X_tr, y_tr, X_va, y_va, X_dev, y_dev):
    from xgboost import XGBClassifier
    es_clf = XGBClassifier(
        tree_method="hist",
        eval_metric="logloss",
        early_stopping_rounds=55,
        random_state=42,
        n_jobs=-1,
        **clf_params,
    )
    es_clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    p_va = es_clf.predict_proba(X_va)[:, 1]
    opt_thr = tune_threshold_on_val(p_va, y_va)
    best_n = max(120, int((es_clf.best_iteration + 1) * 1.1))
    print(f"    Stage1 clf best_n={best_n}, opt_thr={opt_thr}", flush=True)

    final_params = dict(clf_params)
    final_params["n_estimators"] = best_n
    final_clf = XGBClassifier(
        tree_method="hist",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        **final_params,
    )
    final_clf.fit(X_dev, y_dev, verbose=False)
    return final_clf, opt_thr, best_n


def fit_xgb_reg_with_early_stopping(reg_params: dict, X_tr, y_tr, X_va, y_va, X_dev, y_dev, label: str = "reg"):
    from xgboost import XGBRegressor
    es_reg = XGBRegressor(
        tree_method="hist",
        eval_metric="rmse",
        early_stopping_rounds=40,
        random_state=42,
        n_jobs=-1,
        **reg_params,
    )
    es_reg.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    best_n = max(120, int((es_reg.best_iteration + 1) * 1.1))
    print(f"    Stage2 {label} best_n={best_n}", flush=True)

    final_params = dict(reg_params)
    final_params["n_estimators"] = best_n
    final_reg = XGBRegressor(
        tree_method="hist",
        eval_metric="rmse",
        random_state=42,
        n_jobs=-1,
        **final_params,
    )
    final_reg.fit(X_dev, y_dev, verbose=False)
    return final_reg, best_n


def train_and_eval_xgb_two_stage(
    name: str,
    clf_params: dict,
    reg_params: dict,
    X: np.ndarray,
    y_cls: np.ndarray,
    y_reg: np.ndarray,
    years: np.ndarray,
    feature_names: list[str],
    threshold_km: float,
    include_lag_for_scenarios: bool = False,
) -> tuple[dict, dict]:
    X_dev, X_test, yc_dev, yc_test, yr_dev, yr_test = train_test_split(
        X, y_cls, y_reg, test_size=0.20, random_state=42, stratify=y_cls
    )
    X_train, X_val, yc_train, yc_val, yr_train, yr_val = train_test_split(
        X_dev, yc_dev, yr_dev, test_size=0.20, random_state=42, stratify=yc_dev
    )

    clf, opt_thr, best_clf_n = fit_xgb_with_early_stopping(
        clf_params, X_train, yc_train, X_val, yc_val, X_dev, yc_dev
    )

    red_tr, clr_tr = yc_train == 1, yc_train == 0
    red_va, clr_va = yc_val == 1, yc_val == 0
    red_dev, clr_dev = yc_dev == 1, yc_dev == 0
    reg_reduced, best_red_n = fit_xgb_reg_with_early_stopping(
        reg_params, X_train[red_tr], yr_train[red_tr], X_val[red_va], yr_val[red_va], X_dev[red_dev], yr_dev[red_dev], label="reduced"
    )
    reg_clear, best_clr_n = fit_xgb_reg_with_early_stopping(
        reg_params, X_train[clr_tr], yr_train[clr_tr], X_val[clr_va], yr_val[clr_va], X_dev[clr_dev], yr_dev[clr_dev], label="clear"
    )

    probs = clf.predict_proba(X_test)[:, 1]
    preds_cls = (probs >= opt_thr).astype(int)

    from xgboost import XGBClassifier

    pred_red = np.clip(reg_reduced.predict(X_test), 0.0, 16.1)
    pred_clr = np.clip(reg_clear.predict(X_test), 0.0, 16.1)
    preds_e2e = np.where(preds_cls == 1, pred_red, pred_clr)
    preds_e2e_blended = np.clip(probs * pred_red + (1.0 - probs) * pred_clr, 0.0, 16.1)

    red_test = yc_test == 1
    cm = confusion_matrix(yc_test, preds_cls)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    # Honest leak-free temporal holdout check (train <=2013, val 2014 for ES, test 2015-2016)
    m_tr_t = years <= 2013
    m_va_t = years == 2014
    m_te_t = years >= 2015
    t_clf = XGBClassifier(
        tree_method="hist", eval_metric="logloss", early_stopping_rounds=55,
        random_state=42, n_jobs=-1, **clf_params,
    )
    t_clf.fit(X[m_tr_t], y_cls[m_tr_t], eval_set=[(X[m_va_t], y_cls[m_va_t])], verbose=False)
    t_probs = t_clf.predict_proba(X[m_te_t])[:, 1]
    temp_acc = float(accuracy_score(y_cls[m_te_t], t_probs >= 0.5))
    temp_auc = float(roc_auc_score(y_cls[m_te_t], t_probs))

    imp = np.asarray(clf.feature_importances_, dtype=float)
    feat_imp = {
        col: round(float(val), 4)
        for col, val in sorted(zip(feature_names, imp), key=lambda kv: kv[1], reverse=True)[:12]
    }

    scenarios = []
    for s in TEST_SCENARIOS:
        row, _, _ = build_single_engineered_row(
            s["temperature_c"],
            s["pressure_hpa"],
            s["humidity_pct"],
            s["wind_speed_ms"],
            s["hour"],
            s["precipitation"],
            s["month"],
            s.get("wind_bearing_deg", 180.0),
            s.get("day_of_month", 15),
            s.get("apparent_temperature_c", s["temperature_c"]),
        )
        if include_lag_for_scenarios:
            extra = build_lag_extra_row(
                s["vis_lag1"],
                s["vis_lag2"],
                vis_lag3=s.get("vis_lag3", s["vis_lag2"]),
                precip_lag1=s.get("precip_lag1", s["precipitation"]),
                temp_c=s["temperature_c"],
                rh_pct=s["humidity_pct"],
            )
            row = np.hstack([row, extra])
        p_red = float(clf.predict_proba(row)[0, 1])
        is_red = p_red >= opt_thr
        vis_est = float(np.clip((reg_reduced if is_red else reg_clear).predict(row)[0], 0.0, 16.1))
        conf = p_red if is_red else (1.0 - p_red)
        scenarios.append({
            "name": s["name"],
            "temperature_c": s["temperature_c"],
            "apparent_temperature_c": s.get("apparent_temperature_c", s["temperature_c"]),
            "humidity_pct": s["humidity_pct"],
            "wind_speed_ms": s["wind_speed_ms"],
            "pressure_hpa": s["pressure_hpa"],
            "hour": s["hour"],
            "month": s["month"],
            "day_of_month": s.get("day_of_month", 15),
            "wind_bearing_deg": s.get("wind_bearing_deg", 180.0),
            "precipitation": s["precipitation"],
            "vis_lag1": s["vis_lag1"],
            "vis_lag2": s["vis_lag2"],
            "vis_lag3": s.get("vis_lag3", s["vis_lag2"]),
            "precip_lag1": s.get("precip_lag1", s["precipitation"]),
            "visibility_km": round(vis_est, 2),
            "condition": "Reduced" if is_red else "Clear",
            "confidence_pct": round(conf * 100.0, 1),
            "reduced_prob": round(p_red, 4),
        })

    metrics = {
        "model": name,
        "algorithm": "XGBoost",
        "train_samples": int(len(X_dev)),
        "test_samples": int(len(X_test)),
        "feature_count": len(feature_names),
        "threshold_km": threshold_km,
        "threshold_prob": opt_thr,
        "best_n_estimators": {
            "stage1_classifier": best_clf_n,
            "stage2_reduced_reg": best_red_n,
            "stage2_clear_reg": best_clr_n,
        },
        "stage1_classifier": {
            "accuracy": round(float(accuracy_score(yc_test, preds_cls)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(yc_test, preds_cls)), 4),
            "precision_reduced": round(float(precision_score(yc_test, preds_cls, zero_division=0)), 4),
            "recall_reduced": round(float(recall_score(yc_test, preds_cls, zero_division=0)), 4),
            "f1_reduced": round(float(f1_score(yc_test, preds_cls, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(yc_test, probs)), 4),
            "confusion_matrix": {
                "true_clear": tn,
                "false_reduced": fp,
                "false_clear": fn,
                "true_reduced": tp,
            },
        },
        "temporal_2015_2016_holdout": {
            "accuracy": round(temp_acc, 4),
            "roc_auc": round(temp_auc, 4),
            "test_samples": int(m_te_t.sum()),
        },
        "stage2_reduced_only": {
            "mae_km": round(float(mean_absolute_error(yr_test[red_test], pred_red[red_test])), 4),
            "rmse_km": round(float(root_mean_squared_error(yr_test[red_test], pred_red[red_test])), 4),
            "r2": round(float(r2_score(yr_test[red_test], pred_red[red_test])), 4),
            "n_samples": int(red_test.sum()),
        },
        "end_to_end_pipeline": {
            "mae_km": round(float(mean_absolute_error(yr_test, preds_e2e)), 4),
            "rmse_km": round(float(root_mean_squared_error(yr_test, preds_e2e)), 4),
            "r2": round(float(r2_score(yr_test, preds_e2e)), 4),
        },
        "end_to_end_blended": {
            "mae_km": round(float(mean_absolute_error(yr_test, preds_e2e_blended)), 4),
            "rmse_km": round(float(root_mean_squared_error(yr_test, preds_e2e_blended)), 4),
            "r2": round(float(r2_score(yr_test, preds_e2e_blended)), 4),
        },
        "feature_importance": feat_imp,
        "scenarios": scenarios,
    }

    bundle = {
        "name": name,
        "algorithm": "xgboost",
        "feature_names": feature_names,
        "uses_engineered": True,
        "uses_bearing_doy": True,
        "uses_apparent_temp": True,
        "uses_lag": include_lag_for_scenarios,
        "uses_lag3": include_lag_for_scenarios,
        "threshold_km": threshold_km,
        "threshold_prob": opt_thr,
        "classifier": clf,
        "regressor_reduced": reg_reduced,
        "regressor_clear": reg_clear,
        "metrics": metrics,
    }
    return bundle, metrics


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading & cleaning Szeged Weather History dataset...", flush=True)
    df, stats = load_dataset(DATA_PATH)
    print(
        f"Clean rows: {stats['clean_rows']:,} | Invalid RH removed: {stats['invalid_humidity_removed']} | "
        f"Clear: {stats['clear_pct']}% | Reduced (<8km): {stats['reduced_pct']}% | "
        f"Hazard (<4km): {stats['hazard_4km_pct']}%",
        flush=True,
    )

    X = df[ENGINEERED_FEATURES].to_numpy(np.float32)
    y_reg = df["visibility_km"].to_numpy(np.float32)
    years = df["year"].to_numpy(np.int32)
    y_8 = (y_reg < 8.0).astype(np.int32)
    y_4 = (y_reg < 4.0).astype(np.int32)

    reg_params = dict(
        n_estimators=1800,
        max_depth=8,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.75,
        min_child_weight=5,
        reg_lambda=3.0,
        reg_alpha=0.2,
        max_bin=256,
    )

    # 1. Instant 8 km - Boosted XGBoost (lossguide, max_bin=512, 46 features)
    print("\n[1/3] Training XGBoost Instant (8 km, 46 physics + harmonic features, lossguide)...", flush=True)
    xgb_clf_params = dict(
        n_estimators=4000,
        max_depth=0,
        max_leaves=191,
        grow_policy="lossguide",
        learning_rate=0.02,
        subsample=0.85,
        colsample_bytree=0.75,
        min_child_weight=4,
        reg_lambda=4.0,
        reg_alpha=0.2,
        max_bin=512,
    )
    xgb_bundle, xgb_m = train_and_eval_xgb_two_stage(
        "XGBoost Instant (8 km)",
        xgb_clf_params,
        reg_params,
        X, y_8, y_reg, years, ENGINEERED_FEATURES, 8.0,
    )
    joblib.dump(xgb_bundle, MODELS_DIR / "tabular_xgb_bundle.joblib", compress=3)
    print(
        f"  XGB 8km    -> Acc: {xgb_m['stage1_classifier']['accuracy']*100:.2f}% | "
        f"AUC: {xgb_m['stage1_classifier']['roc_auc']:.4f} | "
        f"F1: {xgb_m['stage1_classifier']['f1_reduced']:.4f} | "
        f"E2E MAE: {xgb_m['end_to_end_pipeline']['mae_km']:.3f} km | "
        f"R2: {xgb_m['end_to_end_pipeline']['r2']:.4f} | "
        f"Temporal 2015-16: {xgb_m['temporal_2015_2016_holdout']['accuracy']*100:.2f}%",
        flush=True,
    )

    # 2. Low-Visibility Hazard (< 4 km) - Boosted XGBoost (depth=10, max_bin=512, 46 features)
    print("\n[2/3] Training XGBoost Hazard (< 4 km, 46 physics + harmonic features)...", flush=True)
    haz_clf_params = dict(
        n_estimators=4000,
        max_depth=10,
        learning_rate=0.02,
        subsample=0.85,
        colsample_bytree=0.70,
        min_child_weight=3,
        reg_lambda=3.0,
        reg_alpha=0.15,
        gamma=0.02,
        max_bin=512,
    )
    haz_bundle, haz_m = train_and_eval_xgb_two_stage(
        "XGBoost Hazard (<4 km)",
        haz_clf_params,
        reg_params,
        X, y_4, y_reg, years, ENGINEERED_FEATURES, 4.0,
    )
    joblib.dump(haz_bundle, MODELS_DIR / "tabular_hazard_4km_bundle.joblib", compress=3)
    print(
        f"  HAZ <4km   -> Acc: {haz_m['stage1_classifier']['accuracy']*100:.2f}% | "
        f"AUC: {haz_m['stage1_classifier']['roc_auc']:.4f} | "
        f"F1: {haz_m['stage1_classifier']['f1_reduced']:.4f} | "
        f"E2E MAE: {haz_m['end_to_end_pipeline']['mae_km']:.3f} km | "
        f"R2: {haz_m['end_to_end_pipeline']['r2']:.4f} | "
        f"Temporal 2015-16: {haz_m['temporal_2015_2016_holdout']['accuracy']*100:.2f}%",
        flush=True,
    )

    # 3. 1-Hour Nowcast 8 km (+ past 1h/2h/3h persistence & thermodynamic deltas)
    print("\n[3/3] Training XGBoost Nowcast (8 km, 71 features with lag3 + deltas)...", flush=True)
    df_lag = df.loc[df["valid_lag"]].copy()
    lag_feats = ENGINEERED_FEATURES + NOWCAST_EXTRA_FEATURES
    Xl = df_lag[lag_feats].to_numpy(np.float32)
    yrl = df_lag["visibility_km"].to_numpy(np.float32)
    yrl_years = df_lag["year"].to_numpy(np.int32)
    ycl = (yrl < 8.0).astype(np.int32)
    now_clf_params = dict(
        n_estimators=4000,
        max_depth=8,
        learning_rate=0.02,
        subsample=0.85,
        colsample_bytree=0.70,
        min_child_weight=4,
        reg_lambda=3.0,
        reg_alpha=0.2,
        max_bin=512,
    )
    now_bundle, now_m = train_and_eval_xgb_two_stage(
        "XGBoost Nowcast (8 km + Lag)",
        now_clf_params,
        reg_params,
        Xl, ycl, yrl, yrl_years, lag_feats, 8.0, include_lag_for_scenarios=True,
    )
    joblib.dump(now_bundle, MODELS_DIR / "tabular_nowcast_bundle.joblib", compress=3)
    print(
        f"  NOWCAST 8k -> Acc: {now_m['stage1_classifier']['accuracy']*100:.2f}% | "
        f"AUC: {now_m['stage1_classifier']['roc_auc']:.4f} | "
        f"F1: {now_m['stage1_classifier']['f1_reduced']:.4f} | "
        f"E2E MAE: {now_m['end_to_end_pipeline']['mae_km']:.3f} km | "
        f"R2: {now_m['end_to_end_pipeline']['r2']:.4f} | "
        f"Temporal 2015-16: {now_m['temporal_2015_2016_holdout']['accuracy']*100:.2f}%",
        flush=True,
    )

    summary = {
        "dataset": stats,
        "models": {
            "nowcast_8km": now_m,
            "hazard_4km": haz_m,
            "xgboost": xgb_m,
        },
        "best_model": "nowcast_8km",
        "best_instant_model": "xgboost",
    }
    (MODELS_DIR / "tabular_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved all 3 boosted XGBoost-only tabular models + metrics to {MODELS_DIR}", flush=True)


if __name__ == "__main__":
    main()

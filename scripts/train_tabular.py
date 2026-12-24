"""
Two-stage tabular weather visibility prediction pipeline.
Trains and compares Random Forest and XGBoost architectures on the
Szeged hourly weather dataset using the 8 core meteorological features:
  1. temperature_c      (°C)
  2. pressure_hpa       (hPa)
  3. humidity_pct       (%)
  4. dewpoint_spread_c  (°C, derived via Magnus-Tetens approximation)
  5. wind_speed_ms      (m/s)
  6. hour               (0-23)
  7. precipitation      (0 or 1)
  8. month              (1-12)

Stage 1: Binary Classifier (Clear >= 8.0 km vs Reduced < 8.0 km)
Stage 2: Specialized Regressors (Reduced < 8.0 km & Clear >= 8.0 km)
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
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
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "weatherHistory.csv"
MODELS_DIR = ROOT / "models"
THRESHOLD_KM = 8.0

FEATURE_COLS = [
    "temperature_c",
    "pressure_hpa",
    "humidity_pct",
    "dewpoint_spread_c",
    "wind_speed_ms",
    "hour",
    "precipitation",
    "month",
]

TEST_SCENARIOS = [
    {"name": "Default / Clear", "temperature_c": 16.8, "humidity_pct": 68, "wind_speed_ms": 7.2, "pressure_hpa": 1008, "hour": 12, "precipitation": 0, "month": 5},
    {"name": "Perfect Weather", "temperature_c": 20.0, "humidity_pct": 40, "wind_speed_ms": 3.0, "pressure_hpa": 1025, "hour": 14, "precipitation": 0, "month": 6},
    {"name": "Hot & Dry", "temperature_c": 35.0, "humidity_pct": 20, "wind_speed_ms": 4.0, "pressure_hpa": 1018, "hour": 15, "precipitation": 0, "month": 7},
    {"name": "Misty Morning", "temperature_c": 10.0, "humidity_pct": 85, "wind_speed_ms": 2.0, "pressure_hpa": 1010, "hour": 6, "precipitation": 0, "month": 10},
    {"name": "Snowy", "temperature_c": -5.0, "humidity_pct": 80, "wind_speed_ms": 5.0, "pressure_hpa": 1025, "hour": 9, "precipitation": 1, "month": 1},
    {"name": "Extreme Cold", "temperature_c": -15.0, "humidity_pct": 60, "wind_speed_ms": 2.0, "pressure_hpa": 1030, "hour": 7, "precipitation": 0, "month": 1},
    {"name": "Post-Rain", "temperature_c": 18.0, "humidity_pct": 70, "wind_speed_ms": 6.0, "pressure_hpa": 1015, "hour": 16, "precipitation": 0, "month": 4},
    {"name": "Dust Storm", "temperature_c": 30.0, "humidity_pct": 15, "wind_speed_ms": 18.0, "pressure_hpa": 1000, "hour": 14, "precipitation": 0, "month": 8},
    {"name": "Dense Fog", "temperature_c": 2.0, "humidity_pct": 98, "wind_speed_ms": 0.5, "pressure_hpa": 1000, "hour": 6, "precipitation": 0, "month": 12},
    {"name": "Thunderstorm", "temperature_c": 18.0, "humidity_pct": 96, "wind_speed_ms": 12.0, "pressure_hpa": 985, "hour": 17, "precipitation": 1, "month": 6},
]


def compute_dewpoint_c(temp_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Magnus-Tetens dewpoint approximation (°C)."""
    a, b = 17.625, 243.04
    rh_safe = np.clip(rh_pct, 1.0, 100.0) / 100.0
    gamma = np.log(rh_safe) + (a * temp_c) / (b + temp_c)
    return (b * gamma) / (a - gamma)


def load_and_engineer(csv_path: Path) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(csv_path)
    raw_count = len(raw)

    df = raw.drop_duplicates().copy()
    dups_removed = raw_count - len(df)

    # Parse timestamps safely (UTC handles mixed DST offsets cleanly)
    dt = pd.to_datetime(df["Formatted Date"], utc=True, errors="coerce")
    df = df.loc[dt.notna()].copy()
    dt = dt.loc[dt.notna()]

    # Filter physically invalid zero pressure records
    invalid_pressure = int((df["Pressure (millibars)"] <= 0).sum())
    df = df.loc[df["Pressure (millibars)"] > 0].copy()
    dt = dt.loc[df.index]

    temp_c = df["Temperature (C)"].astype(float)
    humidity_pct = (df["Humidity"].astype(float) * 100.0).clip(1.0, 100.0)
    dewpoint_c = compute_dewpoint_c(temp_c.to_numpy(), humidity_pct.to_numpy())
    dewpoint_spread_c = np.maximum(0.0, temp_c.to_numpy() - dewpoint_c)

    # Map precipitation indicator from Summary + Precip Type
    precip_type = df["Precip Type"].fillna("none").astype(str).str.lower()
    summary = df["Summary"].fillna("").astype(str).str.lower()
    has_precip = (
        precip_type.isin(["rain", "snow"])
        & summary.str.contains("rain|drizzle|snow|sleet|hail|storm|shower|flurr", regex=True)
    ).astype(int)

    feat_df = pd.DataFrame(
        {
            "temperature_c": temp_c.to_numpy(),
            "pressure_hpa": df["Pressure (millibars)"].astype(float).to_numpy(),
            "humidity_pct": humidity_pct.to_numpy(),
            "dewpoint_spread_c": dewpoint_spread_c,
            "wind_speed_ms": (df["Wind Speed (km/h)"].astype(float) / 3.6).to_numpy(),
            "hour": dt.dt.hour.astype(int).to_numpy(),
            "precipitation": has_precip.to_numpy(),
            "month": dt.dt.month.astype(int).to_numpy(),
            "visibility_km": df["Visibility (km)"].astype(float).to_numpy(),
        }
    )
    feat_df = feat_df.dropna().reset_index(drop=True)
    feat_df["is_reduced"] = (feat_df["visibility_km"] < THRESHOLD_KM).astype(int)

    n_reduced = int(feat_df["is_reduced"].sum())
    n_clear = int(len(feat_df) - n_reduced)

    stats = {
        "source": "Szeged Hourly Weather History (2006-2016)",
        "raw_rows": raw_count,
        "duplicates_removed": dups_removed,
        "invalid_pressure_removed": invalid_pressure,
        "clean_rows": int(len(feat_df)),
        "threshold_km": THRESHOLD_KM,
        "clear_count": n_clear,
        "reduced_count": n_reduced,
        "clear_pct": round(100.0 * n_clear / len(feat_df), 2),
        "reduced_pct": round(100.0 * n_reduced / len(feat_df), 2),
        "visibility_min_km": round(float(feat_df["visibility_km"].min()), 2),
        "visibility_max_km": round(float(feat_df["visibility_km"].max()), 2),
        "visibility_mean_km": round(float(feat_df["visibility_km"].mean()), 2),
        "features": FEATURE_COLS,
        "feature_ranges": {
            col: {
                "min": round(float(feat_df[col].min()), 2),
                "max": round(float(feat_df[col].max()), 2),
                "mean": round(float(feat_df[col].mean()), 2),
            }
            for col in FEATURE_COLS
        },
    }
    return feat_df, stats


def evaluate_stage_pipeline(
    name: str,
    clf,
    reg_reduced,
    reg_clear,
    scaler: StandardScaler,
    X_train: np.ndarray,
    y_cls_train: np.ndarray,
    y_reg_train: np.ndarray,
    X_test: np.ndarray,
    y_cls_test: np.ndarray,
    y_reg_test: np.ndarray,
    threshold_prob: float = 0.5,
) -> dict:
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf.fit(X_train_s, y_cls_train)

    reduced_train_mask = y_cls_train == 1
    clear_train_mask = y_cls_train == 0

    reg_reduced.fit(X_train_s[reduced_train_mask], y_reg_train[reduced_train_mask])
    reg_clear.fit(X_train_s[clear_train_mask], y_reg_train[clear_train_mask])

    probs = clf.predict_proba(X_test_s)[:, 1]
    preds_cls = (probs >= threshold_prob).astype(int)

    # Two-stage end-to-end prediction
    pred_red = np.clip(reg_reduced.predict(X_test_s), 0.0, 20.0)
    pred_clr = np.clip(reg_clear.predict(X_test_s), 0.0, 20.0)
    preds_reg_e2e = np.where(preds_cls == 1, pred_red, pred_clr)

    # Oracle regression on truly reduced subset
    reduced_test_mask = y_cls_test == 1
    red_true = y_reg_test[reduced_test_mask]
    red_pred = pred_red[reduced_test_mask]

    cm = confusion_matrix(y_cls_test, preds_cls)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    importances = getattr(clf, "feature_importances_", np.zeros(len(FEATURE_COLS)))
    feat_imp = {
        col: round(float(val), 4)
        for col, val in sorted(
            zip(FEATURE_COLS, importances), key=lambda kv: kv[1], reverse=True
        )
    }

    # Evaluate predefined real-world scenarios
    scenario_results = []
    for s in TEST_SCENARIOS:
        dp = compute_dewpoint_c(np.array([s["temperature_c"]]), np.array([s["humidity_pct"]]))[0]
        spread = max(0.0, s["temperature_c"] - float(dp))
        row = np.array(
            [[
                s["temperature_c"],
                s["pressure_hpa"],
                s["humidity_pct"],
                spread,
                s["wind_speed_ms"],
                s["hour"],
                s["precipitation"],
                s["month"],
            ]]
        )
        row_s = scaler.transform(row)
        p_red = float(clf.predict_proba(row_s)[0, 1])
        is_red = p_red >= threshold_prob
        vis_km = float(np.clip((reg_reduced if is_red else reg_clear).predict(row_s)[0], 0.0, 16.1))
        conf = p_red if is_red else (1.0 - p_red)
        scenario_results.append(
            {
                "name": s["name"],
                "temperature_c": s["temperature_c"],
                "humidity_pct": s["humidity_pct"],
                "wind_speed_ms": s["wind_speed_ms"],
                "pressure_hpa": s["pressure_hpa"],
                "visibility_km": round(vis_km, 2),
                "condition": "Reduced" if is_red else "Clear",
                "confidence_pct": round(conf * 100.0, 1),
                "reduced_prob": round(p_red, 4),
            }
        )

    metrics = {
        "model": name,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "threshold_prob": threshold_prob,
        "stage1_classifier": {
            "accuracy": round(float(accuracy_score(y_cls_test, preds_cls)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_cls_test, preds_cls)), 4),
            "precision_reduced": round(float(precision_score(y_cls_test, preds_cls, zero_division=0)), 4),
            "recall_reduced": round(float(recall_score(y_cls_test, preds_cls, zero_division=0)), 4),
            "f1_reduced": round(float(f1_score(y_cls_test, preds_cls, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_cls_test, probs)), 4),
            "confusion_matrix": {
                "true_clear": tn,
                "false_reduced": fp,
                "false_clear": fn,
                "true_reduced": tp,
            },
        },
        "stage2_reduced_only": {
            "mae_km": round(float(mean_absolute_error(red_true, red_pred)), 4),
            "rmse_km": round(float(root_mean_squared_error(red_true, red_pred)), 4),
            "r2": round(float(r2_score(red_true, red_pred)), 4),
            "n_samples": int(reduced_test_mask.sum()),
        },
        "end_to_end_pipeline": {
            "mae_km": round(float(mean_absolute_error(y_reg_test, preds_reg_e2e)), 4),
            "rmse_km": round(float(root_mean_squared_error(y_reg_test, preds_reg_e2e)), 4),
            "r2": round(float(r2_score(y_reg_test, preds_reg_e2e)), 4),
        },
        "feature_importance": feat_imp,
        "scenarios": scenario_results,
    }

    bundle = {
        "name": name,
        "features": FEATURE_COLS,
        "threshold_km": THRESHOLD_KM,
        "threshold_prob": threshold_prob,
        "scaler": scaler,
        "classifier": clf,
        "regressor_reduced": reg_reduced,
        "regressor_clear": reg_clear,
        "metrics": metrics,
    }
    return bundle


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading {DATA_PATH}...")
    df, stats = load_and_engineer(DATA_PATH)
    print(f"Dataset summary: {json.dumps(stats, indent=2)}")

    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y_cls = df["is_reduced"].to_numpy(dtype=np.int32)
    y_reg = df["visibility_km"].to_numpy(dtype=np.float32)

    X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = train_test_split(
        X, y_cls, y_reg, test_size=0.20, random_state=42, stratify=y_cls
    )
    print(f"Split -> Train: {len(X_train):,} | Test: {len(X_test):,}")

    # 1. Random Forest Two-Stage Architecture (matching PDF Slide 5)
    print("\nTraining Random Forest two-stage pipeline...")
    rf_bundle = evaluate_stage_pipeline(
        name="Random Forest",
        clf=RandomForestClassifier(
            n_estimators=120,
            max_depth=15,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        reg_reduced=RandomForestRegressor(
            n_estimators=120,
            max_depth=15,
            random_state=42,
            n_jobs=-1,
        ),
        reg_clear=RandomForestRegressor(
            n_estimators=120,
            max_depth=15,
            random_state=42,
            n_jobs=-1,
        ),
        scaler=StandardScaler(),
        X_train=X_train,
        y_cls_train=y_cls_train,
        y_reg_train=y_reg_train,
        X_test=X_test,
        y_cls_test=y_cls_test,
        y_reg_test=y_reg_test,
    )
    joblib.dump(rf_bundle, MODELS_DIR / "tabular_rf_bundle.joblib", compress=3)
    print(
        f"RF -> Acc: {rf_bundle['metrics']['stage1_classifier']['accuracy']:.4f} | "
        f"AUC: {rf_bundle['metrics']['stage1_classifier']['roc_auc']:.4f} | "
        f"Recall(Red): {rf_bundle['metrics']['stage1_classifier']['recall_reduced']:.4f} | "
        f"E2E MAE: {rf_bundle['metrics']['end_to_end_pipeline']['mae_km']:.3f} km | "
        f"E2E R2: {rf_bundle['metrics']['end_to_end_pipeline']['r2']:.4f}"
    )

    # 2. XGBoost Two-Stage Architecture (matching PDF Slide 5)
    print("\nTraining XGBoost two-stage pipeline...")
    n_neg = int((y_cls_train == 0).sum())
    n_pos = int((y_cls_train == 1).sum())
    scale_pos_weight = n_neg / max(n_pos, 1)

    xgb_bundle = evaluate_stage_pipeline(
        name="XGBoost",
        clf=XGBClassifier(
            n_estimators=260,
            max_depth=7,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
        ),
        reg_reduced=XGBRegressor(
            n_estimators=220,
            max_depth=6,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
        ),
        reg_clear=XGBRegressor(
            n_estimators=220,
            max_depth=6,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
        ),
        scaler=StandardScaler(),
        X_train=X_train,
        y_cls_train=y_cls_train,
        y_reg_train=y_reg_train,
        X_test=X_test,
        y_cls_test=y_cls_test,
        y_reg_test=y_reg_test,
    )
    joblib.dump(xgb_bundle, MODELS_DIR / "tabular_xgb_bundle.joblib", compress=3)
    print(
        f"XGB -> Acc: {xgb_bundle['metrics']['stage1_classifier']['accuracy']:.4f} | "
        f"AUC: {xgb_bundle['metrics']['stage1_classifier']['roc_auc']:.4f} | "
        f"Recall(Red): {xgb_bundle['metrics']['stage1_classifier']['recall_reduced']:.4f} | "
        f"E2E MAE: {xgb_bundle['metrics']['end_to_end_pipeline']['mae_km']:.3f} km | "
        f"E2E R2: {xgb_bundle['metrics']['end_to_end_pipeline']['r2']:.4f}"
    )

    summary = {
        "dataset": stats,
        "models": {
            "random_forest": rf_bundle["metrics"],
            "xgboost": xgb_bundle["metrics"],
        },
        "best_model": (
            "xgboost"
            if xgb_bundle["metrics"]["stage1_classifier"]["roc_auc"]
            >= rf_bundle["metrics"]["stage1_classifier"]["roc_auc"]
            else "random_forest"
        ),
    }
    (MODELS_DIR / "tabular_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\nSaved tabular models and metrics to {MODELS_DIR}")


if __name__ == "__main__":
    main()

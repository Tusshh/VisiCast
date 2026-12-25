"""VisiCast Weather Visibility FastAPI Server (Boosted XGBoost-Only Edition).

Two-stage meteorological visibility prediction powered strictly by XGBoost
(XGBClassifier Stage 1 + specialized XGBRegressor Stage 2) with 46 engineered
physics + harmonic features (and 25 past-only persistence/delta features for Nowcast).
"""
from __future__ import annotations

import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from train_tabular import build_lag_extra_row, build_single_engineered_row  # noqa: E402

logger = logging.getLogger("visicast")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

_tabular_cache: dict[str, dict[str, Any]] = {}
_tabular_metrics: dict[str, Any] = {}
_artifact_errors: dict[str, str] = {}

TABULAR_FILES = {
    "nowcast_8km": "tabular_nowcast_bundle.joblib",
    "hazard_4km": "tabular_hazard_4km_bundle.joblib",
    "xgboost": "tabular_xgb_bundle.joblib",
}


def _read_metrics() -> None:
    global _tabular_metrics
    filename = "tabular_metrics.json"
    path = MODELS_DIR / filename
    if not path.is_file():
        _artifact_errors[filename] = f"Missing file: {path}"
        return
    try:
        _tabular_metrics = json.loads(path.read_text(encoding="utf-8"))
        _artifact_errors.pop(filename, None)
    except Exception as exc:
        _artifact_errors[filename] = f"{type(exc).__name__}: {exc}"
        logger.exception("Could not read %s", filename)


def _load_bundle(filename: str, cache: dict[str, Any], key: str) -> dict[str, Any]:
    if key in cache:
        return cache[key]
    path = MODELS_DIR / filename
    if not path.is_file():
        message = f"Required model file is missing: {path}"
        _artifact_errors[filename] = message
        raise FileNotFoundError(message)
    try:
        bundle = joblib.load(path)
        cache[key] = bundle
        _artifact_errors.pop(filename, None)
        logger.info("Loaded XGBoost artifact: %s", filename)
        return bundle
    except Exception as exc:
        _artifact_errors[filename] = f"{type(exc).__name__}: {exc}"
        logger.exception("Could not load model artifact %s", filename)
        raise


def get_tabular_bundle(model_key: str) -> tuple[str, dict[str, Any]]:
    if model_key not in TABULAR_FILES:
        best = str(_tabular_metrics.get("best_model") or "nowcast_8km").lower()
        model_key = best if best in TABULAR_FILES else "xgboost"
    return model_key, _load_bundle(TABULAR_FILES[model_key], _tabular_cache, model_key)


def get_visibility_advisory(vis_km: float) -> tuple[str, str]:
    if vis_km >= 10.0:
        return "Optimal", "Excellent visibility across aviation, highway, and maritime corridors."
    if vis_km >= 8.0:
        return "Good", "Clear operating conditions; standard situational awareness advised."
    if vis_km >= 4.0:
        return "Moderate Risk", "Reduced visibility. Slow down in traffic and remain alert."
    if vis_km >= 1.5:
        return "High Risk", "Poor visibility due to mist, fog, or heavy precipitation. Use fog lights."
    return "Critical", "Severely reduced visibility. Avoid non-essential travel where possible."


def build_prediction_warnings(
    model_key: str,
    bundle: dict[str, Any],
    *,
    humidity_pct: float,
    wind_speed_ms: float,
    dewpoint_spread_c: float,
    precipitation: int,
    vis_lag1: float,
    reduced_prob: float,
    threshold_prob: float,
    vis_hard_km: float,
    vis_blended_km: float,
    is_reduced: bool,
) -> list[str]:
    warnings: list[str] = []

    if bundle.get("uses_lag"):
        looks_foggy_now = humidity_pct >= 92.0 and dewpoint_spread_c <= 1.5 and wind_speed_ms <= 3.0
        looks_dry_now = humidity_pct <= 55.0 and dewpoint_spread_c >= 6.0 and precipitation == 0
        if looks_foggy_now and vis_lag1 >= 10.0:
            warnings.append(
                f"Nowcast relies heavily on past visibility (~85% weight on vis_lag1={vis_lag1:.1f} km). "
                "Current air looks saturated/foggy — update lag values or switch to Instant (8 km) mode."
            )
        elif looks_dry_now and vis_lag1 < 6.0:
            warnings.append(
                f"Nowcast relies heavily on past visibility (~85% weight on vis_lag1={vis_lag1:.1f} km). "
                "Current air looks dry and clear — update lag values or switch to Instant (8 km) mode."
            )

    if precipitation == 1:
        warnings.append(
            "The Szeged training dataset only labels 112 rows (0.12%) with precipitation=1; "
            "active rain/snow impact may be underestimated."
        )

    if humidity_pct <= 25.0 and wind_speed_ms >= 10.0:
        warnings.append(
            "Hot/dry high-wind conditions (e.g., dust storms) have zero matching samples in the "
            "Szeged, Hungary training dataset, so predictions reflect clear central-European air."
        )

    if abs(vis_blended_km - vis_hard_km) >= 1.25:
        warnings.append(
            f"Borderline regime (P(Reduced)={reduced_prob * 100:.1f}% vs threshold {threshold_prob * 100:.1f}%): "
            f"hard-switch predicts {vis_hard_km:.2f} km while probability-blended E[vis] is {vis_blended_km:.2f} km."
        )
    elif (not is_reduced and vis_hard_km < float(bundle.get("threshold_km", 8.0))) or (
        is_reduced and vis_hard_km >= float(bundle.get("threshold_km", 8.0))
    ):
        warnings.append(
            "Stage-1 classifier and Stage-2 regressor sit on opposite sides of the visibility threshold."
        )

    if model_key == "xgboost" or model_key == "hazard_4km":
        if abs(reduced_prob - threshold_prob) < 0.08:
            warnings.append(
                f"Low margin near decision threshold ({threshold_prob * 100:.1f}%); interpret condition with caution."
            )

    return warnings


class PredictRequest(BaseModel):
    model: str | None = None
    temperature_c: float = Field(default=16.8, ge=-40.0, le=55.0)
    apparent_temperature_c: float | None = Field(default=None, ge=-55.0, le=65.0)
    humidity_pct: float = Field(default=68.0, ge=1.0, le=100.0)
    wind_speed_ms: float = Field(default=7.2, ge=0.0, le=50.0)
    pressure_hpa: float = Field(default=1008.0, ge=920.0, le=1080.0)
    hour: float = Field(default=12, ge=0, le=23)
    month: float = Field(default=5, ge=1, le=12)
    day_of_month: float = Field(default=15, ge=1, le=31)
    wind_bearing_deg: float = Field(default=180.0, ge=0.0, le=360.0)
    precipitation: float = Field(default=0, ge=0, le=1)
    vis_lag1: float = Field(default=12.0, ge=0.0, le=16.1)
    vis_lag2: float = Field(default=12.0, ge=0.0, le=16.1)
    vis_lag3: float | None = Field(default=None, ge=0.0, le=16.1)
    precip_lag1: float | None = Field(default=None, ge=0, le=1)
    temp_delta1: float = Field(default=0.0, ge=-25.0, le=25.0)
    rh_delta1: float = Field(default=0.0, ge=-80.0, le=80.0)
    pres_delta1: float = Field(default=0.0, ge=-30.0, le=30.0)
    spread_delta1: float = Field(default=0.0, ge=-25.0, le=25.0)
    wind_delta1: float = Field(default=0.0, ge=-30.0, le=30.0)
    use_blended: bool = True

    @field_validator(
        "temperature_c",
        "apparent_temperature_c",
        "humidity_pct",
        "wind_speed_ms",
        "pressure_hpa",
        "hour",
        "month",
        "day_of_month",
        "wind_bearing_deg",
        "precipitation",
        "vis_lag1",
        "vis_lag2",
        "vis_lag3",
        "precip_lag1",
        "temp_delta1",
        "rh_delta1",
        "pres_delta1",
        "spread_delta1",
        "wind_delta1",
        mode="before",
    )
    @classmethod
    def _reject_blank_or_nonfinite(cls, v: Any, info):
        if v is None or v == "":
            # Fall back to field default when optional/blank
            return cls.model_fields[info.field_name].default
        try:
            f = float(v)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Parameter '{info.field_name}' must be a valid number.") from exc
        if not np.isfinite(f):
            raise ValueError(f"Parameter '{info.field_name}' must be a finite number.")
        return f


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _read_metrics()
    yield


app = FastAPI(
    title="VisiCast Atmospheric Visibility API",
    description="Two-stage XGBoost meteorological visibility forecasting API (FastAPI).",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")
templates = Jinja2Templates(directory=str(ROOT / "templates"))


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError):
    messages = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err.get("loc", []) if p != "body")
        msg = err.get("msg", "Invalid value")
        messages.append(f"{loc}: {msg}" if loc else msg)
    return JSONResponse(status_code=400, content={"error": "; ".join(messages) or "Invalid request payload."})


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "VisiCast",
        "framework": "FastAPI",
        "algorithm": "XGBoost Only",
        "tabular_models_loaded": sorted(_tabular_cache.keys()),
        "available_tabular_models": list(TABULAR_FILES.keys()),
        "best_tabular_model": _tabular_metrics.get("best_model"),
        "artifact_errors": _artifact_errors,
    }


@app.get("/api/metrics")
def metrics():
    _read_metrics()
    return {
        "service": "VisiCast",
        "framework": "FastAPI",
        "algorithm": "XGBoost Only",
        "tabular": _tabular_metrics,
        "available_tabular_models": list(TABULAR_FILES.keys()),
    }


@app.post("/api/predict")
def predict_tabular(payload: PredictRequest):
    requested_model = str(
        payload.model or _tabular_metrics.get("best_model") or "nowcast_8km"
    ).lower()

    try:
        model_key, bundle = get_tabular_bundle(requested_model)
    except Exception as exc:
        logger.exception("Tabular XGBoost model could not be loaded")
        return JSONResponse(
            status_code=503,
            content={"error": f"Tabular model error: {type(exc).__name__}: {exc}"},
        )

    temp_c = float(payload.temperature_c)
    apparent_temp_c = temp_c if payload.apparent_temperature_c is None else float(payload.apparent_temperature_c)
    humidity_pct = float(payload.humidity_pct)
    wind_speed_ms = float(payload.wind_speed_ms)
    pressure_hpa = float(payload.pressure_hpa)
    hour = int(round(payload.hour))
    month = int(round(payload.month))
    day_of_month = int(round(payload.day_of_month))
    wind_bearing_deg = float(payload.wind_bearing_deg)
    precipitation = int(payload.precipitation >= 0.5)
    vis_lag1 = float(payload.vis_lag1)
    vis_lag2 = float(payload.vis_lag2)
    vis_lag3 = vis_lag2 if payload.vis_lag3 is None else float(payload.vis_lag3)
    precip_lag1 = precipitation if payload.precip_lag1 is None else int(payload.precip_lag1 >= 0.5)
    temp_delta1 = float(payload.temp_delta1)
    rh_delta1 = float(payload.rh_delta1)
    pres_delta1 = float(payload.pres_delta1)
    spread_delta1 = float(payload.spread_delta1)
    wind_delta1 = float(payload.wind_delta1)

    try:
        X_row, dewpoint_c, dewpoint_spread_c = build_single_engineered_row(
            temp_c,
            pressure_hpa,
            humidity_pct,
            wind_speed_ms,
            hour,
            precipitation,
            month,
            wind_bearing_deg,
            day_of_month,
            apparent_temp_c,
        )
        # Keep backward compatibility if an older 30-feature bundle is present
        base_width = X_row.shape[1]
        expected_base = len(bundle["feature_names"]) - (
            25 if bundle.get("uses_lag3") else (16 if bundle.get("uses_lag") else 0)
        )
        X_base = X_row[:, :expected_base] if expected_base < base_width else X_row

        if bundle.get("uses_lag"):
            extra = build_lag_extra_row(
                vis_lag1,
                vis_lag2,
                temp_delta1,
                rh_delta1,
                pres_delta1,
                spread_delta1,
                wind_delta1,
                vis_lag3=vis_lag3,
                precip_lag1=precip_lag1,
                temp_c=temp_c,
                rh_pct=humidity_pct,
            )
            if not bundle.get("uses_lag3"):
                extra = extra[:, :16]
            X_model = np.hstack([X_base, extra])
        else:
            X_model = X_base

        reduced_prob = float(bundle["classifier"].predict_proba(X_model)[0, 1])
        threshold_prob = float(bundle.get("threshold_prob", 0.5))
        is_reduced = reduced_prob >= threshold_prob

        vis_reduced_km = float(np.clip(bundle["regressor_reduced"].predict(X_model)[0], 0.0, 16.1))
        vis_clear_km = float(np.clip(bundle["regressor_clear"].predict(X_model)[0], 0.0, 16.1))
        vis_hard_km = vis_reduced_km if is_reduced else vis_clear_km
        vis_blended_km = float(
            np.clip(reduced_prob * vis_reduced_km + (1.0 - reduced_prob) * vis_clear_km, 0.0, 16.1)
        )
        vis_km = vis_blended_km if payload.use_blended else vis_hard_km
        confidence = reduced_prob if is_reduced else 1.0 - reduced_prob
        risk_level, advisory = get_visibility_advisory(vis_km)

        warnings = build_prediction_warnings(
            model_key,
            bundle,
            humidity_pct=humidity_pct,
            wind_speed_ms=wind_speed_ms,
            dewpoint_spread_c=dewpoint_spread_c,
            precipitation=precipitation,
            vis_lag1=vis_lag1,
            reduced_prob=reduced_prob,
            threshold_prob=threshold_prob,
            vis_hard_km=vis_hard_km,
            vis_blended_km=vis_blended_km,
            is_reduced=is_reduced,
        )

        telemetry = {
            "dewpoint_c": round(dewpoint_c, 2),
            "dewpoint_spread_c": round(dewpoint_spread_c, 2),
            "vpd_hpa": round(float(X_row[0, 11]), 2),
            "abs_humidity_gm3": round(float(X_row[0, 12]), 2),
            "fog_potential": round(float(X_row[0, 13]), 1),
            "mixing_ratio_gkg": round(float(X_row[0, 31]), 2),
            "air_density_kgm3": round(float(X_row[0, 32]), 3),
            "wet_bulb_c": round(float(X_row[0, 33]), 2),
            "lcl_m": round(float(X_row[0, 35]), 0),
        }

        return {
            "model_key": model_key,
            "model_name": bundle.get("name", model_key),
            "algorithm": "XGBoost",
            "prediction_mode": "blended" if payload.use_blended else "hard",
            "feature_count": int(X_model.shape[1]),
            "uses_lag": bool(bundle.get("uses_lag")),
            "visibility_km": round(vis_km, 2),
            "vis_hard_km": round(vis_hard_km, 2),
            "vis_blended_km": round(vis_blended_km, 2),
            "vis_clear_km": round(vis_clear_km, 2),
            "vis_reduced_km": round(vis_reduced_km, 2),
            "condition": "Reduced" if is_reduced else "Clear",
            "threshold_km": float(bundle.get("threshold_km", 8.0)),
            "threshold_prob": threshold_prob,
            "confidence_pct": round(confidence * 100.0, 1),
            "reduced_prob_pct": round(reduced_prob * 100.0, 1),
            "clear_prob_pct": round((1.0 - reduced_prob) * 100.0, 1),
            "risk_level": risk_level,
            "advisory": advisory,
            "warnings": warnings,
            "telemetry": telemetry,
            "inputs": {
                "temperature_c": round(temp_c, 1),
                "apparent_temperature_c": round(apparent_temp_c, 1),
                "humidity_pct": round(humidity_pct, 1),
                "wind_speed_ms": round(wind_speed_ms, 1),
                "pressure_hpa": round(pressure_hpa, 1),
                "hour": hour,
                "month": month,
                "day_of_month": day_of_month,
                "wind_bearing_deg": round(wind_bearing_deg, 0),
                "precipitation": precipitation,
                "dewpoint_c": round(dewpoint_c, 2),
                "dewpoint_spread_c": round(dewpoint_spread_c, 2),
                "vis_lag1": round(vis_lag1, 2),
                "vis_lag2": round(vis_lag2, 2),
                "vis_lag3": round(vis_lag3, 2),
                "precip_lag1": precip_lag1,
                "temp_delta1": round(temp_delta1, 2),
                "rh_delta1": round(rh_delta1, 2),
                "pres_delta1": round(pres_delta1, 2),
                "spread_delta1": round(spread_delta1, 2),
                "wind_delta1": round(wind_delta1, 2),
            },
        }
    except Exception as exc:
        logger.exception("Tabular XGBoost prediction failed")
        return JSONResponse(
            status_code=500,
            content={"error": f"Prediction failed: {type(exc).__name__}: {exc}"},
        )


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
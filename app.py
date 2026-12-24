"""Vista-range Dual-Mode Weather Visibility Flask API (Render-ready).

Model artifacts are loaded on demand to reduce startup memory on Render's
512 MB free instance. The CNN/PyTorch stack is imported only for CNN image
predictions.
"""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from PIL import Image, ImageFile

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from image_features import (  # noqa: E402
    CLASSES,
    compute_visual_metrics,
    estimate_visibility_from_prediction,
    extract_classical_vector,
)

ImageFile.LOAD_TRUNCATED_IMAGES = True

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
CORS(app)

# Keep only the artifacts actually requested in memory.
_tabular_cache: dict[str, dict[str, Any]] = {}
_image_cache: dict[str, dict[str, Any]] = {}
_tabular_metrics: dict[str, Any] = {}
_image_metrics: dict[str, Any] = {}
_artifact_errors: dict[str, str] = {}
_cnn_backbone = None
_cnn_transform = None

TABULAR_FILES = {
    "random_forest": "tabular_rf_bundle.joblib",
    "xgboost": "tabular_xgb_bundle.joblib",
}
IMAGE_FILES = {
    "mobilenet_lr": "image_mobilenet_lr.joblib",
    "mobilenet_mlp": "image_mobilenet_mlp.joblib",
    "classical_rf": "image_classical_rf.joblib",
}


def _read_metrics() -> None:
    """Metrics are small JSON files; load them without loading model binaries."""
    global _tabular_metrics, _image_metrics
    for filename, target in (
        ("tabular_metrics.json", "tabular"),
        ("image_metrics.json", "image"),
    ):
        path = MODELS_DIR / filename
        if not path.is_file():
            _artifact_errors[filename] = f"Missing file: {path}"
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if target == "tabular":
                _tabular_metrics = data
            else:
                _image_metrics = data
            _artifact_errors.pop(filename, None)
        except Exception as exc:
            _artifact_errors[filename] = f"{type(exc).__name__}: {exc}"
            app.logger.exception("Could not read %s", filename)


def _load_bundle(filename: str, cache: dict, key: str):
    """Load one joblib file on first use and cache it for later requests."""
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
        app.logger.info("Loaded model artifact: %s", filename)
        return bundle
    except Exception as exc:
        _artifact_errors[filename] = f"{type(exc).__name__}: {exc}"
        app.logger.exception("Could not load model artifact %s", filename)
        raise


def get_tabular_bundle(model_key: str):
    if model_key not in TABULAR_FILES:
        model_key = "xgboost" if "xgboost" in TABULAR_FILES else "random_forest"
    return model_key, _load_bundle(TABULAR_FILES[model_key], _tabular_cache, model_key)


def get_image_bundle(model_key: str):
    if model_key not in IMAGE_FILES:
        model_key = str(_image_metrics.get("best_model") or "classical_rf").lower()
    if model_key not in IMAGE_FILES:
        model_key = "classical_rf"
    return model_key, _load_bundle(IMAGE_FILES[model_key], _image_cache, model_key)


def compute_dewpoint_c(temp_c: float, rh_pct: float) -> float:
    a, b = 17.625, 243.04
    rh_safe = max(1.0, min(100.0, rh_pct)) / 100.0
    gamma = float(np.log(rh_safe)) + (a * temp_c) / (b + temp_c)
    return (b * gamma) / (a - gamma)


def parse_float(data: dict, key: str, lo: float, hi: float, default: float) -> float:
    try:
        value = float(data.get(key, default))
    except (TypeError, ValueError):
        raise ValueError(f"Parameter '{key}' must be a valid number.")
    if not np.isfinite(value) or not lo <= value <= hi:
        raise ValueError(f"Parameter '{key}' must be between {lo} and {hi}.")
    return value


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


def get_cnn_extractor():
    """Import PyTorch only if a CNN image prediction is requested."""
    global _cnn_backbone, _cnn_transform
    if _cnn_backbone is None:
        try:
            import torch
            from torchvision import models, transforms
        except Exception as exc:
            raise RuntimeError(
                "CNN image prediction needs compatible torch and torchvision packages."
            ) from exc

        weights = models.MobileNet_V2_Weights.DEFAULT
        backbone = models.mobilenet_v2(weights=weights)
        backbone.classifier = torch.nn.Identity()
        backbone.eval()
        _cnn_backbone = backbone
        _cnn_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
    return _cnn_backbone, _cnn_transform


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "tabular_models_loaded": sorted(_tabular_cache.keys()),
        "image_models_loaded": sorted(_image_cache.keys()),
        "best_tabular_model": _tabular_metrics.get("best_model"),
        "best_image_model": _image_metrics.get("best_model"),
        "artifact_errors": _artifact_errors,
    })


@app.get("/api/metrics")
def metrics():
    return jsonify({
        "tabular": _tabular_metrics,
        "image": _image_metrics,
        "available_tabular_models": list(TABULAR_FILES.keys()),
        "available_image_models": list(IMAGE_FILES.keys()),
    })


@app.post("/api/predict")
def predict_tabular():
    payload = request.get_json(silent=True) or {}
    requested_model = str(
        payload.get("model") or _tabular_metrics.get("best_model") or "xgboost"
    ).lower()

    try:
        model_key, bundle = get_tabular_bundle(requested_model)
        temp_c = parse_float(payload, "temperature_c", -40.0, 55.0, 16.8)
        humidity_pct = parse_float(payload, "humidity_pct", 1.0, 100.0, 68.0)
        wind_speed_ms = parse_float(payload, "wind_speed_ms", 0.0, 50.0, 7.2)
        pressure_hpa = parse_float(payload, "pressure_hpa", 920.0, 1080.0, 1008.0)
        hour = int(round(parse_float(payload, "hour", 0, 23, 12)))
        month = int(round(parse_float(payload, "month", 1, 12, 5)))
        precipitation = int(parse_float(payload, "precipitation", 0, 1, 0) >= 0.5)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Tabular model could not be loaded or used")
        return jsonify({"error": f"Tabular model error: {type(exc).__name__}: {exc}"}), 503

    try:
        dewpoint_c = compute_dewpoint_c(temp_c, humidity_pct)
        dewpoint_spread_c = max(0.0, temp_c - dewpoint_c)
        X_row = np.array([[
            temp_c, pressure_hpa, humidity_pct, dewpoint_spread_c,
            wind_speed_ms, hour, precipitation, month,
        ]], dtype=np.float32)
        X_scaled = bundle["scaler"].transform(X_row)

        reduced_prob = float(bundle["classifier"].predict_proba(X_scaled)[0, 1])
        threshold_prob = float(bundle.get("threshold_prob", 0.5))
        is_reduced = reduced_prob >= threshold_prob
        regressor = bundle["regressor_reduced"] if is_reduced else bundle["regressor_clear"]
        vis_km = float(np.clip(regressor.predict(X_scaled)[0], 0.0, 16.1))
        confidence = reduced_prob if is_reduced else 1.0 - reduced_prob
        risk_level, advisory = get_visibility_advisory(vis_km)

        return jsonify({
            "model_key": model_key,
            "model_name": bundle.get("name", model_key),
            "visibility_km": round(vis_km, 2),
            "condition": "Reduced" if is_reduced else "Clear",
            "threshold_km": bundle.get("threshold_km", 8.0),
            "confidence_pct": round(confidence * 100.0, 1),
            "reduced_prob_pct": round(reduced_prob * 100.0, 1),
            "clear_prob_pct": round((1.0 - reduced_prob) * 100.0, 1),
            "risk_level": risk_level,
            "advisory": advisory,
            "inputs": {
                "temperature_c": round(temp_c, 1),
                "humidity_pct": round(humidity_pct, 1),
                "wind_speed_ms": round(wind_speed_ms, 1),
                "pressure_hpa": round(pressure_hpa, 1),
                "hour": hour,
                "month": month,
                "precipitation": precipitation,
                "dewpoint_c": round(dewpoint_c, 2),
                "dewpoint_spread_c": round(dewpoint_spread_c, 2),
            },
        })
    except Exception as exc:
        app.logger.exception("Tabular prediction failed")
        return jsonify({"error": f"Prediction failed: {type(exc).__name__}: {exc}"}), 500


@app.post("/api/predict-image")
def predict_image():
    payload = request.get_json(silent=True) or {}
    requested_model = (
        request.form.get("model")
        or payload.get("model")
        or _image_metrics.get("best_model")
        or "classical_rf"
    )

    try:
        model_key, bundle = get_image_bundle(str(requested_model).lower())
    except Exception as exc:
        app.logger.exception("Image model could not be loaded")
        return jsonify({"error": f"Image model error: {type(exc).__name__}: {exc}"}), 503

    img_bytes = None
    if "image" in request.files and request.files["image"].filename:
        img_bytes = request.files["image"].read()
    else:
        sample_name = payload.get("sample")
        if sample_name:
            safe_name = Path(str(sample_name)).name
            sample_path = ROOT / "static" / "samples" / safe_name
            if sample_path.is_file():
                img_bytes = sample_path.read_bytes()

    if not img_bytes:
        return jsonify({"error": "Please upload an image or choose a sample image."}), 400

    try:
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception:
        return jsonify({"error": "Invalid or corrupted image file."}), 400

    try:
        visual_metrics = compute_visual_metrics(img)
        classes = bundle.get("classes", CLASSES)

        if bundle.get("backbone") == "classical_haze_72d" or model_key == "classical_rf":
            vector = extract_classical_vector(img).reshape(1, -1)
            probabilities_array = bundle["model"].predict_proba(vector)[0]
        else:
            import torch
            backbone, transform = get_cnn_extractor()
            tensor = transform(img).unsqueeze(0)
            with torch.inference_mode():
                embedding = backbone(tensor).cpu().numpy().astype(np.float32)
            probabilities_array = bundle["model"].predict_proba(embedding)[0]

        probabilities = {
            cls: round(float(prob), 4)
            for cls, prob in zip(classes, probabilities_array)
        }
        top_class = max(probabilities, key=probabilities.get)
        confidence_pct = round(probabilities[top_class] * 100.0, 1)
        visibility_estimate = estimate_visibility_from_prediction(
            probabilities, visual_metrics
        )

        return jsonify({
            "model_key": model_key,
            "model_name": bundle.get("metrics", {}).get("name", model_key),
            "predicted_class": top_class,
            "confidence_pct": confidence_pct,
            "probabilities": probabilities,
            "visual_metrics": visual_metrics,
            "visibility_estimate": visibility_estimate,
        })
    except Exception as exc:
        app.logger.exception("Image prediction failed")
        return jsonify({"error": f"Image prediction failed: {type(exc).__name__}: {exc}"}), 500


_read_metrics()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "10000"))
    app.run(host="0.0.0.0", port=port, debug=False)

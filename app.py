"""
Vista-range Dual-Mode Weather Visibility Flask REST API.
Serves:
  - Tabular two-stage visibility prediction (Random Forest & XGBoost)
  - Image-based weather & visibility analysis (MobileNetV2 CNN transfer learning & Classical Haze RF)
  - Real training/evaluation metrics and sample gallery metadata
  - Interactive dark-themed HTML5/CSS3/JS dashboard
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from PIL import Image, ImageFile
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
sys.path.insert(0, str(ROOT / "scripts"))

from image_features import (  # noqa: E402
    CLASSES,
    compute_visual_metrics,
    estimate_visibility_from_prediction,
    extract_classical_vector,
)

ImageFile.LOAD_TRUNCATED_IMAGES = True

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024  # 12 MB upload limit
CORS(app)

# Lazy/global model caches
_tabular_models: dict[str, dict] = {}
_tabular_metrics: dict = {}
_image_models: dict[str, dict] = {}
_image_metrics: dict = {}
_cnn_backbone = None
_cnn_transform = None


def compute_dewpoint_c(temp_c: float, rh_pct: float) -> float:
    a, b = 17.625, 243.04
    rh_safe = max(1.0, min(100.0, rh_pct)) / 100.0
    gamma = float(np.log(rh_safe)) + (a * temp_c) / (b + temp_c)
    return (b * gamma) / (a - gamma)


def load_artifacts() -> None:
    global _tabular_metrics, _image_metrics
    for key, fname in [
        ("random_forest", "tabular_rf_bundle.joblib"),
        ("xgboost", "tabular_xgb_bundle.joblib"),
    ]:
        path = MODELS_DIR / fname
        if path.exists():
            _tabular_models[key] = joblib.load(path)

    tm_path = MODELS_DIR / "tabular_metrics.json"
    if tm_path.exists():
        _tabular_metrics = json.loads(tm_path.read_text(encoding="utf-8"))

    for key, fname in [
        ("mobilenet_lr", "image_mobilenet_lr.joblib"),
        ("mobilenet_mlp", "image_mobilenet_mlp.joblib"),
        ("classical_rf", "image_classical_rf.joblib"),
    ]:
        path = MODELS_DIR / fname
        if path.exists():
            _image_models[key] = joblib.load(path)

    im_path = MODELS_DIR / "image_metrics.json"
    if im_path.exists():
        _image_metrics = json.loads(im_path.read_text(encoding="utf-8"))


def get_cnn_extractor():
    global _cnn_backbone, _cnn_transform
    if _cnn_backbone is None:
        weights = models.MobileNet_V2_Weights.DEFAULT
        backbone = models.mobilenet_v2(weights=weights)
        backbone.classifier = torch.nn.Identity()
        backbone.eval()
        _cnn_backbone = backbone
        _cnn_transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
    return _cnn_backbone, _cnn_transform


def get_visibility_advisory(vis_km: float) -> tuple[str, str]:
    if vis_km >= 10.0:
        return "Optimal", "Excellent visibility across aviation, highway, and maritime corridors."
    if vis_km >= 8.0:
        return "Good", "Clear operating conditions; standard situational awareness advised."
    if vis_km >= 4.0:
        return "Moderate Risk", "Reduced visibility. Slow down in traffic and verify visual flight rules (VFR)."
    if vis_km >= 1.5:
        return "High Risk", "Poor visibility due to mist, fog, or heavy precipitation. Use low-beam/fog lights."
    return "Critical", "Severe low-visibility hazard. Restrict non-essential travel; IFR-only flight operations."


def parse_float(data: dict, key: str, lo: float, hi: float, default: float) -> float:
    raw = data.get(key, default)
    try:
        val = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"Parameter '{key}' must be a valid number.")
    if not (lo <= val <= hi):
        raise ValueError(f"Parameter '{key}' must be between {lo} and {hi}.")
    return val


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "tabular_models": sorted(_tabular_models.keys()),
            "image_models": sorted(_image_models.keys()),
            "best_tabular_model": _tabular_metrics.get("best_model"),
            "best_image_model": _image_metrics.get("best_model"),
        }
    )


@app.get("/api/metrics")
def metrics():
    return jsonify(
        {
            "tabular": _tabular_metrics,
            "image": _image_metrics,
            "available_tabular_models": sorted(_tabular_models.keys()),
            "available_image_models": sorted(_image_models.keys()),
        }
    )


@app.post("/api/predict")
def predict_tabular():
    if not _tabular_models:
        return jsonify({"error": "No tabular models are loaded. Run scripts/train_tabular.py first."}), 503

    payload = request.get_json(silent=True) or {}
    model_key = str(payload.get("model", _tabular_metrics.get("best_model", "xgboost"))).lower()
    if model_key not in _tabular_models:
        model_key = next(iter(_tabular_models.keys()))

    try:
        temp_c = parse_float(payload, "temperature_c", -40.0, 55.0, 16.8)
        humidity_pct = parse_float(payload, "humidity_pct", 1.0, 100.0, 68.0)
        wind_speed_ms = parse_float(payload, "wind_speed_ms", 0.0, 50.0, 7.2)
        pressure_hpa = parse_float(payload, "pressure_hpa", 920.0, 1080.0, 1008.0)
        hour = int(round(parse_float(payload, "hour", 0, 23, 12)))
        month = int(round(parse_float(payload, "month", 1, 12, 5)))
        precipitation = 1 if float(payload.get("precipitation", 0)) >= 0.5 else 0
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    dewpoint_c = compute_dewpoint_c(temp_c, humidity_pct)
    dewpoint_spread_c = max(0.0, temp_c - dewpoint_c)

    bundle = _tabular_models[model_key]
    X_row = np.array(
        [[
            temp_c,
            pressure_hpa,
            humidity_pct,
            dewpoint_spread_c,
            wind_speed_ms,
            hour,
            precipitation,
            month,
        ]],
        dtype=np.float32,
    )
    X_scaled = bundle["scaler"].transform(X_row)

    reduced_prob = float(bundle["classifier"].predict_proba(X_scaled)[0, 1])
    threshold_prob = float(bundle.get("threshold_prob", 0.5))
    is_reduced = reduced_prob >= threshold_prob

    reg = bundle["regressor_reduced"] if is_reduced else bundle["regressor_clear"]
    vis_km = float(np.clip(reg.predict(X_scaled)[0], 0.0, 16.1))
    confidence = reduced_prob if is_reduced else (1.0 - reduced_prob)
    risk_level, advisory = get_visibility_advisory(vis_km)

    return jsonify(
        {
            "model_key": model_key,
            "model_name": bundle["name"],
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
        }
    )


@app.post("/api/predict-image")
def predict_image():
    if not _image_models:
        return jsonify({"error": "No image models are loaded. Run scripts/train_image.py first."}), 503

    model_key = str(
        request.form.get("model")
        or (request.get_json(silent=True) or {}).get("model")
        or _image_metrics.get("best_model", "mobilenet_lr")
    ).lower()
    if model_key not in _image_models:
        model_key = next(iter(_image_models.keys()))

    img_bytes: bytes | None = None
    if "image" in request.files and request.files["image"].filename:
        img_bytes = request.files["image"].read()
    else:
        payload = request.get_json(silent=True) or {}
        sample_name = payload.get("sample")
        if sample_name:
            # Restrict strictly to basename inside static/samples
            safe_name = Path(str(sample_name)).name
            sample_path = ROOT / "static" / "samples" / safe_name
            if sample_path.is_file():
                img_bytes = sample_path.read_bytes()

    if not img_bytes:
        return jsonify({"error": "Please upload an image file or choose a sample image."}), 400

    try:
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception:
        return jsonify({"error": "Invalid or corrupted image file."}), 400

    visual_metrics = compute_visual_metrics(img)
    bundle = _image_models[model_key]
    classes = bundle.get("classes", CLASSES)

    if bundle.get("backbone") == "classical_haze_72d":
        vec = extract_classical_vector(img).reshape(1, -1)
        probs_arr = bundle["model"].predict_proba(vec)[0]
    else:
        backbone, tf = get_cnn_extractor()
        tensor = tf(img).unsqueeze(0)
        with torch.inference_mode():
            emb = backbone(tensor).cpu().numpy().astype(np.float32)
        probs_arr = bundle["model"].predict_proba(emb)[0]

    probabilities = {cls: round(float(p), 4) for cls, p in zip(classes, probs_arr)}
    top_class = max(probabilities, key=probabilities.get)
    confidence_pct = round(probabilities[top_class] * 100.0, 1)
    vis_est = estimate_visibility_from_prediction(probabilities, visual_metrics)

    return jsonify(
        {
            "model_key": model_key,
            "model_name": bundle["metrics"]["name"],
            "predicted_class": top_class,
            "confidence_pct": confidence_pct,
            "probabilities": probabilities,
            "visual_metrics": visual_metrics,
            "visibility_estimate": vis_est,
        }
    )


load_artifacts()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)

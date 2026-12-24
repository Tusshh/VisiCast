"""
Shared image feature extraction and visual visibility heuristic utilities.
Used by both scripts/train_image.py and app.py to eliminate train/serve skew.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

CLASSES = ["Cloudy", "Foggy", "Rainy", "Snowy", "Sunny"]

# Reference meteorological visibility ranges associated with discrete weather classes
# (clearly labeled as heuristic estimates since image datasets lack transmissometer km labels)
CLASS_VISIBILITY_PROFILE = {
    "Sunny": {"tier": "Clear", "base_km": 15.2, "range_km": [12.0, 16.1], "advisory": "Optimal visibility for road, marine, and aviation operations."},
    "Cloudy": {"tier": "Clear", "base_km": 11.8, "range_km": [8.5, 15.0], "advisory": "Good horizontal visibility; monitor cloud ceiling for aviation."},
    "Snowy": {"tier": "Reduced", "base_km": 5.8, "range_km": [2.0, 9.5], "advisory": "Moderate-to-reduced visibility possible during active snowfall or glare."},
    "Rainy": {"tier": "Reduced", "base_km": 6.4, "range_km": [3.0, 10.0], "advisory": "Reduced contrast and wet-road spray; allow extra stopping distance."},
    "Foggy": {"tier": "Severely Reduced", "base_km": 1.4, "range_km": [0.2, 4.5], "advisory": "High-risk low visibility. Use fog lights, slow down, and check aviation minimums."},
}


def compute_visual_metrics(img: Image.Image) -> dict:
    """Compute interpretable atmospheric haze, contrast, brightness, and sharpness metrics."""
    rgb_small = img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb_small, dtype=np.float32) / 255.0

    # Luminance (Rec. 709)
    gray = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    brightness = float(gray.mean())
    contrast = float(gray.std())

    # HSV saturation proxy
    cmax = arr.max(axis=2)
    cmin = arr.min(axis=2)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-5, delta / (cmax + 1e-5), 0.0)
    saturation = float(sat.mean())

    # Dark Channel Prior (DCP) haze proxy (He et al.): higher mean dark channel => heavier haze/fog
    min_rgb = arr.min(axis=2)
    # Approximate 15x15 local minimum using Pillow MinFilter on uint8
    min_img = Image.fromarray((min_rgb * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(9))
    dark_channel = float(np.asarray(min_img, dtype=np.float32).mean() / 255.0)

    # Edge density / sharpness proxy via discrete Laplacian variance
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    sharpness = float(lap.var())

    # Sky/upper-third haze score (foggy scenes show bright, low-saturation upper region)
    upper = gray[:75, :]
    upper_brightness = float(upper.mean())
    upper_contrast = float(upper.std())

    # Composite haze index in [0, 1]
    haze_index = float(
        np.clip(
            0.48 * dark_channel
            + 0.28 * (1.0 - np.clip(contrast * 3.0, 0.0, 1.0))
            + 0.24 * (1.0 - np.clip(saturation * 2.2, 0.0, 1.0)),
            0.0,
            1.0,
        )
    )

    return {
        "brightness": round(brightness, 3),
        "contrast": round(contrast, 3),
        "saturation": round(saturation, 3),
        "dark_channel": round(dark_channel, 3),
        "sharpness": round(sharpness, 5),
        "upper_brightness": round(upper_brightness, 3),
        "upper_contrast": round(upper_contrast, 3),
        "haze_index": round(haze_index, 3),
    }


def extract_classical_vector(img: Image.Image) -> np.ndarray:
    """Extract a compact 72-D color/HSV/haze/texture feature vector for the RF baseline."""
    rgb_small = img.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb_small, dtype=np.float32) / 255.0
    hsv = np.asarray(rgb_small.convert("HSV"), dtype=np.float32) / 255.0

    feats: list[np.ndarray] = []
    # RGB histograms (12 bins * 3 = 36)
    for c in range(3):
        hist, _ = np.histogram(arr[:, :, c], bins=12, range=(0.0, 1.0), density=True)
        feats.append(hist)
    # HSV histograms (8 bins * 3 = 24)
    for c in range(3):
        hist, _ = np.histogram(hsv[:, :, c], bins=8, range=(0.0, 1.0), density=True)
        feats.append(hist)

    # Spatial mean/std statistics (RGB + HSV upper vs lower) + haze metrics (12)
    vm = compute_visual_metrics(img)
    stats = np.array(
        [
            vm["brightness"],
            vm["contrast"],
            vm["saturation"],
            vm["dark_channel"],
            vm["sharpness"] * 100.0,
            vm["upper_brightness"],
            vm["upper_contrast"],
            vm["haze_index"],
            float(arr[:, :, 0].mean() - arr[:, :, 2].mean()),  # warm vs cool tint
            float(hsv[:42, :, 1].mean()),  # sky saturation
            float(arr[85:, :, :].std()),   # foreground contrast
            float((arr.mean(axis=2) > 0.85).mean()),  # highlight/snow/bright-fog fraction
        ],
        dtype=np.float32,
    )
    feats.append(stats)
    return np.concatenate(feats).astype(np.float32)


def estimate_visibility_from_prediction(
    probabilities: dict[str, float], visual_metrics: dict
) -> dict:
    """
    Estimate visibility km range and condition tier from predicted weather class
    probabilities modulated by the image's Dark Channel haze index.
    """
    top_class = max(probabilities, key=probabilities.get)
    profile = CLASS_VISIBILITY_PROFILE[top_class]

    # Probability-weighted expected baseline visibility
    weighted_base = sum(
        probabilities[cls] * CLASS_VISIBILITY_PROFILE[cls]["base_km"]
        for cls in probabilities
    )
    # Modulate slightly with visual haze index (0 = crystal clear, 1 = dense fog)
    haze = visual_metrics["haze_index"]
    haze_factor = float(np.clip(1.22 - 0.55 * haze, 0.55, 1.15))
    est_km = float(np.clip(weighted_base * haze_factor, 0.2, 16.1))

    if est_km >= 8.0:
        condition = "Clear"
    elif est_km >= 4.0:
        condition = "Reduced"
    else:
        condition = "Severely Reduced"

    return {
        "predicted_class": top_class,
        "condition": condition,
        "estimated_visibility_km": round(est_km, 1),
        "reference_range_km": profile["range_km"],
        "advisory": profile["advisory"],
        "note": "Heuristic visibility range combining weather-class probabilities and Dark Channel haze index.",
    }

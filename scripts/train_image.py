"""
Train and compare image-based weather & visibility classifiers on the user's
local weather_dataset (5,500 images across Cloudy, Foggy, Rainy, Snowy, Sunny).

Models compared on the exact same stratified 80/20 split:
  1. Transfer Learning CNN: Frozen MobileNetV2 (ImageNet) embeddings + LogisticRegression head
  2. Transfer Learning CNN (MLP): Frozen MobileNetV2 embeddings + MLPClassifier head
  3. Classical Baseline: 72-D Color/HSV/Haze/Texture features + RandomForestClassifier

Also exports 2 lightweight sample thumbnails per class into static/samples/
for one-click testing in the dashboard UI.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image, ImageFile
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from image_features import CLASSES, extract_classical_vector  # noqa: E402

ImageFile.LOAD_TRUNCATED_IMAGES = True

DATASET_DIR = Path(r"c:\Users\tusha\Downloads\archive\weather_dataset\weather_dataset")
MODELS_DIR = ROOT / "models"
SAMPLES_DIR = ROOT / "static" / "samples"
BATCH_SIZE = 32


def collect_image_paths() -> tuple[list[Path], list[int]]:
    paths: list[Path] = []
    labels: list[int] = []
    for idx, cls in enumerate(CLASSES):
        cls_dir = DATASET_DIR / cls
        if not cls_dir.exists():
            raise FileNotFoundError(f"Missing class directory: {cls_dir}")
        imgs = sorted(
            p for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        print(f"Found {len(imgs):4d} images for {cls}")
        for p in imgs:
            paths.append(p)
            labels.append(idx)
    return paths, labels


def export_sample_images(paths: list[Path], labels: list[int]) -> list[dict]:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    exported = []
    counts = {cls: 0 for cls in CLASSES}
    for p, lbl in zip(paths, labels):
        cls = CLASSES[lbl]
        if counts[cls] >= 2:
            continue
        try:
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((480, 360), Image.Resampling.LANCZOS)
                out_name = f"{cls.lower()}_{counts[cls] + 1}.jpg"
                rgb.save(SAMPLES_DIR / out_name, format="JPEG", quality=82)
                counts[cls] += 1
                exported.append({"class": cls, "filename": out_name, "url": f"/static/samples/{out_name}"})
        except Exception:
            continue
    return exported


def extract_features(paths: list[Path], labels: list[int]):
    device = torch.device("cpu")
    print("\nLoading pretrained MobileNetV2 backbone...")
    weights = models.MobileNet_V2_Weights.DEFAULT
    backbone = models.mobilenet_v2(weights=weights)
    backbone.classifier = torch.nn.Identity()
    backbone.eval().to(device)

    tf = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    cnn_feats: list[np.ndarray] = []
    classical_feats: list[np.ndarray] = []
    valid_labels: list[int] = []
    valid_paths: list[str] = []
    skipped = 0

    batch_tensors: list[torch.Tensor] = []
    t0 = time.time()

    with torch.inference_mode():
        for i, (p, lbl) in enumerate(zip(paths, labels), start=1):
            try:
                with Image.open(p) as im:
                    rgb = im.convert("RGB")
                    c_vec = extract_classical_vector(rgb)
                    tensor = tf(rgb)
            except Exception:
                skipped += 1
                continue

            classical_feats.append(c_vec)
            valid_labels.append(lbl)
            valid_paths.append(str(p))
            batch_tensors.append(tensor)

            if len(batch_tensors) == BATCH_SIZE:
                xb = torch.stack(batch_tensors).to(device)
                emb = backbone(xb).cpu().numpy().astype(np.float32)
                cnn_feats.append(emb)
                batch_tensors.clear()

            if i % 500 == 0 or i == len(paths):
                elapsed = time.time() - t0
                print(f"Processed {i}/{len(paths)} images (skipped={skipped}) in {elapsed:.1f}s", flush=True)

        if batch_tensors:
            xb = torch.stack(batch_tensors).to(device)
            emb = backbone(xb).cpu().numpy().astype(np.float32)
            cnn_feats.append(emb)
            batch_tensors.clear()

    X_cnn = np.vstack(cnn_feats)
    X_cls = np.vstack(classical_feats)
    y = np.asarray(valid_labels, dtype=np.int32)
    return X_cnn, X_cls, y, valid_paths, skipped


def evaluate_model(name: str, model, X_train, y_train, X_test, y_test) -> dict:
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = float(accuracy_score(y_test, preds))
    f1_mac = float(f1_score(y_test, preds, average="macro"))
    cm = confusion_matrix(y_test, preds).tolist()
    report = classification_report(y_test, preds, target_names=CLASSES, output_dict=True)
    per_class = {
        cls: {
            "precision": round(float(report[cls]["precision"]), 4),
            "recall": round(float(report[cls]["recall"]), 4),
            "f1": round(float(report[cls]["f1-score"]), 4),
            "support": int(report[cls]["support"]),
        }
        for cls in CLASSES
    }
    print(f"{name:32s} -> Acc: {acc:.4f} | Macro-F1: {f1_mac:.4f}")
    return {
        "name": name,
        "accuracy": round(acc, 4),
        "macro_f1": round(f1_mac, 4),
        "confusion_matrix": cm,
        "per_class": per_class,
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    paths, labels = collect_image_paths()
    exported_samples = export_sample_images(paths, labels)
    print(f"Exported {len(exported_samples)} sample thumbnails to {SAMPLES_DIR}")

    X_cnn, X_classical, y, _, skipped = extract_features(paths, labels)
    print(f"\nValid images: {len(y)} (skipped corrupt: {skipped})")
    print(f"CNN feature shape: {X_cnn.shape} | Classical feature shape: {X_classical.shape}")

    idx = np.arange(len(y))
    idx_train, idx_test = train_test_split(idx, test_size=0.20, random_state=42, stratify=y)
    y_train, y_test = y[idx_train], y[idx_test]

    # 1. MobileNetV2 + Logistic Regression
    cnn_lr = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.25, max_iter=1000, random_state=42)),
        ]
    )
    m_cnn_lr = evaluate_model(
        "MobileNetV2 + LogisticRegression",
        cnn_lr,
        X_cnn[idx_train], y_train,
        X_cnn[idx_test], y_test,
    )

    # 2. MobileNetV2 + MLP Classifier
    cnn_mlp = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                MLPClassifier(
                    hidden_layer_sizes=(256, 64),
                    alpha=1e-2,
                    early_stopping=True,
                    max_iter=60,
                    random_state=42,
                ),
            ),
        ]
    )
    m_cnn_mlp = evaluate_model(
        "MobileNetV2 + MLP Head",
        cnn_mlp,
        X_cnn[idx_train], y_train,
        X_cnn[idx_test], y_test,
    )

    # 3. Classical Color/HSV/Haze Baseline + Random Forest
    cls_rf = RandomForestClassifier(
        n_estimators=220,
        max_depth=18,
        random_state=42,
        n_jobs=-1,
    )
    m_cls_rf = evaluate_model(
        "Classical Haze/Color + RF",
        cls_rf,
        X_classical[idx_train], y_train,
        X_classical[idx_test], y_test,
    )

    best_cnn_key, best_cnn_model, best_cnn_metrics = (
        ("mobilenet_mlp", cnn_mlp, m_cnn_mlp)
        if m_cnn_mlp["macro_f1"] > m_cnn_lr["macro_f1"]
        else ("mobilenet_lr", cnn_lr, m_cnn_lr)
    )

    joblib.dump(
        {"classes": CLASSES, "backbone": "mobilenet_v2", "model": cnn_lr, "metrics": m_cnn_lr},
        MODELS_DIR / "image_mobilenet_lr.joblib",
        compress=3,
    )
    joblib.dump(
        {"classes": CLASSES, "backbone": "mobilenet_v2", "model": cnn_mlp, "metrics": m_cnn_mlp},
        MODELS_DIR / "image_mobilenet_mlp.joblib",
        compress=3,
    )
    joblib.dump(
        {"classes": CLASSES, "backbone": "classical_haze_72d", "model": cls_rf, "metrics": m_cls_rf},
        MODELS_DIR / "image_classical_rf.joblib",
        compress=3,
    )

    summary = {
        "dataset": {
            "source": "Local weather_dataset (Cloudy, Foggy, Rainy, Snowy, Sunny)",
            "total_images": int(len(y)),
            "skipped_corrupt": int(skipped),
            "train_images": int(len(idx_train)),
            "test_images": int(len(idx_test)),
            "classes": CLASSES,
            "class_counts": {cls: int((y == i).sum()) for i, cls in enumerate(CLASSES)},
        },
        "models": {
            "mobilenet_lr": m_cnn_lr,
            "mobilenet_mlp": m_cnn_mlp,
            "classical_rf": m_cls_rf,
        },
        "best_model": best_cnn_key if best_cnn_metrics["macro_f1"] >= m_cls_rf["macro_f1"] else "classical_rf",
        "samples": exported_samples,
    }
    (MODELS_DIR / "image_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\nBest image model: {summary['best_model']} -> Saved to {MODELS_DIR}")


if __name__ == "__main__":
    main()

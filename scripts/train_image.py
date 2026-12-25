"""
XGBoost-only image-based weather & visibility classification pipeline.

Algorithm: XGBoost ONLY (XGBClassifier head).
No SVM, LogisticRegression, MLP, Random Forest, MobileNetV2, or Voting ensembles.

Visual representation:
  - Frozen EfficientNet-B2 embeddings (1408-D), L2-normalized + PCA (pure NumPy SVD)
  - Fused with standardized 72-D interpretable Dark Channel Prior / HSV / Contrast / Sharpness vector
  - Classified by a tuned XGBClassifier (early stopping on validation fold, refit on full 80% dev split)
  - Also evaluates a dedicated binary Clear (Sunny, Cloudy) vs Reduced (Foggy, Rainy, Snowy) XGBClassifier.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from image_features import CLASSES, extract_classical_vector  # noqa: E402

DATASET_DIR = Path(r"c:\Users\tusha\Downloads\archive\weather_dataset\weather_dataset")
MODELS_DIR = ROOT / "models"
SAMPLES_DIR = ROOT / "static" / "samples"
CACHE_PATH = MODELS_DIR / "image_emb_cache.npz"
BATCH_SIZE = 32
REDUCED_CLASSES = {"Foggy", "Rainy", "Snowy"}


def l2_normalize(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return (X / np.maximum(norms, 1e-12)).astype(np.float32)


def fit_standardizer(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = X.mean(axis=0, keepdims=True).astype(np.float32)
    std = np.maximum(X.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    return mean, std


def apply_standardizer(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mean) / std).astype(np.float32)


def fit_pca(X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    mean = X.mean(axis=0, keepdims=True).astype(np.float32)
    _, _, vt = np.linalg.svd(X - mean, full_matrices=False)
    comp = vt[:k].T.astype(np.float32)
    return mean, comp


def apply_pca(X: np.ndarray, mean: np.ndarray, comp: np.ndarray) -> np.ndarray:
    return ((X - mean) @ comp).astype(np.float32)


def list_existing_samples() -> list[dict]:
    samples = []
    if SAMPLES_DIR.is_dir():
        for cls in CLASSES:
            for idx in (1, 2):
                name = f"{cls.lower()}_{idx}.jpg"
                if (SAMPLES_DIR / name).is_file():
                    samples.append({"class": cls, "filename": name, "url": f"/static/samples/{name}"})
    return samples


def extract_or_load_embeddings():
    if CACHE_PATH.exists():
        print(f"Loading cached EfficientNet-B2 + 72-D haze embeddings from {CACHE_PATH}...", flush=True)
        data = np.load(CACHE_PATH)
        return (
            data["X_cnn"].astype(np.float32),
            data["X_cls"].astype(np.float32),
            data["y"].astype(np.int32),
            int(data["skipped"]),
        )

    # Fallback only if cache is missing and raw dataset exists
    import torch
    from PIL import Image, ImageFile
    from torchvision import models, transforms

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(
            f"Neither embedding cache ({CACHE_PATH}) nor raw dataset ({DATASET_DIR}) was found."
        )

    paths: list[Path] = []
    labels: list[int] = []
    for idx, cls in enumerate(CLASSES):
        for p in sorted((DATASET_DIR / cls).iterdir()):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                paths.append(p)
                labels.append(idx)

    weights = models.EfficientNet_B2_Weights.DEFAULT
    backbone = models.efficientnet_b2(weights=weights)
    backbone.classifier = torch.nn.Identity()
    backbone.eval()

    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    cnn_feats, classical_feats, valid_labels, batch_tensors = [], [], [], []
    skipped = 0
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
            batch_tensors.append(tensor)
            if len(batch_tensors) == BATCH_SIZE:
                emb = backbone(torch.stack(batch_tensors)).cpu().numpy().astype(np.float32)
                cnn_feats.append(emb)
                batch_tensors.clear()
        if batch_tensors:
            emb = backbone(torch.stack(batch_tensors)).cpu().numpy().astype(np.float32)
            cnn_feats.append(emb)

    X_cnn = np.vstack(cnn_feats)
    X_cls = np.vstack(classical_feats)
    y = np.asarray(valid_labels, dtype=np.int32)
    np.savez_compressed(CACHE_PATH, X_cnn=X_cnn, X_cls=X_cls, y=y, skipped=skipped)
    return X_cnn, X_cls, y, skipped


def build_features(X_cnn_tr, X_cls_tr, X_cnn_ev, X_cls_ev, pca_k: int):
    n_tr = l2_normalize(X_cnn_tr)
    n_ev = l2_normalize(X_cnn_ev)
    p_mean, p_comp = fit_pca(n_tr, pca_k)
    c_mean, c_std = fit_standardizer(X_cls_tr)
    X_tr = np.hstack([apply_pca(n_tr, p_mean, p_comp), apply_standardizer(X_cls_tr, c_mean, c_std)]).astype(np.float32)
    X_ev = np.hstack([apply_pca(n_ev, p_mean, p_comp), apply_standardizer(X_cls_ev, c_mean, c_std)]).astype(np.float32)
    meta = {
        "pca_k": pca_k,
        "pca_mean": p_mean,
        "pca_comp": p_comp,
        "cls_mean": c_mean,
        "cls_std": c_std,
    }
    return X_tr, X_ev, meta


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    X_cnn, X_cls, y, skipped = extract_or_load_embeddings()
    print(f"Loaded {len(y):,} images | CNN: {X_cnn.shape} | Classical: {X_cls.shape}", flush=True)

    idx = np.arange(len(y))
    i_dev, i_test = train_test_split(idx, test_size=0.20, random_state=42, stratify=y)
    i_tr, i_va = train_test_split(i_dev, test_size=0.20, random_state=42, stratify=y[i_dev])
    y_tr, y_va, y_dev, y_test = y[i_tr], y[i_va], y[i_dev], y[i_test]

    # Validation sweep (strictly no peeking at test set!)
    candidates = [
        (96, dict(max_depth=4, learning_rate=0.04, subsample=0.80, colsample_bytree=0.45, min_child_weight=2, reg_lambda=2.5, reg_alpha=0.25)),
        (128, dict(max_depth=4, learning_rate=0.04, subsample=0.80, colsample_bytree=0.40, min_child_weight=2, reg_lambda=2.5, reg_alpha=0.30)),
        (128, dict(max_depth=4, learning_rate=0.03, subsample=0.82, colsample_bytree=0.35, min_child_weight=1, reg_lambda=3.0, reg_alpha=0.20)),
        (128, dict(max_depth=5, learning_rate=0.035, subsample=0.80, colsample_bytree=0.35, min_child_weight=2, reg_lambda=3.5, reg_alpha=0.30)),
        (160, dict(max_depth=4, learning_rate=0.04, subsample=0.80, colsample_bytree=0.35, min_child_weight=2, reg_lambda=3.0, reg_alpha=0.30)),
    ]

    print("\nTuning EfficientNet-B2 + Haze XGBoost head on validation fold:", flush=True)
    feat_cache = {}
    best_score = -1.0
    best_cfg = None
    best_n = 400
    for k, params in candidates:
        if k not in feat_cache:
            feat_cache[k] = build_features(X_cnn[i_tr], X_cls[i_tr], X_cnn[i_va], X_cls[i_va], k)
        X_tr_f, X_va_f, _ = feat_cache[k]
        t0 = time.time()
        clf = XGBClassifier(
            objective="multi:softprob",
            num_class=len(CLASSES),
            eval_metric="mlogloss",
            tree_method="hist",
            early_stopping_rounds=40,
            n_estimators=1600,
            random_state=42,
            n_jobs=-1,
            **params,
        )
        clf.fit(X_tr_f, y_tr, eval_set=[(X_va_f, y_va)], verbose=False)
        preds_va = clf.predict(X_va_f)
        acc_va = float(accuracy_score(y_va, preds_va))
        f1_va = float(f1_score(y_va, preds_va, average="macro"))
        print(
            f"  PCA({k:3d}) d={params['max_depth']} lr={params['learning_rate']} cs={params['colsample_bytree']} "
            f"| iter={clf.best_iteration:4d} | VAL Acc={acc_va*100:.2f}% | MacroF1={f1_va:.4f} | {time.time()-t0:.1f}s",
            flush=True,
        )
        if f1_va > best_score:
            best_score = f1_va
            best_cfg = (k, params)
            best_n = max(150, int((clf.best_iteration + 1) * 1.1))

    best_k, best_params = best_cfg
    print(f"\nWinner on VAL: PCA({best_k}) + {best_params} (refit n_estimators={best_n})", flush=True)

    # Fit final preprocessing + XGBClassifier strictly on 80% dev split, evaluate on untouched 20% test split
    X_dev_f, X_test_f, meta = build_features(X_cnn[i_dev], X_cls[i_dev], X_cnn[i_test], X_cls[i_test], best_k)
    final_xgb = XGBClassifier(
        objective="multi:softprob",
        num_class=len(CLASSES),
        eval_metric="mlogloss",
        tree_method="hist",
        n_estimators=best_n,
        random_state=42,
        n_jobs=-1,
        **best_params,
    )
    final_xgb.fit(X_dev_f, y_dev, verbose=False)

    preds_te = final_xgb.predict(X_test_f)
    probs_5_te = final_xgb.predict_proba(X_test_f)
    acc_te = float(accuracy_score(y_test, preds_te))
    f1_te = float(f1_score(y_test, preds_te, average="macro"))
    cm = confusion_matrix(y_test, preds_te).tolist()
    report = classification_report(y_test, preds_te, target_names=CLASSES, output_dict=True)
    per_class = {
        cls: {
            "precision": round(float(report[cls]["precision"]), 4),
            "recall": round(float(report[cls]["recall"]), 4),
            "f1": round(float(report[cls]["f1-score"]), 4),
            "support": int(report[cls]["support"]),
        }
        for cls in CLASSES
    }
    print(f"TEST 5-class XGBoost -> Acc: {acc_te*100:.2f}% | Macro-F1: {f1_te:.4f}", flush=True)

    # Binary Clear (Sunny, Cloudy) vs Reduced (Foggy, Rainy, Snowy) metrics (pure XGBoost!)
    y_bin_dev = np.array([1 if CLASSES[i] in REDUCED_CLASSES else 0 for i in y_dev], dtype=np.int32)
    y_bin_te = np.array([1 if CLASSES[i] in REDUCED_CLASSES else 0 for i in y_test], dtype=np.int32)
    reduced_idx = [i for i, c in enumerate(CLASSES) if c in REDUCED_CLASSES]
    p_red_derived = probs_5_te[:, reduced_idx].sum(axis=1)
    bin_der_acc = float(accuracy_score(y_bin_te, p_red_derived >= 0.5))
    bin_der_auc = float(roc_auc_score(y_bin_te, p_red_derived))
    bin_der_f1 = float(f1_score(y_bin_te, p_red_derived >= 0.5))

    bin_xgb = XGBClassifier(
        eval_metric="logloss",
        tree_method="hist",
        n_estimators=max(200, int(best_n * 0.9)),
        random_state=42,
        n_jobs=-1,
        **best_params,
    )
    bin_xgb.fit(X_dev_f, y_bin_dev, verbose=False)
    p_bin_direct = bin_xgb.predict_proba(X_test_f)[:, 1]
    bin_dir_acc = float(accuracy_score(y_bin_te, p_bin_direct >= 0.5))
    bin_dir_auc = float(roc_auc_score(y_bin_te, p_bin_direct))
    print(f"TEST Binary (derived from 5-class XGB) -> Acc: {bin_der_acc*100:.2f}% | AUC: {bin_der_auc:.4f} | F1: {bin_der_f1:.4f}", flush=True)
    print(f"TEST Binary (direct binary XGB)        -> Acc: {bin_dir_acc*100:.2f}% | AUC: {bin_dir_auc:.4f}", flush=True)

    m_xgb = {
        "name": "EfficientNet-B2 + Haze XGBoost",
        "algorithm": "XGBoost",
        "accuracy": round(acc_te, 4),
        "macro_f1": round(f1_te, 4),
        "pca_components": best_k,
        "best_n_estimators": best_n,
        "confusion_matrix": cm,
        "per_class": per_class,
    }

    bundle = {
        "classes": CLASSES,
        "algorithm": "xgboost",
        "backbone": "efficientnet_b2_pca_xgb",
        "pca_mean": meta["pca_mean"],
        "pca_comp": meta["pca_comp"],
        "cls_mean": meta["cls_mean"],
        "cls_std": meta["cls_std"],
        "model": final_xgb,
        "metrics": m_xgb,
    }
    joblib.dump(bundle, MODELS_DIR / "image_xgb_bundle.joblib", compress=3)

    summary = {
        "dataset": {
            "source": "Local weather_dataset (Cloudy, Foggy, Rainy, Snowy, Sunny)",
            "algorithm": "XGBoost Only",
            "total_images": int(len(y)),
            "skipped_corrupt": int(skipped),
            "train_images": int(len(i_dev)),
            "test_images": int(len(i_test)),
            "classes": CLASSES,
            "class_counts": {cls: int((y == i).sum()) for i, cls in enumerate(CLASSES)},
        },
        "models": {
            "effnet_xgb": m_xgb,
        },
        "binary_visibility": {
            "clear_classes": ["Sunny", "Cloudy"],
            "reduced_classes": ["Foggy", "Rainy", "Snowy"],
            "xgb_derived_accuracy": round(bin_der_acc, 4),
            "xgb_derived_auc": round(bin_der_auc, 4),
            "xgb_derived_f1": round(bin_der_f1, 4),
            "direct_xgb_accuracy": round(bin_dir_acc, 4),
            "direct_xgb_auc": round(bin_dir_auc, 4),
        },
        "best_model": "effnet_xgb",
        "samples": list_existing_samples(),
    }
    (MODELS_DIR / "image_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved XGBoost-only image model + metrics to {MODELS_DIR}", flush=True)


if __name__ == "__main__":
    main()

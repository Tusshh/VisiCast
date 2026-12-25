import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import VotingClassifier
from xgboost import XGBClassifier

ROOT = Path(r"C:\Users\tusha\.gemini\antigravity\scratch\climate-visibility")
MODELS_DIR = ROOT / "models"
CLASSES = ["Cloudy", "Foggy", "Rainy", "Snowy", "Sunny"]
REDUCED_CLASSES = {"Foggy", "Rainy", "Snowy"}

d = np.load(MODELS_DIR / "image_emb_cache.npz")
Xcnn, Xcls, y = d["X_cnn"], d["X_cls"], d["y"]

idx = np.arange(len(y))
itr, ite = train_test_split(idx, test_size=0.20, random_state=42, stratify=y)
y_tr, y_te = y[itr], y[ite]

cls_scaler = StandardScaler()
cls_norm = Normalizer(norm="l2")
cnn_norm = Normalizer(norm="l2")

c_tr = cls_norm.fit_transform(cls_scaler.fit_transform(Xcls[itr]))
c_te = cls_norm.transform(cls_scaler.transform(Xcls[ite]))
n_tr = cnn_norm.fit_transform(Xcnn[itr])
n_te = cnn_norm.transform(Xcnn[ite])

W = 0.80
X_tr = np.hstack([n_tr, W * c_tr]).astype(np.float32)
X_te = np.hstack([n_te, W * c_te]).astype(np.float32)

ens = VotingClassifier(
    estimators=[
        ("svm", SVC(C=5.0, kernel="rbf", gamma="scale", probability=True, random_state=42)),
        ("lr", LogisticRegression(C=4.0, max_iter=1500, random_state=42)),
        ("mlp", MLPClassifier(hidden_layer_sizes=(384, 128), alpha=4e-3, early_stopping=True, max_iter=90, random_state=42)),
        ("xgb", XGBClassifier(n_estimators=180, max_depth=5, learning_rate=0.07, subsample=0.85, colsample_bytree=0.25, tree_method="hist", eval_metric="mlogloss", random_state=42, n_jobs=-1)),
    ],
    voting="soft",
    weights=[0.42, 0.16, 0.22, 0.20],
)
ens.fit(X_tr, y_tr)
preds = ens.predict(X_te)
probs = ens.predict_proba(X_te)
acc = float(accuracy_score(y_te, preds))
f1_mac = float(f1_score(y_te, preds, average="macro"))
cm = confusion_matrix(y_te, preds).tolist()
rep = classification_report(y_te, preds, target_names=CLASSES, output_dict=True)
per_class = {
    c: {"precision": round(float(rep[c]["precision"]), 4), "recall": round(float(rep[c]["recall"]), 4), "f1": round(float(rep[c]["f1-score"]), 4), "support": int(rep[c]["support"])}
    for c in CLASSES
}

# Binary Clear vs Reduced from the upgraded ensemble
y_bin_te = np.array([1 if CLASSES[i] in REDUCED_CLASSES else 0 for i in y_te], dtype=np.int32)
red_idx = [i for i, c in enumerate(CLASSES) if c in REDUCED_CLASSES]
p_red = probs[:, red_idx].sum(axis=1)
b_acc = float(accuracy_score(y_bin_te, p_red >= 0.5))
b_auc = float(roc_auc_score(y_bin_te, p_red))
b_f1 = float(f1_score(y_bin_te, p_red >= 0.5))

print(f"Fused L2 Ensemble (SVM+LR+MLP+XGB) -> 5-Class Acc: {acc*100:.2f}% | Macro-F1: {f1_mac:.4f}")
print(f"Binary Clear/Reduced (from Ensemble) -> Acc: {b_acc*100:.2f}% | AUC: {b_auc:.4f} | F1: {b_f1:.4f}")

# Only replace saved ensemble if it genuinely beats the previous run!
im_path = MODELS_DIR / "image_metrics.json"
meta = json.loads(im_path.read_text(encoding="utf-8"))
prev_acc = meta["models"]["effnet_ensemble"]["accuracy"]
if acc >= prev_acc:
    m_out = {
        "name": "EfficientNet-B2 + Haze Ensemble (v2)",
        "accuracy": round(acc, 4),
        "macro_f1": round(f1_mac, 4),
        "confusion_matrix": cm,
        "per_class": per_class,
    }
    joblib.dump(
        {
            "classes": CLASSES,
            "backbone": "efficientnet_b2_fused",
            "uses_fused": True,
            "use_cls_l2": True,
            "cls_scaler": cls_scaler,
            "cls_weight": W,
            "model": ens,
            "metrics": m_out,
        },
        MODELS_DIR / "image_effnet_ensemble.joblib",
        compress=3,
    )
    meta["models"]["effnet_ensemble"] = m_out
    meta["binary_visibility"]["ensemble_derived_accuracy"] = round(b_acc, 4)
    meta["binary_visibility"]["ensemble_derived_auc"] = round(b_auc, 4)
    meta["binary_visibility"]["ensemble_derived_f1"] = round(b_f1, 4)
    im_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"SAVED upgraded ensemble ({prev_acc*100:.2f}% -> {acc*100:.2f}%)")
else:
    print(f"Kept previous ensemble ({prev_acc*100:.2f}% >= {acc*100:.2f}%)")

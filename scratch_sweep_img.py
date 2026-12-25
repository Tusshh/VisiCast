import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

CACHE = r"C:\Users\tusha\.gemini\antigravity\scratch\climate-visibility\models\image_emb_cache.npz"
d = np.load(CACHE)
Xcnn, Xcls, y = d["X_cnn"], d["X_cls"], d["y"]

# Strict train/val/test split (no peeking at test!)
idx = np.arange(len(y))
i_dev, i_test = train_test_split(idx, test_size=0.20, random_state=42, stratify=y)
i_tr, i_val = train_test_split(i_dev, test_size=0.20, random_state=42, stratify=y[i_dev])

# 1. Check raw scaling stats
print("Xcnn L2 norm sample:", np.linalg.norm(Xcnn[:3], axis=1))
print("Xcls finite:", np.isfinite(Xcls).all(), "std range:", round(float(Xcls.std(0).min()), 4), round(float(Xcls.std(0).max()), 2))

sc = StandardScaler()
c_tr = sc.fit_transform(Xcls[i_tr])
c_val = sc.transform(Xcls[i_val])
n_tr = Normalizer().fit_transform(Xcnn[i_tr])
n_val = Normalizer().fit_transform(Xcnn[i_val])

# Test pure CNN vs fused with various weights (using validation set!)
print("\nValidation sweep (Xcnn_l2 + w * Xcls_std):")
for w in [0.0, 0.05, 0.08, 0.12, 0.18, 0.25]:
    Xtr = np.hstack([n_tr, w * c_tr]) if w > 0 else n_tr
    Xva = np.hstack([n_val, w * c_val]) if w > 0 else n_val
    svm = SVC(C=4.5, kernel="rbf", gamma="scale", random_state=42).fit(Xtr, y[i_tr])
    lr = LogisticRegression(C=3.0, max_iter=1000, random_state=42).fit(Xtr, y[i_tr])
    mlp = MLPClassifier(hidden_layer_sizes=(384, 128), alpha=5e-3, early_stopping=True, max_iter=80, random_state=42).fit(Xtr, y[i_tr])
    print(f"  w={w:.2f} | SVM={accuracy_score(y[i_val], svm.predict(Xva))*100:.2f}% | LR={accuracy_score(y[i_val], lr.predict(Xva))*100:.2f}% | MLP={accuracy_score(y[i_val], mlp.predict(Xva))*100:.2f}%")

# Also check L2-normalized classical vector + higher C
c_tr_n = Normalizer().fit_transform(c_tr)
c_val_n = Normalizer().fit_transform(c_val)
print("\nValidation sweep (Xcnn_l2 + w * Xcls_l2):")
for w in [0.5, 0.8, 1.0, 1.3]:
    Xtr = np.hstack([n_tr, w * c_tr_n])
    Xva = np.hstack([n_val, w * c_val_n])
    svm = SVC(C=5.0, kernel="rbf", gamma="scale", random_state=42).fit(Xtr, y[i_tr])
    print(f"  w={w:.2f} | SVM(C=5)={accuracy_score(y[i_val], svm.predict(Xva))*100:.2f}%")

# Check binary Clear/Reduced on raw test for sanity
print("\nCheck binary Clear(Sunny,Cloudy) vs Reduced(Foggy,Rainy,Snowy) on val:")
y_tr_b = np.isin(y[i_tr], [1, 2, 3]).astype(int)
y_val_b = np.isin(y[i_val], [1, 2, 3]).astype(int)
Xtr = np.hstack([n_tr, 0.12 * c_tr])
Xva = np.hstack([n_val, 0.12 * c_val])
svmb = SVC(C=5.0, kernel="rbf", gamma="scale", random_state=42).fit(Xtr, y_tr_b)
print(f"  w=0.12 | Binary SVM={accuracy_score(y_val_b, svmb.predict(Xva))*100:.2f}%")

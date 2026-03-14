"""
=============================================================================
  AI-Powered Gene Mutation Classification
  Baseline Model Training - Logistic Regression
=============================================================================
  This script trains a multinomial Logistic Regression classifier on
  pre-computed TF-IDF features, evaluates it on a held-out validation set,
  and persists both the trained model and evaluation metrics.
=============================================================================
"""

import os
import json
import numpy as np
import scipy.sparse as sp
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# ── Paths ──────────────────────────────────────────────────────────────────
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "dataset", "processed data")
MODELS_DIR    = os.path.join(os.path.dirname(__file__), "models")

# ==========================================================================
#  LOAD DATA
# ==========================================================================

print("=" * 60)
print("  LOAD DATA")
print("=" * 60)

# Load TF-IDF sparse matrices
X_train = sp.load_npz(os.path.join(PROCESSED_DIR, "X_train_tfidf.npz"))
X_val   = sp.load_npz(os.path.join(PROCESSED_DIR, "X_val_tfidf.npz"))

# Load encoded labels
y_train = np.load(os.path.join(PROCESSED_DIR, "y_train.npy"))
y_val   = np.load(os.path.join(PROCESSED_DIR, "y_val.npy"))

# Sanity-check dimensions
print(f"  X_train shape : {X_train.shape}")
print(f"  X_val   shape : {X_val.shape}")
print(f"  y_train shape : {y_train.shape}")
print(f"  y_val   shape : {y_val.shape}")
print(f"  Number of classes : {len(np.unique(y_train))}")
print()

# ==========================================================================
#  TRAIN MODEL
# ==========================================================================

print("=" * 60)
print("  TRAIN MODEL  -  Logistic Regression (multinomial)")
print("=" * 60)

model = LogisticRegression(
    multi_class="multinomial",
    max_iter=2000,
    n_jobs=-1,
    solver="lbfgs",       # efficient solver for multinomial
    random_state=42,
)

model.fit(X_train, y_train)
print("  [OK] Training complete.\n")

# ==========================================================================
#  EVALUATE
# ==========================================================================

print("=" * 60)
print("  EVALUATE")
print("=" * 60)

y_pred = model.predict(X_val)

# Core metrics
accuracy          = accuracy_score(y_val, y_pred)
precision_macro   = precision_score(y_val, y_pred, average="macro",    zero_division=0)
precision_weighted = precision_score(y_val, y_pred, average="weighted", zero_division=0)
recall_macro      = recall_score(y_val, y_pred, average="macro",    zero_division=0)
recall_weighted   = recall_score(y_val, y_pred, average="weighted", zero_division=0)
f1_macro          = f1_score(y_val, y_pred, average="macro",    zero_division=0)
f1_weighted       = f1_score(y_val, y_pred, average="weighted", zero_division=0)

print(f"  Accuracy              : {accuracy:.4f}")
print()
print(f"  Precision  (macro)    : {precision_macro:.4f}")
print(f"  Precision  (weighted) : {precision_weighted:.4f}")
print()
print(f"  Recall     (macro)    : {recall_macro:.4f}")
print(f"  Recall     (weighted) : {recall_weighted:.4f}")
print()
print(f"  F1 Score   (macro)    : {f1_macro:.4f}")
print(f"  F1 Score   (weighted) : {f1_weighted:.4f}")
print()

# Detailed per-class report
# Load label encoder so we can map numeric classes -> human-readable names
label_encoder = joblib.load(os.path.join(PROCESSED_DIR, "label_encoder.pkl"))
class_names   = label_encoder.classes_.astype(str)

print("-" * 60)
print("  Classification Report")
print("-" * 60)
print(classification_report(y_val, y_pred, target_names=class_names, zero_division=0))

# ==========================================================================
#  PLOT  -  Confusion Matrix
# ==========================================================================

print("=" * 60)
print("  PLOT  -  Confusion Matrix")
print("=" * 60)

cm = confusion_matrix(y_val, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
    linewidths=0.5,
    linecolor="grey",
)
plt.title("Baseline Logistic Regression - Confusion Matrix", fontsize=14, fontweight="bold")
plt.xlabel("Predicted Label", fontsize=12)
plt.ylabel("True Label", fontsize=12)
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()

# Save the figure alongside the model
os.makedirs(MODELS_DIR, exist_ok=True)
cm_path = os.path.join(MODELS_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=150)
print(f"  [OK] Confusion matrix saved to {cm_path}")
plt.show()
print()

# ==========================================================================
#  SAVE MODEL
# ==========================================================================

print("=" * 60)
print("  SAVE MODEL")
print("=" * 60)

os.makedirs(MODELS_DIR, exist_ok=True)

# 1. Persist trained model
model_path = os.path.join(MODELS_DIR, "baseline_logreg.pkl")
joblib.dump(model, model_path)
print(f"  [OK] Model saved to  {model_path}")

# 2. Persist evaluation metrics as JSON
metrics = {
    "model": "LogisticRegression",
    "parameters": {
        "multi_class": "multinomial",
        "max_iter": 2000,
        "solver": "lbfgs",
        "random_state": 42,
    },
    "accuracy": round(accuracy, 4),
    "precision_macro": round(precision_macro, 4),
    "precision_weighted": round(precision_weighted, 4),
    "recall_macro": round(recall_macro, 4),
    "recall_weighted": round(recall_weighted, 4),
    "f1_macro": round(f1_macro, 4),
    "f1_weighted": round(f1_weighted, 4),
    "num_train_samples": int(X_train.shape[0]),
    "num_val_samples": int(X_val.shape[0]),
    "num_features": int(X_train.shape[1]),
    "num_classes": int(len(class_names)),
}

metrics_path = os.path.join(MODELS_DIR, "baseline_metrics.json")
with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=4)
print(f"  [OK] Metrics saved to {metrics_path}")

print()
print("=" * 60)
print("  DONE - Baseline training pipeline finished successfully.")
print("=" * 60)

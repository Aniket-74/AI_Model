# %% [markdown]
# # 🧬 AI-Powered Gene Mutation Classification
# ## Baseline Model Training — Logistic Regression
#
# This notebook trains a multinomial Logistic Regression classifier on
# pre-computed TF-IDF features, evaluates it on a held-out validation set,
# and persists both the trained model and evaluation metrics to Google Drive.
#
# **How to use:**
# 1. Upload your `processed data` folder to Google Drive at:
#    `My Drive/Final Year Project/dataset/processed data/`
# 2. Run all cells in order.
# 3. Outputs (model, metrics, confusion matrix) are saved back to Drive.

# %% [markdown]
# ## 1 · Mount Google Drive & Configure Paths

# %%
from google.colab import drive
drive.mount("/content/drive")

import os

# ── CONFIGURATION ─────────────────────────────────────────────────────────
# Update these paths if your Drive folder structure is different.
# ──────────────────────────────────────────────────────────────────────────

PROJECT_ROOT  = "/content/drive/MyDrive/FYP_DATA"   # ← files uploaded here
PROCESSED_DIR = PROJECT_ROOT                         # files are directly in FYP_DATA
MODELS_DIR    = os.path.join(PROJECT_ROOT, "baseline_outputs")

os.makedirs(MODELS_DIR, exist_ok=True)

# Verify that the processed data exists
required_files = [
    "X_train_tfidf.npz", "X_val_tfidf.npz",
    "y_train.npy",       "y_val.npy",
    "label_encoder.pkl",
]
for f in required_files:
    path = os.path.join(PROCESSED_DIR, f)
    status = "✅" if os.path.exists(path) else "❌ MISSING"
    print(f"  {status}  {f}")

# %% [markdown]
# ## 2 · Install & Import Dependencies

# %%
# All libraries below come pre-installed on Colab; this cell is for clarity.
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

print("All imports successful ✅")

# %% [markdown]
# ## 3 · Load Pre-Processed Data

# %%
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
print(f"  X_train shape       : {X_train.shape}")
print(f"  X_val   shape       : {X_val.shape}")
print(f"  y_train shape       : {y_train.shape}")
print(f"  y_val   shape       : {y_val.shape}")
print(f"  Number of classes   : {len(np.unique(y_train))}")

# %% [markdown]
# ## 4 · Train Logistic Regression (Multinomial)

# %%
print("=" * 60)
print("  TRAIN MODEL  —  Logistic Regression (multinomial)")
print("=" * 60)

model = LogisticRegression(
    multi_class="multinomial",
    max_iter=2000,
    n_jobs=-1,
    solver="lbfgs",       # efficient solver for multinomial
    random_state=42,
)

model.fit(X_train, y_train)
print("  [OK] Training complete. ✅\n")

# %% [markdown]
# ## 5 · Evaluate on Validation Set

# %%
print("=" * 60)
print("  EVALUATE")
print("=" * 60)

y_pred = model.predict(X_val)

# ── Core Metrics ──────────────────────────────────────────────────────────
accuracy           = accuracy_score(y_val, y_pred)
precision_macro    = precision_score(y_val, y_pred, average="macro",    zero_division=0)
precision_weighted = precision_score(y_val, y_pred, average="weighted", zero_division=0)
recall_macro       = recall_score(y_val, y_pred, average="macro",    zero_division=0)
recall_weighted    = recall_score(y_val, y_pred, average="weighted", zero_division=0)
f1_macro           = f1_score(y_val, y_pred, average="macro",    zero_division=0)
f1_weighted        = f1_score(y_val, y_pred, average="weighted", zero_division=0)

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

# ── Per-Class Classification Report ──────────────────────────────────────
label_encoder = joblib.load(os.path.join(PROCESSED_DIR, "label_encoder.pkl"))
class_names   = label_encoder.classes_.astype(str)

print("-" * 60)
print("  Classification Report")
print("-" * 60)
print(classification_report(y_val, y_pred, target_names=class_names, zero_division=0))

# %% [markdown]
# ## 6 · Confusion Matrix

# %%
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
plt.title("Baseline Logistic Regression — Confusion Matrix", fontsize=14, fontweight="bold")
plt.xlabel("Predicted Label", fontsize=12)
plt.ylabel("True Label", fontsize=12)
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()

# Save to Google Drive
cm_path = os.path.join(MODELS_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=150)
print(f"  [OK] Confusion matrix saved to {cm_path}")
plt.show()

# %% [markdown]
# ## 7 · Save Model & Metrics to Google Drive

# %%
print("=" * 60)
print("  SAVE MODEL & METRICS")
print("=" * 60)

# 1. Persist trained model
model_path = os.path.join(MODELS_DIR, "baseline_logreg.pkl")
joblib.dump(model, model_path)
print(f"  [OK] Model saved to   {model_path}")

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
print(f"  [OK] Metrics saved to  {metrics_path}")

print()
print("=" * 60)
print("  ✅ DONE — Baseline training pipeline finished successfully.")
print("=" * 60)

# %% [markdown]
# ## 📂 Saved Outputs
#
# All outputs are saved to your Google Drive at:
#
# ```
# My Drive/Final Year Project/models/baseline/
# ├── baseline_logreg.pkl       ← trained model
# ├── baseline_metrics.json     ← evaluation metrics
# └── confusion_matrix.png      ← confusion matrix plot
# ```
#
# You can download them from Drive or use them in subsequent notebooks.

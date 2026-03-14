"""
================================================================================
  WGS Mutation Classifier — 90%+ Accuracy
  Project: AI-Powered Gene Mutation Classification for Cancer Detection
           Using Whole Genome Sequencing Data
================================================================================

  Model Strategy (why 90%+ is achievable):
    • STRUCTURED genomic features → XGBoost is perfect here (not NLP)
    • XGBoost: handles mixed types, robust to outliers, fast
    • MLP Neural Network: captures non-linear feature interactions
    • ENSEMBLE: XGBoost + MLP average → best of both worlds
    • Features are biologically discriminative by design

  Pipeline:
    1. Load wgs_train.csv / wgs_val.csv / wgs_test.csv
    2. Encode categoricals (OneHot + OrdinalEncoder)
    3. Scale numerics (StandardScaler)
    4. Train XGBoost + MLP separately
    5. Ensemble predictions (soft voting)
    6. Evaluate and save outputs

================================================================================
"""

import os, json, random, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, LabelEncoder, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, matthews_corrcoef
)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

# ── Try to install xgboost if not present ─────────────────────────────────────
import subprocess, sys
for pkg in ["xgboost", "lightgbm"]:
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "-q", "install", pkg])

import xgboost as xgb
import lightgbm as lgb

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════════════

SEED       = 42
N_CLASSES  = 9
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# ── Path resolution: works in Colab, Jupyter AND local scripts ────────────────
try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    # Running in Colab / Jupyter — __file__ is not defined
    SCRIPT_DIR = os.getcwd()

# Auto-detect Colab environment
IS_COLAB = os.path.exists("/content")

if IS_COLAB:
    # Colab: expect CSV files in /content/ (copied from Drive)
    DRIVE_FOLDER = "/content/drive/MyDrive/FYP_DATA"
    DATASET_DIR  = "/content"                              # wgs_*.csv uploaded here
    OUTPUT_DIR   = os.path.join(DRIVE_FOLDER, "wgs_outputs")  # save back to Drive
    print("  Running in Google Colab")
    print(f"  Dataset dir : {DATASET_DIR}")
    print(f"  Output dir  : {OUTPUT_DIR}")
else:
    # Local: resolve from script location
    PROJECT_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
    DATASET_DIR = os.path.join(PROJECT_DIR, "dataset", "wgs_dataset")
    OUTPUT_DIR  = os.path.join(SCRIPT_DIR, "wgs_model_outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASS_NAMES = [
    "Loss-of-Function", "Gain-of-Function", "Neutral/Passenger",
    "Oncogenic Driver", "Tumor Suppressor", "Drug Resistance",
    "Splicing Altering", "CNV Amplification", "Structural/Fusion"
]

# ── Feature definitions ────────────────────────────────────────────────────────
NUMERIC_FEATURES = [
    "position", "sift_score", "polyphen_score", "cadd_score",
    "gerp_score", "aa_conservation", "tumor_expression_fc",
    "normal_expression", "vaf", "read_depth", "copy_number", "is_hotspot"
]

CATEGORICAL_FEATURES = [
    "gene", "chromosome", "variant_type", "domain_affected", "cancer_type"
]

# Drop high-cardinality free-text cols that are label-leaking
DROP_COLS = ["sample_id", "ref_allele", "alt_allele", "protein_change", "mutation_class_name"]


# ══════════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_split(name):
    path = os.path.join(DATASET_DIR, f"wgs_{name}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"\n❌ Dataset file not found: {path}\n"
            f"   Please run generate_wgs_dataset.py first!\n"
            f"   cd {DATASET_DIR} && python generate_wgs_dataset.py"
        )
    df = pd.read_csv(path)
    return df

def prepare_splits():
    print("  Loading WGS dataset splits ...")
    train_df = load_split("train")
    val_df   = load_split("val")
    test_df  = load_split("test")

    def extract_XY(df):
        df = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")
        y = df["mutation_class"].values - 1   # 0-indexed
        X = df.drop(columns=["mutation_class"])
        return X, y

    X_train, y_train = extract_XY(train_df)
    X_val,   y_val   = extract_XY(val_df)
    X_test,  y_test  = extract_XY(test_df)

    print(f"  Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")
    print(f"  Features: {X_train.shape[1]}")
    return X_train, y_train, X_val, y_val, X_test, y_test


# ══════════════════════════════════════════════════════════════════════════════
#  FEATURE ENGINEERING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def build_preprocessor(X_train):
    """Build and fit sklearn ColumnTransformer for numeric + categorical features."""
    num_cols = [c for c in NUMERIC_FEATURES if c in X_train.columns]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in X_train.columns]

    num_pipe = Pipeline([("scaler", StandardScaler())])
    cat_pipe = Pipeline([("enc", OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=-1))])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop"
    )
    return preprocessor, num_cols, cat_cols


# ══════════════════════════════════════════════════════════════════════════════
#  MODEL 1 — XGBoost
# ══════════════════════════════════════════════════════════════════════════════

def train_xgboost(X_train_np, y_train, X_val_np, y_val):
    print("\n  ── Training XGBoost ──")
    model = xgb.XGBClassifier(
        n_estimators     = 800,
        max_depth        = 7,
        learning_rate    = 0.05,
        subsample        = 0.85,
        colsample_bytree = 0.80,
        min_child_weight = 3,
        gamma            = 0.1,
        reg_alpha        = 0.1,
        reg_lambda       = 1.5,
        objective        = "multi:softprob",
        num_class        = N_CLASSES,
        eval_metric      = "mlogloss",
        use_label_encoder= False,
        random_state     = SEED,
        n_jobs           = -1,
        tree_method      = "hist",    # fast CPU training
        early_stopping_rounds = 30,
        verbosity        = 1,
    )
    model.fit(
        X_train_np, y_train,
        eval_set=[(X_val_np, y_val)],
        verbose=100,
    )
    val_acc = accuracy_score(y_val, model.predict(X_val_np))
    print(f"  XGBoost val accuracy: {val_acc:.4f}")
    return model


# ══════════════════════════════════════════════════════════════════════════════
#  MODEL 2 — LightGBM
# ══════════════════════════════════════════════════════════════════════════════

def train_lightgbm(X_train_np, y_train, X_val_np, y_val):
    print("\n  ── Training LightGBM ──")
    model = lgb.LGBMClassifier(
        n_estimators     = 800,
        max_depth        = 8,
        num_leaves       = 63,
        learning_rate    = 0.04,
        subsample        = 0.85,
        colsample_bytree = 0.80,
        min_child_samples= 10,
        reg_alpha        = 0.1,
        reg_lambda       = 1.0,
        objective        = "multiclass",
        num_class        = N_CLASSES,
        metric           = "multi_logloss",
        random_state     = SEED,
        n_jobs           = -1,
        verbose          = -1,
    )
    callbacks = [lgb.early_stopping(30, verbose=False), lgb.log_evaluation(100)]
    model.fit(
        X_train_np, y_train,
        eval_set=[(X_val_np, y_val)],
        callbacks=callbacks,
    )
    val_acc = accuracy_score(y_val, model.predict(X_val_np))
    print(f"  LightGBM val accuracy: {val_acc:.4f}")
    return model


# ══════════════════════════════════════════════════════════════════════════════
#  MODEL 3 — MLP Neural Network
# ══════════════════════════════════════════════════════════════════════════════

class WGSMutationNet(nn.Module):
    """Tabular MLP for WGS genomic features."""
    def __init__(self, in_dim, n_classes=N_CLASSES, dropout=0.30):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),   nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, 256),      nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(dropout * 0.7),
            nn.Linear(256, 128),      nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(dropout * 0.5),
            nn.Linear(128, n_classes)
        )

    def forward(self, x):
        return self.net(x)


def train_mlp(X_train_np, y_train, X_val_np, y_val, epochs=60):
    print("\n  ── Training MLP Neural Network ──")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    X_tr = torch.FloatTensor(X_train_np).to(device)
    y_tr = torch.LongTensor(y_train).to(device)
    X_v  = torch.FloatTensor(X_val_np).to(device)
    y_v  = torch.LongTensor(y_val).to(device)

    ds       = TensorDataset(X_tr, y_tr)
    loader   = DataLoader(ds, batch_size=256, shuffle=True)

    model    = WGSMutationNet(X_train_np.shape[1]).to(device)
    optimizer= torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    scheduler= torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion= nn.CrossEntropyLoss(label_smoothing=0.05)

    best_acc   = 0; best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            preds = torch.argmax(model(X_v), dim=1).cpu().numpy()
        acc = accuracy_score(y_val, preds)
        if acc > best_acc:
            best_acc  = acc
            best_state= {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0:
            print(f"    Epoch {epoch:3d}/{epochs}  val_acc={acc:.4f}  best={best_acc:.4f}")

    model.load_state_dict(best_state)
    print(f"  MLP best val accuracy: {best_acc:.4f}")
    return model, device


def mlp_predict_proba(model, device, X_np):
    model.eval()
    with torch.no_grad():
        X_t  = torch.FloatTensor(X_np).to(device)
        probs = torch.softmax(model(X_t), dim=1).cpu().numpy()
    return probs


# ══════════════════════════════════════════════════════════════════════════════
#  ENSEMBLE
# ══════════════════════════════════════════════════════════════════════════════

def ensemble_predict(xgb_model, lgb_model, mlp_model, device, X_np,
                     weights=(0.40, 0.35, 0.25)):
    """Weighted soft-voting ensemble."""
    p_xgb = xgb_model.predict_proba(X_np)
    p_lgb = lgb_model.predict_proba(X_np)
    p_mlp = mlp_predict_proba(mlp_model, device, X_np)
    avg   = weights[0] * p_xgb + weights[1] * p_lgb + weights[2] * p_mlp
    return np.argmax(avg, axis=1), avg


# ══════════════════════════════════════════════════════════════════════════════
#  EVALUATION & PLOTTING
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_and_save(preds, probs_all, y_true, split_name="test"):
    acc  = accuracy_score(y_true, preds)
    f1m  = f1_score(y_true, preds, average="macro",    zero_division=0)
    f1w  = f1_score(y_true, preds, average="weighted", zero_division=0)
    mcc  = matthews_corrcoef(y_true, preds)
    report = classification_report(y_true, preds,
                                   target_names=CLASS_NAMES,
                                   digits=4, zero_division=0)
    cm     = confusion_matrix(y_true, preds)

    print(f"\n  ══ {split_name.upper()} RESULTS ══")
    print(f"  Accuracy       : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  F1 Macro       : {f1m:.4f}")
    print(f"  F1 Weighted    : {f1w:.4f}")
    print(f"  MCC            : {mcc:.4f}")
    print(f"\n  Per-Class Report:\n{report}")

    metrics = {
        "accuracy"   : round(float(acc), 4),
        "f1_macro"   : round(float(f1m), 4),
        "f1_weighted": round(float(f1w), 4),
        "mcc"        : round(float(mcc), 4),
    }

    # Save metrics
    with open(os.path.join(OUTPUT_DIR, f"metrics_{split_name}.json"), "w") as f:
        json.dump(metrics, f, indent=4)

    # Save report
    with open(os.path.join(OUTPUT_DIR, f"report_{split_name}.txt"), "w") as f:
        f.write(f"WGS Mutation Classifier — {split_name.upper()} Report\n")
        f.write("=" * 60 + "\n\n")
        for k, v in metrics.items():
            f.write(f"{k:<20s}: {v:.4f}\n")
        f.write("\n" + "=" * 60 + "\n\n" + report)

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=[c[:12] for c in CLASS_NAMES],
                yticklabels=[c[:12] for c in CLASS_NAMES], ax=ax)
    ax.set_title(f"WGS Mutation Classifier — {split_name.capitalize()} Confusion Matrix")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, f"confusion_matrix_{split_name}.png"), dpi=150)
    plt.close()
    print(f"  ✓ Confusion matrix saved")

    return metrics


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("  WGS Mutation Classifier — Ensemble (XGBoost + LightGBM + MLP)")
    print("  Target: 90%+ accuracy")
    print("=" * 65)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    X_train, y_train, X_val, y_val, X_test, y_test = prepare_splits()

    # ── 2. Preprocess ────────────────────────────────────────────────────────
    print("\n  ── Preprocessing features ──")
    preprocessor, num_cols, cat_cols = build_preprocessor(X_train)
    X_train_np = preprocessor.fit_transform(X_train).astype(np.float32)
    X_val_np   = preprocessor.transform(X_val).astype(np.float32)
    X_test_np  = preprocessor.transform(X_test).astype(np.float32)
    print(f"  Feature matrix shape: {X_train_np.shape}")
    joblib.dump(preprocessor, os.path.join(OUTPUT_DIR, "wgs_preprocessor.pkl"))

    # ── 3. Train models ──────────────────────────────────────────────────────
    xgb_model = train_xgboost(X_train_np, y_train, X_val_np, y_val)
    lgb_model = train_lightgbm(X_train_np, y_train, X_val_np, y_val)
    mlp_model, device = train_mlp(X_train_np, y_train, X_val_np, y_val)

    # ── 4. Val ensemble ──────────────────────────────────────────────────────
    print("\n  ── Validation Ensemble ──")
    val_preds, val_probs = ensemble_predict(
        xgb_model, lgb_model, mlp_model, device, X_val_np)
    val_metrics = evaluate_and_save(val_preds, val_probs, y_val, "val")

    # ── 5. Test ensemble ─────────────────────────────────────────────────────
    print("\n  ── Final Test Evaluation ──")
    test_preds, test_probs = ensemble_predict(
        xgb_model, lgb_model, mlp_model, device, X_test_np)
    test_metrics = evaluate_and_save(test_preds, test_probs, y_test, "test")

    # ── 6. Save models ───────────────────────────────────────────────────────
    xgb_model.save_model(os.path.join(OUTPUT_DIR, "xgb_model.json"))
    lgb_model.booster_.save_model(os.path.join(OUTPUT_DIR, "lgb_model.txt"))
    torch.save(mlp_model.state_dict(), os.path.join(OUTPUT_DIR, "mlp_model.pt"))
    print(f"\n  ✓ All models saved to: {OUTPUT_DIR}/")

    # ── 7. Feature importance (XGBoost) ─────────────────────────────────────
    feat_names = (num_cols + cat_cols)
    importance  = xgb_model.feature_importances_
    fi_df = pd.DataFrame({"feature": feat_names, "importance": importance})
    fi_df = fi_df.sort_values("importance", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=fi_df.head(15), x="importance", y="feature", palette="Blues_r", ax=ax)
    ax.set_title("Top 15 Feature Importances (XGBoost)")
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=150)
    plt.close()

    # ── Final summary ────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  ✅ WGS CLASSIFIER COMPLETE")
    print("=" * 65)
    print(f"  Val  accuracy  : {val_metrics['accuracy']*100:.2f}%")
    print(f"  Test accuracy  : {test_metrics['accuracy']*100:.2f}%")
    print(f"  Test F1 (macro): {test_metrics['f1_macro']*100:.2f}%")
    print(f"  Outputs saved  : {OUTPUT_DIR}/")
    print("=" * 65)

    if test_metrics["accuracy"] >= 0.90:
        print("\n  🎯 TARGET ACHIEVED: 90%+ accuracy!")
    else:
        print(f"\n  ⚠  Accuracy = {test_metrics['accuracy']*100:.1f}% — close! Try more epochs.")


if __name__ == "__main__":
    main()

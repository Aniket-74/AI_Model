"""
==============================================================================
  BioBERT Fine-Tuning — Google Colab Version (Single File)
==============================================================================
  AI-Powered Gene Mutation Classification for Cancer Detection
  Model: dmis-lab/biobert-base-cased-v1.1
  Dataset: MSKCC 9-class mutation classification

  INSTRUCTIONS:
    1. Upload 'clean_train.csv' and 'label_encoder.pkl' from
       dataset/processed data/ to your Colab session (or mount Drive).
    2. Run this entire script.
    3. Outputs saved to ./biobert_outputs/

  COLAB SETUP:
    Runtime → Change runtime type → GPU (T4 is fine)
==============================================================================
"""

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 1 — Install Dependencies                                         ║
# ╚══════════════════════════════════════════════════════════════════════════╝

import subprocess
import sys

def install_packages():
    """Install required packages if not already present."""
    packages = ["transformers", "torch", "scikit-learn", "seaborn", "matplotlib", "joblib"]
    for pkg in packages:
        try:
            __import__(pkg)
        except ImportError:
            print(f"Installing {pkg}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

install_packages()

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 2 — Imports                                                      ║
# ╚══════════════════════════════════════════════════════════════════════════╝

import os
import json
import random
import time
import re
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    log_loss,
    confusion_matrix,
    classification_report,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

print("All imports successful ✓")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 3 — Configuration                                                ║
# ╚══════════════════════════════════════════════════════════════════════════╝

# ──────────────────────────────────────────────
#  DATA LOADING VIA GOOGLE DRIVE (fastest method)
# ──────────────────────────────────────────────
# Step 1: Mount Google Drive
try:
    from google.colab import drive
    drive.mount('/content/drive')
    print("  Google Drive mounted ✓")
except ImportError:
    print("  Not running on Colab — using local paths")

# Step 2: Set your folder path in Google Drive
# ═══════════════════════════════════════════════════════════
#  CHANGE THIS to match YOUR Google Drive folder path:
DRIVE_FOLDER = "/content/drive/MyDrive/FYP_DATA"
# ═══════════════════════════════════════════════════════════

def find_file(filename):
    """Search Drive folder, /content/, and current dir for a file."""
    # Check Drive folder first
    if os.path.exists(DRIVE_FOLDER):
        for root, dirs, files_list in os.walk(DRIVE_FOLDER):
            if filename in files_list:
                return os.path.join(root, filename)
    # Check /content/ recursively
    for root, dirs, files_list in os.walk("/content"):
        dirs[:] = [d for d in dirs if not d.startswith('.') and d != 'drive']
        if filename in files_list:
            return os.path.join(root, filename)
    # Check current directory
    if os.path.exists(filename):
        return filename
    return None

DATA_PATH = find_file("clean_train.csv")
LABEL_ENC_PATH = find_file("label_encoder.pkl")

if DATA_PATH is None or LABEL_ENC_PATH is None:
    missing = []
    if DATA_PATH is None:
        missing.append("clean_train.csv")
    if LABEL_ENC_PATH is None:
        missing.append("label_encoder.pkl")
    raise FileNotFoundError(
        f"\n{'='*60}\n"
        f"  FILES NOT FOUND: {', '.join(missing)}\n\n"
        f"  Make sure these files exist in your Google Drive\n"
        f"  inside folder: {DRIVE_FOLDER}\n\n"
        f"  Or change DRIVE_FOLDER variable to the correct path.\n"
        f"{'='*60}"
    )

print(f"  Data file:     {DATA_PATH}")
print(f"  Label encoder: {LABEL_ENC_PATH}")

OUTPUT_DIR = "./biobert_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ──────────────────────────────────────────────
#  Hyperparameters
# ──────────────────────────────────────────────
MODEL_NAME     = "dmis-lab/biobert-base-cased-v1.1"
SEED           = 42
NUM_CLASSES    = 9
BATCH_SIZE     = 16        # use 32 if you have > 16 GB VRAM
LEARNING_RATE  = 2e-5
WEIGHT_DECAY   = 0.01
MAX_EPOCHS     = 5
PATIENCE       = 3         # early stopping patience
WARMUP_RATIO   = 0.1
MAX_LEN        = 512
HEAD_TOKENS    = 255       # first N content tokens
TAIL_TOKENS    = 255       # last  N content tokens
DROPOUT_RATE   = 0.3

print(f"Configuration loaded ✓")
print(f"  Model:      {MODEL_NAME}")
print(f"  Batch size: {BATCH_SIZE}")
print(f"  LR:         {LEARNING_RATE}")
print(f"  Epochs:     {MAX_EPOCHS}")
print(f"  Max len:    {MAX_LEN} (head={HEAD_TOKENS} + tail={TAIL_TOKENS})")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 4 — Utility Functions                                            ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def set_seed(seed: int = 42):
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"  [SEED] All random seeds set to {seed}")


def get_device() -> torch.device:
    """Auto-detect GPU/CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        gpu_mem = getattr(props, "total_memory", getattr(props, "total_mem", 0)) / (1024 ** 3)
        print(f"  [DEVICE] GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        device = torch.device("cpu")
        print("  [DEVICE] CPU (no GPU detected — training will be very slow!)")
    return device


def compute_class_weights(labels: np.ndarray) -> torch.Tensor:
    """Compute inverse-frequency class weights for imbalanced data."""
    classes, counts = np.unique(labels, return_counts=True)
    n_samples = len(labels)
    n_classes = len(classes)
    weights = n_samples / (n_classes * counts)
    print(f"  [CLASS WEIGHTS] {n_classes} classes:")
    for cls, cnt, w in zip(classes, counts, weights):
        print(f"    Class {cls}: {cnt:>5d} samples  →  weight {w:.4f}")
    return torch.FloatTensor(weights)


class EarlyStopping:
    """Patience-based early stopping on validation F1-score."""

    def __init__(self, patience: int = 3, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = -float("inf")
        self.counter = 0
        self.best_epoch = 0

    def __call__(self, score: float, epoch: int) -> bool:
        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.counter = 0
            self.best_epoch = epoch
            return False
        else:
            self.counter += 1
            print(f"  [EARLY STOP] No improvement for {self.counter}/{self.patience} epochs "
                  f"(best F1={self.best_score:.4f} at epoch {self.best_epoch})")
            return self.counter >= self.patience


print("Utility functions defined ✓")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 5 — Dataset & Tokenisation                                       ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class MutationDataset(Dataset):
    """PyTorch Dataset wrapping tokenised encodings + labels."""

    def __init__(self, encodings: dict, labels: np.ndarray):
        self.encodings = encodings
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids":      self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "token_type_ids": self.encodings["token_type_ids"][idx],
            "labels":         self.labels[idx],
        }


def head_tail_tokenize(texts, tokenizer, max_len=512, head_len=255, tail_len=255):
    """
    Token-level head + tail truncation.

    For texts exceeding 512 tokens:
        [CLS] + first 255 tokens + last 255 tokens + [SEP] = 512

    This preserves BOTH the context-setting introduction AND the
    clinically critical diagnostic conclusions.
    """
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id
    content_budget = max_len - 2  # room for [CLS] and [SEP]

    all_input_ids = []
    all_attention_masks = []
    all_token_type_ids = []

    for i, text in enumerate(texts):
        # Tokenize without special tokens
        token_ids = tokenizer.encode(text, add_special_tokens=False)

        if len(token_ids) <= content_budget:
            truncated = token_ids
        else:
            # Head + Tail truncation
            head = token_ids[:head_len]
            tail = token_ids[-tail_len:]
            truncated = head + tail

        # Build sequence: [CLS] + content + [SEP]
        input_ids = [cls_id] + truncated + [sep_id]
        pad_len = max_len - len(input_ids)
        attention_mask = [1] * len(input_ids) + [0] * pad_len
        token_type_ids = [0] * max_len
        input_ids = input_ids + [pad_id] * pad_len

        all_input_ids.append(input_ids)
        all_attention_masks.append(attention_mask)
        all_token_type_ids.append(token_type_ids)

        # Progress logging
        if (i + 1) % 500 == 0 or (i + 1) == len(texts):
            print(f"    Tokenised {i+1}/{len(texts)} texts", end="\r")

    print()  # newline after progress

    return {
        "input_ids":      torch.tensor(all_input_ids,      dtype=torch.long),
        "attention_mask": torch.tensor(all_attention_masks, dtype=torch.long),
        "token_type_ids": torch.tensor(all_token_type_ids,  dtype=torch.long),
    }


print("Dataset & tokenisation classes defined ✓")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 6 — Model Definition                                             ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class BioBERTClassifier(nn.Module):
    """
    BioBERT encoder + classification head.

    Architecture:
        BioBERT → [CLS] hidden state (768-d) → Dropout(0.3) → Linear(768→9)

    Returns raw logits — CrossEntropyLoss handles softmax internally.
    DO NOT apply softmax before the loss — that is a common mistake!
    """

    def __init__(self, num_classes=NUM_CLASSES, dropout=DROPOUT_RATE):
        super().__init__()
        self.bert = AutoModel.from_pretrained(MODEL_NAME)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(768, num_classes)

        total_params = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"  [MODEL] {MODEL_NAME}")
        print(f"  [MODEL] Head: 768 → {num_classes} | Dropout: {dropout}")
        print(f"  [MODEL] Parameters: {total_params:,} total, {trainable:,} trainable")

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        cls_output = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)
        return logits


print("BioBERTClassifier defined ✓")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 7 — Evaluation Functions                                         ║
# ╚══════════════════════════════════════════════════════════════════════════╝

@torch.no_grad()
def get_predictions(model, loader, device):
    """Run inference → return (predictions, probabilities, true_labels)."""
    model.eval()
    all_preds, all_probs, all_labels = [], [], []

    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels         = batch["labels"]

        logits = model(input_ids, attention_mask, token_type_ids)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)

        all_preds.extend(preds)
        all_probs.append(probs)
        all_labels.extend(labels.numpy())

    return np.array(all_preds), np.vstack(all_probs), np.array(all_labels)


def compute_all_metrics(y_true, y_pred, y_prob):
    """Compute all required evaluation metrics."""
    return {
        "accuracy":          float(accuracy_score(y_true, y_pred)),
        "precision_macro":   float(precision_score(y_true, y_pred, average="macro",    zero_division=0)),
        "recall_macro":      float(recall_score(y_true, y_pred,    average="macro",    zero_division=0)),
        "f1_macro":          float(f1_score(y_true, y_pred,        average="macro",    zero_division=0)),
        "f1_weighted":       float(f1_score(y_true, y_pred,        average="weighted", zero_division=0)),
        "mcc":               float(matthews_corrcoef(y_true, y_pred)),
        "log_loss":          float(log_loss(y_true, y_prob, labels=np.arange(y_prob.shape[1]))),
        "num_test_samples":  int(len(y_true)),
        "num_classes":       int(y_prob.shape[1]),
    }


def plot_confusion_matrix(y_true, y_pred, class_names, output_path):
    """Generate and save annotated confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm, annot=annot, fmt="", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.5, linecolor="grey", ax=ax,
        cbar_kws={"label": "Count"},
    )
    ax.set_title("BioBERT — Test Set Confusion Matrix",
                 fontsize=16, fontweight="bold", pad=20)
    ax.set_xlabel("Predicted Label", fontsize=13)
    ax.set_ylabel("True Label", fontsize=13)
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [PLOT] Confusion matrix → {output_path}")


def run_full_evaluation(model, test_loader, device, label_encoder, output_dir):
    """Run complete evaluation: all metrics + confusion matrix + per-class report."""
    class_names = label_encoder.classes_.astype(str).tolist()
    y_pred, y_prob, y_true = get_predictions(model, test_loader, device)
    metrics = compute_all_metrics(y_true, y_pred, y_prob)

    print()
    print("─" * 70)
    print("  TEST SET METRICS")
    print("─" * 70)
    print(f"  Accuracy              : {metrics['accuracy']:.4f}")
    print(f"  Precision  (macro)    : {metrics['precision_macro']:.4f}")
    print(f"  Recall     (macro)    : {metrics['recall_macro']:.4f}")
    print(f"  F1 Score   (macro)    : {metrics['f1_macro']:.4f}")
    print(f"  F1 Score   (weighted) : {metrics['f1_weighted']:.4f}")
    print(f"  MCC                   : {metrics['mcc']:.4f}")
    print(f"  Log Loss              : {metrics['log_loss']:.4f}")

    # Per-class report
    report = classification_report(y_true, y_pred, target_names=class_names,
                                   zero_division=0, digits=4)
    print("\n" + "─" * 70)
    print("  PER-CLASS CLASSIFICATION REPORT")
    print("─" * 70)
    print(report)
    metrics["classification_report"] = report

    # Confusion matrix
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plot_confusion_matrix(y_true, y_pred, class_names, cm_path)

    # Save metrics JSON
    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4, default=str)
    print(f"  [SAVE] Metrics → {metrics_path}")

    return metrics


print("Evaluation functions defined ✓")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 8 — Training Functions                                           ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def train_one_epoch(model, loader, optimizer, scheduler, criterion, device):
    """Train one epoch, return average loss."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch_idx, batch in enumerate(loader):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels         = batch["labels"].to(device)

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask, token_type_ids)
        loss = criterion(logits, labels)
        loss.backward()

        # Gradient clipping — prevents exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        num_batches += 1

        # Progress logging
        if (batch_idx + 1) % 10 == 0:
            print(f"    Batch {batch_idx+1}/{len(loader)}  loss={loss.item():.4f}", end="\r")

    print()
    return total_loss / num_batches


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Validate → return (avg_loss, f1_macro, predictions, labels)."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_preds, all_labels = [], []

    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels         = batch["labels"].to(device)

        logits = model(input_ids, attention_mask, token_type_ids)
        loss = criterion(logits, labels)

        total_loss += loss.item()
        num_batches += 1
        all_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / num_batches
    f1_val = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return avg_loss, f1_val, np.array(all_preds), np.array(all_labels)


print("Training functions defined ✓")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 9 — MAIN TRAINING PIPELINE (Run this cell to train!)             ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def main():
    """Complete BioBERT fine-tuning pipeline."""

    print("=" * 70)
    print("  BioBERT Fine-Tuning — Gene Mutation Classification")
    print("  Google Colab Edition")
    print("=" * 70)

    # ── Setup ─────────────────────────────────────────────────────────
    set_seed(SEED)
    device = get_device()

    # ── Step 1: Load Data ─────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("  STEP 1: Load & Split Data (60/20/20)")
    print("─" * 70)

    df = pd.read_csv(DATA_PATH)
    texts = df["model_text"].fillna("").astype(str).values
    labels = df["label"].values
    print(f"  Total samples: {len(texts)}, Classes: {len(np.unique(labels))}")

    # Stage 1: 80% train+val / 20% test
    X_temp, X_test, y_temp, y_test = train_test_split(
        texts, labels, test_size=0.20, random_state=SEED, stratify=labels,
    )
    # Stage 2: 75% train / 25% val (of 80%) = 60/20 overall
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=SEED, stratify=y_temp,
    )
    print(f"  Train: {len(X_train)} ({len(X_train)/len(texts):.0%})  "
          f"Val: {len(X_val)} ({len(X_val)/len(texts):.0%})  "
          f"Test: {len(X_test)} ({len(X_test)/len(texts):.0%})")

    # ── Step 2: Tokenise ──────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("  STEP 2: Tokenise with Head + Tail Truncation")
    print("─" * 70)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print(f"  Tokenizer loaded: {MODEL_NAME} (vocab: {tokenizer.vocab_size})")

    print("  Tokenising train...")
    train_enc = head_tail_tokenize(X_train.tolist(), tokenizer)
    print("  Tokenising val...")
    val_enc = head_tail_tokenize(X_val.tolist(), tokenizer)
    print("  Tokenising test...")
    test_enc = head_tail_tokenize(X_test.tolist(), tokenizer)

    # ── Step 3: DataLoaders ───────────────────────────────────────────
    print("\n" + "─" * 70)
    print("  STEP 3: Create DataLoaders")
    print("─" * 70)

    train_dataset = MutationDataset(train_enc, y_train)
    val_dataset   = MutationDataset(val_enc,   y_val)
    test_dataset  = MutationDataset(test_enc,  y_test)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)

    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Batches → train: {len(train_loader)}  val: {len(val_loader)}  test: {len(test_loader)}")

    # ── Step 4: Model ─────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("  STEP 4: Initialise BioBERT Classifier")
    print("─" * 70)

    model = BioBERTClassifier().to(device)

    # ── Step 5: Loss + Optimizer + Scheduler ──────────────────────────
    print("\n" + "─" * 70)
    print("  STEP 5: Class-Weighted Loss + AdamW + LR Scheduler")
    print("─" * 70)

    class_weights = compute_class_weights(y_train).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY, eps=1e-8,
    )
    print(f"  AdamW: lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY}")

    total_steps = len(train_loader) * MAX_EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps,
    )
    print(f"  Scheduler: {warmup_steps} warmup steps / {total_steps} total steps")

    early_stopping = EarlyStopping(patience=PATIENCE)

    # ── Step 6: Training Loop ─────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  TRAINING")
    print("=" * 70)

    history = {"train_loss": [], "val_loss": [], "val_f1_macro": [],
               "learning_rates": [], "epoch_times": []}
    best_val_f1 = -1.0
    best_model_path = os.path.join(OUTPUT_DIR, "best_model.pt")

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.time()
        current_lr = optimizer.param_groups[0]["lr"]
        history["learning_rates"].append(current_lr)

        print(f"\n  ── Epoch {epoch}/{MAX_EPOCHS}  (LR: {current_lr:.2e}) ──")

        # Train
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, criterion, device)

        # Validate
        val_loss, val_f1, _, _ = validate(model, val_loader, criterion, device)

        epoch_time = time.time() - epoch_start
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_f1_macro"].append(val_f1)
        history["epoch_times"].append(epoch_time)

        print(f"  Train Loss: {train_loss:.4f}  |  Val Loss: {val_loss:.4f}  "
              f"|  Val F1: {val_f1:.4f}  |  Time: {epoch_time:.1f}s")

        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_model_path)
            print(f"  ★ New best model saved (F1={val_f1:.4f})")

        # Early stopping
        if early_stopping(val_f1, epoch):
            print(f"\n  [EARLY STOP] Training stopped at epoch {epoch}")
            break

    # ── Step 7: Save Artifacts ────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  SAVING ARTIFACTS")
    print("=" * 70)

    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "tokenizer"))
    print(f"  [SAVE] Tokenizer")

    le = joblib.load(LABEL_ENC_PATH)
    joblib.dump(le, os.path.join(OUTPUT_DIR, "label_encoder.pkl"))
    print(f"  [SAVE] Label encoder")

    with open(os.path.join(OUTPUT_DIR, "training_history.json"), "w") as f:
        json.dump(history, f, indent=4)
    print(f"  [SAVE] Training history")

    # ── Step 8: Final Evaluation on Test Set ──────────────────────────
    print("\n" + "=" * 70)
    print("  FINAL EVALUATION ON TEST SET")
    print("=" * 70)

    # Load best model weights
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    print(f"  Loaded best model (val F1={best_val_f1:.4f})")

    metrics = run_full_evaluation(model, test_loader, device, le, OUTPUT_DIR)

    # ── Step 9: Plot Training History ─────────────────────────────────
    print("\n" + "─" * 70)
    print("  TRAINING HISTORY PLOTS")
    print("─" * 70)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Loss plot
    epochs_range = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(epochs_range, history["train_loss"], "b-o", label="Train Loss")
    axes[0].plot(epochs_range, history["val_loss"],   "r-o", label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # F1 plot
    axes[1].plot(epochs_range, history["val_f1_macro"], "g-o", label="Val F1 (macro)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("F1 Score")
    axes[1].set_title("Validation F1 (Macro)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # LR plot
    axes[2].plot(epochs_range, history["learning_rates"], "m-o", label="Learning Rate")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Learning Rate")
    axes[2].set_title("Learning Rate Schedule")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.suptitle("BioBERT Training History", fontsize=16, fontweight="bold")
    plt.tight_layout()
    history_plot_path = os.path.join(OUTPUT_DIR, "training_history.png")
    plt.savefig(history_plot_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  [PLOT] Training history → {history_plot_path}")

    # ── Done ──────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  ✓ PIPELINE COMPLETE")
    print("=" * 70)
    print(f"  Best validation F1 (macro) : {best_val_f1:.4f}")
    print(f"  Test accuracy              : {metrics['accuracy']:.4f}")
    print(f"  Test F1 (macro)            : {metrics['f1_macro']:.4f}")
    print(f"  Test MCC                   : {metrics['mcc']:.4f}")
    print(f"  All outputs saved to       : {OUTPUT_DIR}/")
    print("=" * 70)


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  RUN THE PIPELINE                                                      ║
# ╚══════════════════════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    main()

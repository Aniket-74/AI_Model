"""
==============================================================================
  BioBERT Fine-Tuning V2 — Optimised for 70%+ Accuracy
==============================================================================
  Key improvements over V1 (52.63% → targeting 70%+):
    1. Raw Gene + Variation + Clinical Text input (not pre-cleaned model_text)
    2. Mixed precision training (fp16) — 2x faster, less memory
    3. Freeze first 6 BioBERT encoder layers — stabilise pre-trained features
    4. 6 epochs with patience=5 — allow full convergence
    5. Label smoothing (0.1) — reduces overconfidence, improves generalisation
    6. Differential learning rate — lower LR for BERT, higher for classifier
==============================================================================
"""

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 1 — Install Dependencies                                         ║
# ╚══════════════════════════════════════════════════════════════════════════╝

import subprocess, sys

def install_packages():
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

import os, json, random, time, re
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, log_loss, confusion_matrix, classification_report,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

print("All imports successful ✓")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 3 — Google Drive Mount & File Detection                          ║
# ╚══════════════════════════════════════════════════════════════════════════╝

try:
    from google.colab import drive
    drive.mount('/content/drive')
    print("  Google Drive mounted ✓")
except ImportError:
    print("  Not on Colab — using local paths")

# ═══════════════════════════════════════════════════════════════
#  CHANGE THIS to match YOUR Google Drive folder:
DRIVE_FOLDER = "/content/drive/MyDrive/FYP_DATA"
# ═══════════════════════════════════════════════════════════════

def find_file(filename):
    """Search Drive folder and /content/ for a file."""
    if os.path.exists(DRIVE_FOLDER):
        for root, dirs, files_list in os.walk(DRIVE_FOLDER):
            if filename in files_list:
                return os.path.join(root, filename)
    for root, dirs, files_list in os.walk("/content"):
        dirs[:] = [d for d in dirs if not d.startswith('.') and d != 'drive']
        if filename in files_list:
            return os.path.join(root, filename)
    if os.path.exists(filename):
        return filename
    return None

DATA_PATH = find_file("clean_train.csv")
LABEL_ENC_PATH = find_file("label_encoder.pkl")

if DATA_PATH is None or LABEL_ENC_PATH is None:
    missing = [f for f, p in [("clean_train.csv", DATA_PATH), ("label_encoder.pkl", LABEL_ENC_PATH)] if p is None]
    raise FileNotFoundError(
        f"\n  FILES NOT FOUND: {', '.join(missing)}\n"
        f"  Put them in Google Drive folder: {DRIVE_FOLDER}"
    )

print(f"  Data:  {DATA_PATH}")
print(f"  Label: {LABEL_ENC_PATH}")

OUTPUT_DIR = "./biobert_outputs_v2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 4 — Configuration                                                ║
# ╚══════════════════════════════════════════════════════════════════════════╝

MODEL_NAME     = "dmis-lab/biobert-base-cased-v1.1"
SEED           = 42
NUM_CLASSES    = 9
BATCH_SIZE     = 16
MAX_LEN        = 512
HEAD_TOKENS    = 255       # [CLS] + 255 head + 255 tail + [SEP] = 512
TAIL_TOKENS    = 255
DROPOUT_RATE   = 0.3
LABEL_SMOOTHING = 0.1      # NEW: reduces overconfidence

# Training
LEARNING_RATE      = 2e-5
CLASSIFIER_LR      = 5e-5   # NEW: higher LR for the classification head
WEIGHT_DECAY       = 0.01
MAX_EPOCHS         = 6
PATIENCE           = 5
WARMUP_RATIO       = 0.1
FREEZE_LAYERS      = 6      # NEW: freeze first 6 of 12 encoder layers
USE_FP16           = True    # NEW: mixed precision

print(f"Configuration V2 loaded ✓")
print(f"  Model:         {MODEL_NAME}")
print(f"  Epochs:        {MAX_EPOCHS} (patience={PATIENCE})")
print(f"  Batch:         {BATCH_SIZE}")
print(f"  LR (BERT):     {LEARNING_RATE}  |  LR (Head): {CLASSIFIER_LR}")
print(f"  Freeze layers: first {FREEZE_LAYERS} of 12")
print(f"  FP16:          {USE_FP16}")
print(f"  Label smooth:  {LABEL_SMOOTHING}")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 5 — Utility Functions                                            ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"  [SEED] {seed}")


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        gpu_mem = getattr(props, "total_memory", getattr(props, "total_mem", 0)) / (1024**3)
        print(f"  [DEVICE] GPU: {torch.cuda.get_device_name(0)} ({gpu_mem:.1f} GB)")
    else:
        device = torch.device("cpu")
        print("  [DEVICE] CPU — training will be slow!")
    return device


def compute_class_weights(labels):
    classes, counts = np.unique(labels, return_counts=True)
    n_samples, n_classes = len(labels), len(classes)
    weights = n_samples / (n_classes * counts)
    print(f"  [CLASS WEIGHTS] {n_classes} classes:")
    for cls, cnt, w in zip(classes, counts, weights):
        print(f"    Class {cls}: {cnt:>5d} samples → w={w:.4f}")
    return torch.FloatTensor(weights)


class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.001):
        self.patience, self.min_delta = patience, min_delta
        self.best_score, self.counter, self.best_epoch = -float("inf"), 0, 0

    def __call__(self, score, epoch):
        if score > self.best_score + self.min_delta:
            self.best_score, self.counter, self.best_epoch = score, 0, epoch
            return False
        self.counter += 1
        print(f"  [EARLY STOP] {self.counter}/{self.patience} (best={self.best_score:.4f} @ep{self.best_epoch})")
        return self.counter >= self.patience


print("Utilities defined ✓")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 6 — Dataset & Tokenisation                                       ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class MutationDataset(Dataset):
    def __init__(self, encodings, labels):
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


def format_input_text(row):
    """
    NEW V2: Combine Gene + Variation + Clinical Text with explicit labels.

    Format: "Gene: {gene} Variation: {variation} Clinical Text: {text}"

    Why this helps:
      - BioBERT sees the structured field names as context
      - Gene and Variation get explicit attention instead of being
        buried at the start of a 10,000-word document
      - The tokenizer preserves the original casing and biomedical terms
        (unlike V1 which lowercased and stripped special chars)
    """
    gene = str(row.get("Gene", "")).strip()
    variation = str(row.get("Variation", "")).strip()
    text = str(row.get("Text", "")).strip()
    return f"Gene: {gene} Variation: {variation} Clinical Text: {text}"


def head_tail_tokenize(texts, tokenizer, max_len=512, head_len=255, tail_len=255):
    """Token-level head + tail truncation."""
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id
    content_budget = max_len - 2

    all_input_ids, all_attention_masks, all_token_type_ids = [], [], []
    long_count = 0

    for i, text in enumerate(texts):
        token_ids = tokenizer.encode(text, add_special_tokens=False)

        if len(token_ids) <= content_budget:
            truncated = token_ids
        else:
            truncated = token_ids[:head_len] + token_ids[-tail_len:]
            long_count += 1

        input_ids = [cls_id] + truncated + [sep_id]
        pad_len = max_len - len(input_ids)
        attention_mask = [1] * len(input_ids) + [0] * pad_len
        token_type_ids = [0] * max_len
        input_ids = input_ids + [pad_id] * pad_len

        all_input_ids.append(input_ids)
        all_attention_masks.append(attention_mask)
        all_token_type_ids.append(token_type_ids)

        if (i + 1) % 500 == 0 or (i + 1) == len(texts):
            print(f"    Tokenised {i+1}/{len(texts)}", end="\r")

    print(f"\n    {long_count}/{len(texts)} texts needed head+tail truncation")

    return {
        "input_ids":      torch.tensor(all_input_ids,      dtype=torch.long),
        "attention_mask": torch.tensor(all_attention_masks, dtype=torch.long),
        "token_type_ids": torch.tensor(all_token_type_ids,  dtype=torch.long),
    }


print("Dataset & tokenisation defined ✓")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 7 — Model Definition                                             ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class BioBERTClassifierV2(nn.Module):
    """
    V2 improvements:
      - Freeze first N encoder layers for training stability
      - Mean pooling option (better than [CLS] for some tasks)
      - Dropout before classifier head
    """

    def __init__(self, num_classes=NUM_CLASSES, dropout=DROPOUT_RATE, freeze_layers=FREEZE_LAYERS):
        super().__init__()
        self.bert = AutoModel.from_pretrained(MODEL_NAME)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(768, num_classes)

        # Freeze embeddings + first N encoder layers
        self._freeze_layers(freeze_layers)

        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = total - trainable
        print(f"  [MODEL] {MODEL_NAME}")
        print(f"  [MODEL] Head: 768 → {num_classes} | Dropout: {dropout}")
        print(f"  [MODEL] Frozen layers: 0-{freeze_layers-1} | Trainable layers: {freeze_layers}-11")
        print(f"  [MODEL] Params: {total:,} total | {trainable:,} trainable | {frozen:,} frozen")

    def _freeze_layers(self, n_layers):
        """Freeze embeddings and first n encoder layers."""
        # Freeze embeddings
        for param in self.bert.embeddings.parameters():
            param.requires_grad = False
        # Freeze first n encoder layers
        for i in range(n_layers):
            for param in self.bert.encoder.layer[i].parameters():
                param.requires_grad = False

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        # Use [CLS] token representation
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)
        return logits


print("BioBERTClassifierV2 defined ✓")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 8 — Evaluation Functions                                         ║
# ╚══════════════════════════════════════════════════════════════════════════╝

@torch.no_grad()
def get_predictions(model, loader, device):
    model.eval()
    all_preds, all_probs, all_labels = [], [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels = batch["labels"]

        with autocast(enabled=USE_FP16):
            logits = model(input_ids, attention_mask, token_type_ids)

        probs = F.softmax(logits.float(), dim=1).cpu().numpy()
        all_preds.extend(np.argmax(probs, axis=1))
        all_probs.append(probs)
        all_labels.extend(labels.numpy())
    return np.array(all_preds), np.vstack(all_probs), np.array(all_labels)


def compute_all_metrics(y_true, y_pred, y_prob):
    return {
        "accuracy":        round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro":    round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro":        round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_weighted":     round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "mcc":             round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "log_loss":        round(float(log_loss(y_true, y_prob, labels=np.arange(y_prob.shape[1]))), 4),
        "num_test_samples": int(len(y_true)),
    }


def plot_confusion_matrix(y_true, y_pred, class_names, output_path):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm, annot=annot, fmt="", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                linewidths=0.5, linecolor="grey", ax=ax)
    ax.set_title("BioBERT V2 — Test Confusion Matrix", fontsize=16, fontweight="bold", pad=20)
    ax.set_xlabel("Predicted", fontsize=13)
    ax.set_ylabel("True", fontsize=13)
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [PLOT] {output_path}")


def run_full_evaluation(model, test_loader, device, label_encoder, output_dir):
    class_names = label_encoder.classes_.astype(str).tolist()
    y_pred, y_prob, y_true = get_predictions(model, test_loader, device)
    metrics = compute_all_metrics(y_true, y_pred, y_prob)

    print("\n" + "─" * 70)
    print("  TEST SET METRICS")
    print("─" * 70)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<22s}: {v:.4f}")

    # Per-class report
    report = classification_report(y_true, y_pred, target_names=class_names,
                                   zero_division=0, digits=4)
    print("\n" + "─" * 70)
    print("  PER-CLASS REPORT")
    print("─" * 70)
    print(report)
    metrics["classification_report"] = report

    # Save classification report as text
    report_path = os.path.join(output_dir, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write("BioBERT V2 — Classification Report\n")
        f.write("=" * 60 + "\n\n")
        for k, v in metrics.items():
            if isinstance(v, float):
                f.write(f"{k:<22s}: {v:.4f}\n")
        f.write("\n" + "=" * 60 + "\n\n")
        f.write(report)
    print(f"  [SAVE] {report_path}")

    # Confusion matrix
    plot_confusion_matrix(y_true, y_pred, class_names,
                          os.path.join(output_dir, "confusion_matrix.png"))

    # Metrics JSON
    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({k: v for k, v in metrics.items() if k != "classification_report"},
                  f, indent=4)
    print(f"  [SAVE] {metrics_path}")

    return metrics


print("Evaluation functions defined ✓")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 9 — Training Functions                                           ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def train_one_epoch(model, loader, optimizer, scheduler, criterion, device, scaler):
    """Train one epoch with mixed precision."""
    model.train()
    total_loss, num_batches = 0.0, 0

    for batch_idx, batch in enumerate(loader):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels         = batch["labels"].to(device)

        optimizer.zero_grad()

        # Mixed precision forward pass
        with autocast(enabled=USE_FP16):
            logits = model(input_ids, attention_mask, token_type_ids)
            loss = criterion(logits, labels)

        # Mixed precision backward pass
        scaler.scale(loss).backward()

        # Gradient clipping (unscale first for proper clipping)
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()
        num_batches += 1

        if (batch_idx + 1) % 20 == 0:
            print(f"    Batch {batch_idx+1}/{len(loader)} loss={loss.item():.4f}", end="\r")

    print()
    return total_loss / num_batches


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, num_batches = 0.0, 0
    all_preds, all_labels = [], []

    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels         = batch["labels"].to(device)

        with autocast(enabled=USE_FP16):
            logits = model(input_ids, attention_mask, token_type_ids)
            loss = criterion(logits, labels)

        total_loss += loss.item()
        num_batches += 1
        all_preds.extend(torch.argmax(logits.float(), dim=1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / num_batches
    f1_val = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return avg_loss, f1_val


print("Training functions defined ✓")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 10 — MAIN TRAINING PIPELINE                                      ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def main():
    print("=" * 70)
    print("  BioBERT V2 — Gene Mutation Classification")
    print("  Targeting 70%+ accuracy")
    print("=" * 70)

    set_seed(SEED)
    device = get_device()

    # ── Step 1: Load Data ─────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("  STEP 1: Load Data & Format Input Text")
    print("─" * 70)

    df = pd.read_csv(DATA_PATH)

    # V2: Create structured input from raw columns
    # Uses Gene, Variation, Text (raw) — NOT the pre-cleaned model_text
    if "Text" in df.columns:
        df["input_text"] = df.apply(format_input_text, axis=1)
        print("  ✓ Using raw Gene + Variation + Text (structured format)")
    elif "full_text" in df.columns:
        df["input_text"] = df["full_text"]
        print("  ✓ Fallback: using full_text column")
    else:
        df["input_text"] = df["model_text"]
        print("  ✓ Fallback: using model_text column")

    texts = df["input_text"].fillna("").astype(str).values
    labels = df["label"].values
    print(f"  Total samples: {len(texts)}, Classes: {len(np.unique(labels))}")
    print(f"  Sample input (first 200 chars):\n    {texts[0][:200]}...")

    # 60/20/20 split
    X_temp, X_test, y_temp, y_test = train_test_split(
        texts, labels, test_size=0.20, random_state=SEED, stratify=labels)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=SEED, stratify=y_temp)
    print(f"  Split: train={len(X_train)} val={len(X_val)} test={len(X_test)}")

    # ── Step 2: Tokenise ──────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("  STEP 2: Head + Tail Tokenisation")
    print("─" * 70)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print(f"  Tokenizer: {MODEL_NAME} (vocab={tokenizer.vocab_size})")

    print("  Tokenising train...")
    train_enc = head_tail_tokenize(X_train.tolist(), tokenizer)
    print("  Tokenising val...")
    val_enc = head_tail_tokenize(X_val.tolist(), tokenizer)
    print("  Tokenising test...")
    test_enc = head_tail_tokenize(X_test.tolist(), tokenizer)

    # ── Step 3: DataLoaders ───────────────────────────────────────────
    print("\n" + "─" * 70)
    print("  STEP 3: DataLoaders")
    print("─" * 70)

    train_loader = DataLoader(MutationDataset(train_enc, y_train), batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(MutationDataset(val_enc, y_val),     batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(MutationDataset(test_enc, y_test),   batch_size=BATCH_SIZE, shuffle=False)
    print(f"  Batches: train={len(train_loader)} val={len(val_loader)} test={len(test_loader)}")

    # ── Step 4: Model ─────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("  STEP 4: BioBERT V2 Classifier")
    print("─" * 70)

    model = BioBERTClassifierV2().to(device)

    # ── Step 5: Loss + Optimizer + Scheduler ──────────────────────────
    print("\n" + "─" * 70)
    print("  STEP 5: Weighted Loss + Differential LR + Scheduler")
    print("─" * 70)

    class_weights = compute_class_weights(y_train).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)
    print(f"  Loss: CrossEntropy (weighted + label_smoothing={LABEL_SMOOTHING})")

    # Differential learning rates:
    #   - BERT unfrozen layers: 2e-5 (gentle fine-tuning)
    #   - Classifier head: 5e-5 (learn faster)
    bert_params = [p for n, p in model.named_parameters()
                   if "classifier" not in n and p.requires_grad]
    classifier_params = [p for n, p in model.named_parameters()
                         if "classifier" in n and p.requires_grad]

    optimizer = torch.optim.AdamW([
        {"params": bert_params,       "lr": LEARNING_RATE},
        {"params": classifier_params, "lr": CLASSIFIER_LR},
    ], weight_decay=WEIGHT_DECAY, eps=1e-8)

    print(f"  AdamW: BERT lr={LEARNING_RATE}, Head lr={CLASSIFIER_LR}")

    total_steps = len(train_loader) * MAX_EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    print(f"  Scheduler: {warmup_steps} warmup / {total_steps} total steps")

    # Mixed precision scaler
    scaler = GradScaler(enabled=USE_FP16)
    print(f"  FP16: {'enabled ✓' if USE_FP16 else 'disabled'}")

    early_stopping = EarlyStopping(patience=PATIENCE)

    # ── Step 6: Training Loop ─────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  TRAINING (V2)")
    print("=" * 70)

    history = {"train_loss": [], "val_loss": [], "val_f1_macro": [],
               "learning_rates": [], "epoch_times": []}
    best_val_f1 = -1.0
    best_model_path = os.path.join(OUTPUT_DIR, "best_model.pt")

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.time()
        current_lr = optimizer.param_groups[0]["lr"]
        history["learning_rates"].append(current_lr)

        print(f"\n  ── Epoch {epoch}/{MAX_EPOCHS}  (BERT LR: {current_lr:.2e}) ──")

        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, criterion, device, scaler)
        val_loss, val_f1 = validate(model, val_loader, criterion, device)

        epoch_time = time.time() - epoch_start
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_f1_macro"].append(val_f1)
        history["epoch_times"].append(epoch_time)

        print(f"  Train Loss: {train_loss:.4f}  |  Val Loss: {val_loss:.4f}  "
              f"|  Val F1: {val_f1:.4f}  |  Time: {epoch_time:.1f}s")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_model_path)
            print(f"  ★ New best model saved (F1={val_f1:.4f})")

        if early_stopping(val_f1, epoch):
            print(f"\n  [EARLY STOP] at epoch {epoch}")
            break

    # ── Step 7: Save Artifacts ────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  SAVING ARTIFACTS")
    print("=" * 70)

    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "tokenizer"))
    print("  [SAVE] Tokenizer")

    le = joblib.load(LABEL_ENC_PATH)
    joblib.dump(le, os.path.join(OUTPUT_DIR, "label_encoder.pkl"))
    print("  [SAVE] Label encoder")

    with open(os.path.join(OUTPUT_DIR, "training_history.json"), "w") as f:
        json.dump(history, f, indent=4)
    print("  [SAVE] Training history")

    # ── Step 8: Evaluate on Test Set ──────────────────────────────────
    print("\n" + "=" * 70)
    print("  FINAL EVALUATION ON TEST SET (V2)")
    print("=" * 70)

    model.load_state_dict(torch.load(best_model_path, map_location=device))
    print(f"  Loaded best model (val F1={best_val_f1:.4f})")

    metrics = run_full_evaluation(model, test_loader, device, le, OUTPUT_DIR)

    # ── Step 9: Training History Plots ────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    epochs_range = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs_range, history["train_loss"], "b-o", label="Train")
    axes[0].plot(epochs_range, history["val_loss"],   "r-o", label="Val")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs_range, history["val_f1_macro"], "g-o")
    axes[1].set_title("Val F1 (Macro)"); axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs_range, history["learning_rates"], "m-o")
    axes[2].set_title("Learning Rate"); axes[2].grid(True, alpha=0.3)

    plt.suptitle("BioBERT V2 Training History", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "training_history.png"), dpi=150)
    plt.show()

    # ── Done ──────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  ✓ V2 PIPELINE COMPLETE")
    print("=" * 70)
    print(f"  Best val F1 (macro)  : {best_val_f1:.4f}")
    print(f"  Test accuracy        : {metrics['accuracy']:.4f}")
    print(f"  Test F1 (macro)      : {metrics['f1_macro']:.4f}")
    print(f"  Test MCC             : {metrics['mcc']:.4f}")
    print(f"  Outputs              : {OUTPUT_DIR}/")
    print("=" * 70)


if __name__ == "__main__":
    main()

"""
==============================================================================
  BioBERT V3 — Full Fine-Tuning for 70%+ Accuracy
==============================================================================
  V1 (52%): 5 epochs too few, model was still learning.
  V2 (38%): Over-freezing (6 layers) + label smoothing killed performance.

  V3 strategy:
    1. NO frozen layers — full fine-tuning for maximum learning capacity
    2. NO label smoothing — only class-weighted loss
    3. Structured input: "Gene: {gene} Variation: {var} Clinical Text: {text}"
    4. 8 epochs with patience=5
    5. FP16 + gradient clipping (speed + stability)
    6. Differential LR: bert=2e-5, head=3e-5
==============================================================================
"""

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 1 — Install & Imports                                            ║
# ╚══════════════════════════════════════════════════════════════════════════╝

import subprocess, sys
for pkg in ["transformers", "torch", "scikit-learn", "seaborn", "matplotlib", "joblib"]:
    try:
        __import__(pkg)
    except ImportError:
        print(f"Installing {pkg}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import os, json, random, time, re, warnings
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
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, log_loss, confusion_matrix, classification_report,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore", category=FutureWarning)
print("All imports successful ✓")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 2 — Google Drive Mount                                           ║
# ╚══════════════════════════════════════════════════════════════════════════╝

try:
    from google.colab import drive
    drive.mount('/content/drive')
    print("  Google Drive mounted ✓")
    IS_COLAB = True
except ImportError:
    print("  Not on Colab — local mode")
    IS_COLAB = False

# ═══════════════════════════════════════════════════
#  YOUR GOOGLE DRIVE FOLDER:
DRIVE_FOLDER = "/content/drive/MyDrive/FYP_DATA"
# ═══════════════════════════════════════════════════

def find_file(filename):
    if os.path.exists(DRIVE_FOLDER):
        for root, dirs, flist in os.walk(DRIVE_FOLDER):
            if filename in flist:
                return os.path.join(root, filename)
    for root, dirs, flist in os.walk("/content"):
        dirs[:] = [d for d in dirs if not d.startswith('.') and d != 'drive']
        if filename in flist:
            return os.path.join(root, filename)
    if os.path.exists(filename):
        return filename
    return None

DATA_PATH = find_file("clean_train.csv")
LABEL_ENC_PATH = find_file("label_encoder.pkl")

if DATA_PATH is None or LABEL_ENC_PATH is None:
    missing = [f for f, p in [("clean_train.csv", DATA_PATH), ("label_encoder.pkl", LABEL_ENC_PATH)] if p is None]
    raise FileNotFoundError(f"Missing: {', '.join(missing)} — put in {DRIVE_FOLDER}")

print(f"  Data:  {DATA_PATH}")
print(f"  Label: {LABEL_ENC_PATH}")

OUTPUT_DIR = "./biobert_outputs_v3"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 3 — Configuration V3                                             ║
# ╚══════════════════════════════════════════════════════════════════════════╝

MODEL_NAME     = "dmis-lab/biobert-base-cased-v1.1"
SEED           = 42
NUM_CLASSES    = 9
MAX_LEN        = 512
HEAD_TOKENS    = 255          # [CLS] + 255 + 255 + [SEP] = 512
TAIL_TOKENS    = 255
DROPOUT_RATE   = 0.3

# Training — user-specified settings
BATCH_SIZE         = 16
LEARNING_RATE      = 2e-5       # BERT encoder LR
CLASSIFIER_LR      = 3e-5       # Classifier head LR
WEIGHT_DECAY       = 0.01
MAX_EPOCHS         = 15         # Model was still improving at epoch 8, giving more room
PATIENCE           = 5
WARMUP_RATIO       = 0.1
FREEZE_LAYERS      = 0          # FULL fine-tuning — no frozen layers
USE_FP16           = True
GRADIENT_CLIP      = 1.0

print("V3 Configuration:")
print(f"  Model:      {MODEL_NAME}")
print(f"  Epochs:     {MAX_EPOCHS}  (patience={PATIENCE})")
print(f"  Batch:      {BATCH_SIZE}")
print(f"  LR:         BERT={LEARNING_RATE}  Head={CLASSIFIER_LR}")
print(f"  Freeze:     {FREEZE_LAYERS} layers (full fine-tuning)")
print(f"  FP16:       {USE_FP16}")
print(f"  Grad clip:  {GRADIENT_CLIP}")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 4 — Utilities                                                    ║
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
        mem = getattr(props, "total_memory", getattr(props, "total_mem", 0)) / (1024**3)
        print(f"  [DEVICE] GPU: {torch.cuda.get_device_name(0)} ({mem:.1f} GB)")
    else:
        device = torch.device("cpu")
        print("  [DEVICE] CPU (will be slow!)")
    return device

def compute_class_weights(labels):
    classes, counts = np.unique(labels, return_counts=True)
    n = len(labels)
    k = len(classes)
    weights = n / (k * counts)
    print(f"  [WEIGHTS] {k} classes:")
    for c, cnt, w in zip(classes, counts, weights):
        print(f"    Class {c}: {cnt:>5d} → w={w:.4f}")
    return torch.FloatTensor(weights)

class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.best = -float("inf")
        self.counter = 0
        self.best_epoch = 0

    def __call__(self, score, epoch):
        if score > self.best + self.min_delta:
            self.best = score
            self.counter = 0
            self.best_epoch = epoch
            return False
        self.counter += 1
        print(f"  [EARLY STOP] {self.counter}/{self.patience} (best={self.best:.4f} @ep{self.best_epoch})")
        return self.counter >= self.patience

print("Utilities ✓")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 5 — Dataset & Tokenisation                                       ║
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


def build_input_text(row):
    """
    V3: Structured format combining Gene + Variation + Clinical Text.
    Format: "Gene: {gene} Variation: {variation} Clinical Text: {text}"
    Uses model_text (cleaned) for the clinical text portion.
    """
    gene = str(row.get("Gene", "")).strip()
    var  = str(row.get("Variation", "")).strip()
    text = str(row.get("model_text", "")).strip()
    return f"Gene: {gene} Variation: {var} Clinical Text: {text}"


def head_tail_tokenize(texts, tokenizer, max_len=512, head_len=255, tail_len=255):
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id
    budget = max_len - 2

    all_ids, all_masks, all_types = [], [], []
    trunc_count = 0

    for i, text in enumerate(texts):
        tokens = tokenizer.encode(text, add_special_tokens=False)

        if len(tokens) <= budget:
            content = tokens
        else:
            content = tokens[:head_len] + tokens[-tail_len:]
            trunc_count += 1

        ids = [cls_id] + content + [sep_id]
        pad = max_len - len(ids)
        mask = [1] * len(ids) + [0] * pad
        types = [0] * max_len
        ids = ids + [pad_id] * pad

        all_ids.append(ids)
        all_masks.append(mask)
        all_types.append(types)

        if (i + 1) % 500 == 0 or (i + 1) == len(texts):
            print(f"    {i+1}/{len(texts)}", end="\r")

    print(f"\n    {trunc_count}/{len(texts)} truncated via head+tail")

    return {
        "input_ids":      torch.tensor(all_ids,   dtype=torch.long),
        "attention_mask": torch.tensor(all_masks,  dtype=torch.long),
        "token_type_ids": torch.tensor(all_types,  dtype=torch.long),
    }

print("Dataset & tokenisation ✓")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 6 — Model                                                        ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class BioBERTClassifierV3(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout=DROPOUT_RATE, freeze_layers=FREEZE_LAYERS):
        super().__init__()
        self.bert = AutoModel.from_pretrained(MODEL_NAME)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(768, num_classes)

        # Optionally freeze first N layers (0 = full fine-tuning)
        if freeze_layers > 0:
            for param in self.bert.embeddings.parameters():
                param.requires_grad = False
            for i in range(freeze_layers):
                for param in self.bert.encoder.layer[i].parameters():
                    param.requires_grad = False

        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if freeze_layers > 0:
            print(f"  [MODEL] Frozen: embeddings + layers 0-{freeze_layers-1}")
        else:
            print(f"  [MODEL] Full fine-tuning — all layers trainable")
        print(f"  [MODEL] {total:,} total | {trainable:,} trainable | {total-trainable:,} frozen")

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                        token_type_ids=token_type_ids)
        cls = self.dropout(out.last_hidden_state[:, 0, :])
        return self.classifier(cls)

print("BioBERTClassifierV3 ✓")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 7 — Evaluation                                                   ║
# ╚══════════════════════════════════════════════════════════════════════════╝

@torch.no_grad()
def get_predictions(model, loader, device):
    model.eval()
    preds, probs, labels = [], [], []
    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        types = batch["token_type_ids"].to(device)

        with torch.amp.autocast("cuda", enabled=USE_FP16):
            logits = model(ids, mask, types)

        p = F.softmax(logits.float(), dim=1).cpu().numpy()
        preds.extend(np.argmax(p, axis=1))
        probs.append(p)
        labels.extend(batch["labels"].numpy())
    return np.array(preds), np.vstack(probs), np.array(labels)


def compute_metrics(y_true, y_pred, y_prob):
    return {
        "accuracy":        round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro":    round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro":        round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_weighted":     round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "mcc":             round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "log_loss":        round(float(log_loss(y_true, y_prob, labels=np.arange(y_prob.shape[1]))), 4),
    }


def plot_confusion_matrix(y_true, y_pred, names, path):
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i,j]}\n({cm_pct[i,j]:.0f}%)"
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm, annot=annot, fmt="", cmap="Blues",
                xticklabels=names, yticklabels=names, linewidths=0.5, ax=ax)
    ax.set_title("BioBERT V3 — Confusion Matrix", fontsize=16, fontweight="bold")
    ax.set_xlabel("Predicted", fontsize=13)
    ax.set_ylabel("True", fontsize=13)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  [PLOT] {path}")


def full_evaluation(model, loader, device, le, out_dir):
    names = le.classes_.astype(str).tolist()
    y_pred, y_prob, y_true = get_predictions(model, loader, device)
    metrics = compute_metrics(y_true, y_pred, y_prob)

    print("\n" + "─" * 70)
    print("  TEST RESULTS")
    print("─" * 70)
    for k, v in metrics.items():
        print(f"  {k:<22s}: {v:.4f}")

    report = classification_report(y_true, y_pred, target_names=names,
                                   zero_division=0, digits=4)
    print("\n" + "─" * 70)
    print("  PER-CLASS REPORT")
    print("─" * 70)
    print(report)

    # Save report
    rpath = os.path.join(out_dir, "classification_report.txt")
    with open(rpath, "w") as f:
        f.write("BioBERT V3 — Classification Report\n" + "=" * 60 + "\n\n")
        for k, v in metrics.items():
            f.write(f"{k:<22s}: {v:.4f}\n")
        f.write("\n" + "=" * 60 + "\n\n" + report)
    print(f"  [SAVE] {rpath}")

    plot_confusion_matrix(y_true, y_pred, names, os.path.join(out_dir, "confusion_matrix.png"))

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"  [SAVE] metrics.json")

    return metrics

print("Evaluation ✓")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 8 — Training Functions                                           ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def train_epoch(model, loader, optimizer, scheduler, criterion, device, scaler):
    model.train()
    total_loss, n = 0.0, 0
    for i, batch in enumerate(loader):
        ids    = batch["input_ids"].to(device)
        mask   = batch["attention_mask"].to(device)
        types  = batch["token_type_ids"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        with torch.amp.autocast("cuda", enabled=USE_FP16):
            logits = model(ids, mask, types)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRADIENT_CLIP)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()
        n += 1
        if (i + 1) % 25 == 0:
            print(f"    batch {i+1}/{len(loader)}  loss={loss.item():.4f}", end="\r")
    print()
    return total_loss / n


@torch.no_grad()
def validate_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, n = 0.0, 0
    all_preds, all_labels = [], []
    for batch in loader:
        ids    = batch["input_ids"].to(device)
        mask   = batch["attention_mask"].to(device)
        types  = batch["token_type_ids"].to(device)
        labels = batch["labels"].to(device)

        with torch.amp.autocast("cuda", enabled=USE_FP16):
            logits = model(ids, mask, types)
            loss = criterion(logits, labels)

        total_loss += loss.item()
        n += 1
        all_preds.extend(torch.argmax(logits.float(), dim=1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return total_loss / n, f1_score(all_labels, all_preds, average="macro", zero_division=0)

print("Training functions ✓")

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CELL 9 — MAIN PIPELINE                                                ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def main():
    print("=" * 70)
    print("  BioBERT V3 — Gene Mutation Classification")
    print("  Target: 70%+ accuracy")
    print("=" * 70)

    set_seed(SEED)
    device = get_device()

    # ── Load & Prepare Data ───────────────────────────────────────────
    print("\n" + "─" * 70)
    print("  STEP 1: Load Data")
    print("─" * 70)

    df = pd.read_csv(DATA_PATH)
    print(f"  Columns: {list(df.columns)}")

    # V3: Gene + Variation prefix + cleaned model_text
    if "model_text" in df.columns and "Gene" in df.columns:
        df["input_text"] = df.apply(build_input_text, axis=1)
        print("  ✓ V3 format: Gene + Variation + cleaned model_text")
    elif "model_text" in df.columns:
        df["input_text"] = df["model_text"]
        print("  ✓ Fallback: model_text only")
    else:
        df["input_text"] = df.apply(
            lambda r: f"Gene: {r.get('Gene','')} Variation: {r.get('Variation','')} {r.get('Text','')}",
            axis=1)
        print("  ✓ Fallback: raw text with prefix")

    texts = df["input_text"].fillna("").astype(str).values
    labels = df["label"].values
    print(f"  Samples: {len(texts)}, Classes: {len(np.unique(labels))}")
    print(f"  Example (200 chars): {texts[0][:200]}...")

    # 60/20/20 stratified split
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        texts, labels, test_size=0.20, random_state=SEED, stratify=labels)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, random_state=SEED, stratify=y_tmp)
    print(f"  Split: train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")

    # ── Tokenise ──────────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("  STEP 2: Tokenise (head+tail)")
    print("─" * 70)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print(f"  Tokenizer: vocab={tokenizer.vocab_size}")

    print("  Train:")
    train_enc = head_tail_tokenize(X_train.tolist(), tokenizer)
    print("  Val:")
    val_enc = head_tail_tokenize(X_val.tolist(), tokenizer)
    print("  Test:")
    test_enc = head_tail_tokenize(X_test.tolist(), tokenizer)

    # ── DataLoaders ───────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("  STEP 3: DataLoaders")
    print("─" * 70)

    train_loader = DataLoader(MutationDataset(train_enc, y_train), batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(MutationDataset(val_enc, y_val),     batch_size=BATCH_SIZE)
    test_loader  = DataLoader(MutationDataset(test_enc, y_test),   batch_size=BATCH_SIZE)
    print(f"  Batches: train={len(train_loader)}  val={len(val_loader)}  test={len(test_loader)}")

    # ── Model ─────────────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("  STEP 4: BioBERT V3")
    print("─" * 70)

    model = BioBERTClassifierV3().to(device)

    # ── Loss + Optimizer ──────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("  STEP 5: Loss + Optimizer + Scheduler")
    print("─" * 70)

    weights = compute_class_weights(y_train).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.0)
    print(f"  Loss: CrossEntropy (class-weighted, label_smoothing=0.0)")

    # Differential LR: BERT layers get lower LR, classifier head gets higher
    bert_params = [p for n, p in model.named_parameters()
                   if "classifier" not in n and p.requires_grad]
    head_params = [p for n, p in model.named_parameters()
                   if "classifier" in n and p.requires_grad]

    optimizer = torch.optim.AdamW([
        {"params": bert_params, "lr": LEARNING_RATE},
        {"params": head_params, "lr": CLASSIFIER_LR},
    ], weight_decay=WEIGHT_DECAY)
    print(f"  AdamW: BERT lr={LEARNING_RATE}  Head lr={CLASSIFIER_LR}")

    total_steps = len(train_loader) * MAX_EPOCHS
    warmup = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total_steps)
    print(f"  Scheduler: {warmup} warmup / {total_steps} total")

    scaler = torch.amp.GradScaler("cuda", enabled=USE_FP16)
    early_stop = EarlyStopping(patience=PATIENCE)
    print(f"  FP16: {USE_FP16}  |  Grad clip: {GRADIENT_CLIP}")

    # ── Training Loop ─────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  TRAINING V3")
    print("=" * 70)

    history = {"train_loss": [], "val_loss": [], "val_f1": [], "lr": [], "time": []}
    best_f1 = -1.0
    best_path = os.path.join(OUTPUT_DIR, "best_model.pt")

    for epoch in range(1, MAX_EPOCHS + 1):
        t0 = time.time()
        lr_now = optimizer.param_groups[0]["lr"]
        history["lr"].append(lr_now)

        print(f"\n  ── Epoch {epoch}/{MAX_EPOCHS}  (LR: {lr_now:.2e}) ──")

        t_loss = train_epoch(model, train_loader, optimizer, scheduler, criterion, device, scaler)
        v_loss, v_f1 = validate_epoch(model, val_loader, criterion, device)
        dt = time.time() - t0

        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)
        history["val_f1"].append(v_f1)
        history["time"].append(dt)

        print(f"  Train: {t_loss:.4f}  |  Val: {v_loss:.4f}  |  F1: {v_f1:.4f}  |  {dt:.0f}s")

        if v_f1 > best_f1:
            best_f1 = v_f1
            torch.save(model.state_dict(), best_path)
            print(f"  ★ Best model saved (F1={v_f1:.4f})")

        if early_stop(v_f1, epoch):
            print(f"\n  [STOPPED] at epoch {epoch}")
            break

    # ── Save Artifacts ────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  SAVING")
    print("=" * 70)

    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "tokenizer"))
    print("  [SAVE] Tokenizer")

    le = joblib.load(LABEL_ENC_PATH)
    joblib.dump(le, os.path.join(OUTPUT_DIR, "label_encoder.pkl"))
    print("  [SAVE] Label encoder")

    with open(os.path.join(OUTPUT_DIR, "training_history.json"), "w") as f:
        json.dump(history, f, indent=4)
    print("  [SAVE] Training history")

    # ── Evaluate ──────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  FINAL TEST EVALUATION (V3)")
    print("=" * 70)

    model.load_state_dict(torch.load(best_path, map_location=device))
    print(f"  Loaded best model (val F1={best_f1:.4f})")
    metrics = full_evaluation(model, test_loader, device, le, OUTPUT_DIR)

    # ── Plots ─────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ep = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(ep, history["train_loss"], "b-o", label="Train")
    axes[0].plot(ep, history["val_loss"], "r-o", label="Val")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(ep, history["val_f1"], "g-o")
    axes[1].set_title("Val F1 (Macro)"); axes[1].grid(True, alpha=0.3)

    axes[2].plot(ep, history["lr"], "m-o")
    axes[2].set_title("Learning Rate"); axes[2].grid(True, alpha=0.3)

    plt.suptitle("BioBERT V3 Training History", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "training_history.png"), dpi=150)
    plt.show()

    # ── Done ──────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  ✓ V3 COMPLETE")
    print("=" * 70)
    print(f"  Best val F1  : {best_f1:.4f}")
    print(f"  Test accuracy: {metrics['accuracy']:.4f}")
    print(f"  Test F1      : {metrics['f1_macro']:.4f}")
    print(f"  Test MCC     : {metrics['mcc']:.4f}")
    print(f"  Outputs      : {OUTPUT_DIR}/")
    print("=" * 70)


if __name__ == "__main__":
    main()

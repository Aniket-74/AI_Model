"""
==============================================================================
  BioBERT Fine-Tuning Pipeline — Training Script
==============================================================================
  Orchestrates the full training pipeline:
    1. Load & split data (60/20/20)
    2. Head + tail tokenisation
    3. Class-weighted CrossEntropyLoss
    4. AdamW optimizer + linear warmup scheduler
    5. Training loop with early stopping
    6. Save best model, tokenizer, label encoder, and training history
    7. Auto-run final evaluation on test set
==============================================================================
"""

import os
import sys
import argparse
import json
import time
import numpy as np
import joblib
import torch
import torch.nn as nn
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score

# ── Local imports ─────────────────────────────────────────────────────────
from utils import set_seed, get_device, compute_class_weights, EarlyStopping
from dataset import (
    MODEL_NAME,
    head_tail_tokenize,
    load_and_split_data,
    MutationDataset,
    create_data_loaders,
)
from model import BioBERTClassifier


# ── Configuration ─────────────────────────────────────────────────────────

# Paths
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
DATA_PATH      = os.path.join(BASE_DIR, "..", "..", "dataset", "processed data", "clean_train.csv")
LABEL_ENC_PATH = os.path.join(BASE_DIR, "..", "..", "dataset", "processed data", "label_encoder.pkl")
OUTPUT_DIR     = os.path.join(BASE_DIR, "outputs")

# Hyperparameters
SEED           = 42
NUM_CLASSES    = 9
BATCH_SIZE     = 16
LEARNING_RATE  = 2e-5
WEIGHT_DECAY   = 0.01
MAX_EPOCHS     = 5
PATIENCE       = 3          # early stopping patience
WARMUP_RATIO   = 0.1        # 10% of total steps for LR warmup
MAX_LEN        = 512


# ── Training Loop ─────────────────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """
    Train for one full epoch and return average loss.

    Gradient accumulation is NOT used here because batch_size=16 is
    small enough for most GPUs (≤ 6 GB VRAM with BERT-base).
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels         = batch["labels"].to(device)

        optimizer.zero_grad()

        logits = model(input_ids, attention_mask, token_type_ids)
        loss = criterion(logits, labels)

        loss.backward()

        # Gradient clipping — prevents exploding gradients during fine-tuning
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


# ── Validation Loop ───────────────────────────────────────────────────────

@torch.no_grad()
def validate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple:
    """
    Validate the model and return (avg_loss, f1_macro, all_preds, all_labels).

    Runs in torch.no_grad() context for memory efficiency and speed.
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_preds = []
    all_labels = []

    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels         = batch["labels"].to(device)

        logits = model(input_ids, attention_mask, token_type_ids)
        loss = criterion(logits, labels)

        total_loss += loss.item()
        num_batches += 1

        preds = torch.argmax(logits, dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / num_batches
    f1_macro_val = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    return avg_loss, f1_macro_val, np.array(all_preds), np.array(all_labels)


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="BioBERT Fine-Tuning for Gene Mutation Classification")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run 1 epoch on 64 samples — for pipeline validation only")
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS,
                        help=f"Number of training epochs (default: {MAX_EPOCHS})")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help=f"Batch size (default: {BATCH_SIZE})")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE,
                        help=f"Learning rate (default: {LEARNING_RATE})")
    args = parser.parse_args()

    # ── Setup ─────────────────────────────────────────────────────────
    print("=" * 70)
    print("  BioBERT Fine-Tuning Pipeline — Gene Mutation Classification")
    print("=" * 70)
    print()

    set_seed(SEED)
    device = get_device()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Data ──────────────────────────────────────────────────────────
    print()
    print("─" * 70)
    print("  STEP 1: Load & Split Data (60/20/20)")
    print("─" * 70)

    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data(
        data_path=DATA_PATH, seed=SEED,
    )

    # Dry-run: use a tiny subset
    if args.dry_run:
        print("\n  ⚠  DRY RUN MODE — using 64 samples only\n")
        X_train, y_train = X_train[:64], y_train[:64]
        X_val,   y_val   = X_val[:32],   y_val[:32]
        X_test,  y_test  = X_test[:32],  y_test[:32]
        args.epochs = 1

    # ── Tokenisation ──────────────────────────────────────────────────
    print()
    print("─" * 70)
    print("  STEP 2: Tokenise with Head + Tail Truncation")
    print("─" * 70)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print(f"  [TOKENIZER] Loaded '{MODEL_NAME}' (vocab size: {tokenizer.vocab_size})")

    print("  [TOKENIZER] Tokenising train set...")
    train_enc = head_tail_tokenize(X_train.tolist(), tokenizer, max_len=MAX_LEN)
    print("  [TOKENIZER] Tokenising val set...")
    val_enc   = head_tail_tokenize(X_val.tolist(),   tokenizer, max_len=MAX_LEN)
    print("  [TOKENIZER] Tokenising test set...")
    test_enc  = head_tail_tokenize(X_test.tolist(),  tokenizer, max_len=MAX_LEN)

    # ── Datasets & Loaders ────────────────────────────────────────────
    print()
    print("─" * 70)
    print("  STEP 3: Create DataLoaders")
    print("─" * 70)

    train_dataset = MutationDataset(train_enc, y_train)
    val_dataset   = MutationDataset(val_enc,   y_val)
    test_dataset  = MutationDataset(test_enc,  y_test)

    train_loader, val_loader, test_loader = create_data_loaders(
        train_dataset, val_dataset, test_dataset, batch_size=args.batch_size,
    )

    # ── Model ─────────────────────────────────────────────────────────
    print()
    print("─" * 70)
    print("  STEP 4: Initialise BioBERT Classifier")
    print("─" * 70)

    model = BioBERTClassifier(num_classes=NUM_CLASSES).to(device)

    # ── Loss (class-weighted) ─────────────────────────────────────────
    print()
    print("─" * 70)
    print("  STEP 5: Compute Class Weights & Loss Function")
    print("─" * 70)

    class_weights = compute_class_weights(y_train).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    print(f"  [LOSS] CrossEntropyLoss with class weights on {device}")

    # ── Optimizer & Scheduler ─────────────────────────────────────────
    print()
    print("─" * 70)
    print("  STEP 6: AdamW Optimizer & Linear Warmup Scheduler")
    print("─" * 70)

    # Separate BERT parameters from classifier head for potential
    # differential learning rates (not used here but the structure
    # makes it trivial to add later)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=WEIGHT_DECAY,
        eps=1e-8,
    )
    print(f"  [OPTIM] AdamW  lr={args.lr}  weight_decay={WEIGHT_DECAY}")

    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * WARMUP_RATIO)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    print(f"  [SCHED] Linear warmup: {warmup_steps} steps, total: {total_steps} steps")

    # ── Early Stopping ────────────────────────────────────────────────
    early_stopping = EarlyStopping(patience=PATIENCE)

    # ── Training ──────────────────────────────────────────────────────
    print()
    print("=" * 70)
    print("  TRAINING")
    print("=" * 70)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_f1_macro": [],
        "learning_rates": [],
        "epoch_times": [],
    }
    best_val_f1 = -1.0

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        print(f"\n  ── Epoch {epoch}/{args.epochs} ──")

        # Current LR
        current_lr = optimizer.param_groups[0]["lr"]
        history["learning_rates"].append(current_lr)
        print(f"  LR: {current_lr:.2e}")

        # Train
        train_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, criterion, device,
        )

        # Validate
        val_loss, val_f1, val_preds, val_labels = validate(
            model, val_loader, criterion, device,
        )

        epoch_time = time.time() - epoch_start

        # Record history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_f1_macro"].append(val_f1)
        history["epoch_times"].append(epoch_time)

        print(f"  Train Loss: {train_loss:.4f}  |  Val Loss: {val_loss:.4f}  "
              f"|  Val F1 (macro): {val_f1:.4f}  |  Time: {epoch_time:.1f}s")

        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_path = os.path.join(OUTPUT_DIR, "best_model.pt")
            torch.save(model.state_dict(), best_model_path)
            print(f"  ★ New best model saved (F1={val_f1:.4f})")

        # Early stopping check
        if early_stopping(val_f1, epoch):
            print(f"\n  [EARLY STOP] Triggered at epoch {epoch}. "
                  f"Best F1={early_stopping.best_score:.4f} at epoch {early_stopping.best_epoch}")
            break

    # ── Save Artifacts ────────────────────────────────────────────────
    print()
    print("=" * 70)
    print("  SAVING ARTIFACTS")
    print("=" * 70)

    # 1. Tokenizer
    tokenizer_path = os.path.join(OUTPUT_DIR, "tokenizer")
    tokenizer.save_pretrained(tokenizer_path)
    print(f"  [SAVE] Tokenizer → {tokenizer_path}")

    # 2. Label encoder (copy from processed data)
    le = joblib.load(LABEL_ENC_PATH)
    le_save_path = os.path.join(OUTPUT_DIR, "label_encoder.pkl")
    joblib.dump(le, le_save_path)
    print(f"  [SAVE] Label encoder → {le_save_path}")

    # 3. Training history
    history_path = os.path.join(OUTPUT_DIR, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=4)
    print(f"  [SAVE] Training history → {history_path}")

    # 4. Test labels & encodings (for standalone evaluation)
    np.save(os.path.join(OUTPUT_DIR, "y_test.npy"), y_test)
    torch.save(test_enc, os.path.join(OUTPUT_DIR, "test_encodings.pt"))
    print(f"  [SAVE] Test labels & encodings → {OUTPUT_DIR}")

    # ── Final Evaluation on Test Set ──────────────────────────────────
    print()
    print("=" * 70)
    print("  FINAL EVALUATION ON TEST SET")
    print("=" * 70)

    # Load best model weights
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    print(f"  [EVAL] Loaded best model (val F1={best_val_f1:.4f})")

    # Run evaluation script
    from evaluate import run_evaluation
    run_evaluation(
        model=model,
        test_loader=test_loader,
        device=device,
        label_encoder=le,
        output_dir=OUTPUT_DIR,
    )

    print()
    print("=" * 70)
    print("  PIPELINE COMPLETE")
    print("=" * 70)
    print(f"  Best validation F1 (macro): {best_val_f1:.4f}")
    print(f"  All outputs saved to:       {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()

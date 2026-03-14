"""
==============================================================================
  BioBERT Fine-Tuning Pipeline — Evaluation Module
==============================================================================
  Computes all required metrics on the test set:
    • Accuracy
    • Precision  (macro)
    • Recall     (macro)
    • F1-Score   (macro & weighted)
    • MCC        (Matthews Correlation Coefficient)
    • Log Loss   (using softmax probabilities)
    • Confusion Matrix  (saved as heatmap PNG)
    • Per-class classification report

  Can be run standalone:  python evaluate.py
  Or called from train.py via run_evaluation().
==============================================================================
"""

import os
import sys
import argparse
import numpy as np
import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")        # Non-interactive backend for servers / Colab
import matplotlib.pyplot as plt
import seaborn as sns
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

from utils import save_metrics


# ── Core Evaluation ───────────────────────────────────────────────────────

@torch.no_grad()
def get_predictions(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple:
    """
    Run inference on a DataLoader and collect predictions + probabilities.

    Returns:
        (all_preds, all_probs, all_labels)
            - all_preds:  (N,)              argmax class indices
            - all_probs:  (N, num_classes)  softmax probabilities
            - all_labels: (N,)              ground-truth labels
    """
    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []

    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels         = batch["labels"]

        logits = model(input_ids, attention_mask, token_type_ids)
        probs  = F.softmax(logits, dim=1).cpu().numpy()
        preds  = np.argmax(probs, axis=1)

        all_preds.extend(preds)
        all_probs.append(probs)
        all_labels.extend(labels.numpy())

    return (
        np.array(all_preds),
        np.vstack(all_probs),
        np.array(all_labels),
    )


# ── Metrics Computation ──────────────────────────────────────────────────

def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict:
    """
    Compute every required evaluation metric.

    Args:
        y_true:  Ground-truth class labels  (N,).
        y_pred:  Predicted class labels     (N,).
        y_prob:  Predicted probabilities    (N, C).

    Returns:
        Dictionary of metric_name → value.
    """
    metrics = {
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
    return metrics


# ── Confusion Matrix Plot ─────────────────────────────────────────────────

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    output_path: str,
) -> None:
    """
    Generate and save an annotated confusion matrix heatmap.

    Uses a normalised (percentage) overlay on top of raw counts for
    better interpretability on imbalanced datasets.
    """
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    # Create annotations: raw count + percentage
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.5,
        linecolor="grey",
        ax=ax,
        cbar_kws={"label": "Count"},
    )
    ax.set_title(
        "BioBERT — Test Set Confusion Matrix",
        fontsize=16, fontweight="bold", pad=20,
    )
    ax.set_xlabel("Predicted Label", fontsize=13)
    ax.set_ylabel("True Label", fontsize=13)
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [PLOT] Confusion matrix saved → {output_path}")


# ── Per-Class Report ──────────────────────────────────────────────────────

def print_per_class_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> str:
    """
    Print and return a detailed per-class classification report.
    """
    report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        zero_division=0,
        digits=4,
    )
    print("\n" + "─" * 70)
    print("  PER-CLASS CLASSIFICATION REPORT")
    print("─" * 70)
    print(report)
    return report


# ── Main Evaluation Entry Point ──────────────────────────────────────────

def run_evaluation(
    model: nn.Module,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device,
    label_encoder,
    output_dir: str,
) -> dict:
    """
    Run the complete evaluation pipeline.

    Called from train.py after training, or standalone via evaluate.py.

    Args:
        model:          Trained BioBERTClassifier (already on device).
        test_loader:    DataLoader for the test set.
        device:         torch.device.
        label_encoder:  Fitted sklearn LabelEncoder.
        output_dir:     Directory to save metrics JSON and confusion matrix PNG.

    Returns:
        dict of all computed metrics.
    """
    class_names = label_encoder.classes_.astype(str).tolist()

    # Get predictions
    print("  [EVAL] Running inference on test set...")
    y_pred, y_prob, y_true = get_predictions(model, test_loader, device)

    # Compute metrics
    metrics = compute_all_metrics(y_true, y_pred, y_prob)

    # Print summary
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
    report = print_per_class_report(y_true, y_pred, class_names)
    metrics["classification_report"] = report

    # Confusion matrix plot
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plot_confusion_matrix(y_true, y_pred, class_names, cm_path)

    # Save metrics JSON
    metrics_path = os.path.join(output_dir, "metrics.json")
    save_metrics(metrics, metrics_path)

    return metrics


# ── Standalone Execution ──────────────────────────────────────────────────

def main():
    """
    Run evaluation standalone (without re-training).

    Loads the best saved model, test encodings, and test labels from
    the outputs directory.
    """
    parser = argparse.ArgumentParser(description="Evaluate saved BioBERT model on test set")
    parser.add_argument("--output-dir", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"),
                        help="Directory containing saved model & test data")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    from utils import set_seed, get_device
    from dataset import MutationDataset
    from model import BioBERTClassifier

    set_seed(42)
    device = get_device()

    print("\n" + "=" * 70)
    print("  STANDALONE EVALUATION — BioBERT Mutation Classifier")
    print("=" * 70)

    # Load artifacts
    print("\n  Loading saved artifacts...")

    model = BioBERTClassifier(num_classes=9).to(device)
    model_path = os.path.join(args.output_dir, "best_model.pt")
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    print(f"  [LOAD] Model weights ← {model_path}")

    label_encoder = joblib.load(os.path.join(args.output_dir, "label_encoder.pkl"))
    print(f"  [LOAD] Label encoder ← {args.output_dir}")

    test_enc = torch.load(os.path.join(args.output_dir, "test_encodings.pt"),
                          map_location="cpu", weights_only=True)
    y_test = np.load(os.path.join(args.output_dir, "y_test.npy"))
    print(f"  [LOAD] Test data: {len(y_test)} samples")

    test_dataset = MutationDataset(test_enc, y_test)
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False,
    )

    # Run evaluation
    metrics = run_evaluation(
        model=model,
        test_loader=test_loader,
        device=device,
        label_encoder=label_encoder,
        output_dir=args.output_dir,
    )

    print("\n" + "=" * 70)
    print("  EVALUATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()

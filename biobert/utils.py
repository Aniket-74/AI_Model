"""
==============================================================================
  BioBERT Fine-Tuning Pipeline — Utilities
==============================================================================
  Shared helpers: reproducibility, device selection, class-weight
  computation, early stopping, and metric persistence.
==============================================================================
"""

import os
import json
import random
import numpy as np
import torch


# ── Reproducibility ───────────────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    """
    Fix every source of randomness so results are reproducible.

    Covers:
        • Python stdlib random
        • NumPy
        • PyTorch CPU & CUDA
        • cuDNN (deterministic mode)

    Note:  torch.backends.cudnn.benchmark = False can incur a small
           speed penalty but is essential for exact reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"  [SEED] All random seeds set to {seed}")


# ── Device Selection ──────────────────────────────────────────────────────

def get_device() -> torch.device:
    """
    Auto-detect the best available device and log its details.

    Returns:
        torch.device — 'cuda' if a GPU is available, else 'cpu'.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        gpu_mem = getattr(props, "total_memory", getattr(props, "total_mem", 0)) / (1024 ** 3)
        print(f"  [DEVICE] Using GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        device = torch.device("cpu")
        print("  [DEVICE] Using CPU (no CUDA GPU detected)")
    return device


# ── Class Weights ─────────────────────────────────────────────────────────

def compute_class_weights(labels: np.ndarray) -> torch.Tensor:
    """
    Compute inverse-frequency class weights to counteract class imbalance.

    Formula per class c:
        w_c = N_total / (n_classes * N_c)

    This is the same weighting used by sklearn's 'balanced' mode and is
    the standard approach in biomedical NLP literature.

    Args:
        labels:  1-D array of integer class labels.

    Returns:
        torch.FloatTensor of shape (n_classes,) with per-class weights.
    """
    classes, counts = np.unique(labels, return_counts=True)
    n_samples = len(labels)
    n_classes = len(classes)

    weights = n_samples / (n_classes * counts)

    print(f"  [CLASS WEIGHTS] {n_classes} classes, distribution:")
    for cls, cnt, w in zip(classes, counts, weights):
        print(f"    Class {cls}: {cnt:>5d} samples  →  weight {w:.4f}")

    return torch.FloatTensor(weights)


# ── Early Stopping ────────────────────────────────────────────────────────

class EarlyStopping:
    """
    Patience-based early stopping that monitors validation F1-score.

    Usage:
        es = EarlyStopping(patience=3, min_delta=0.001)
        for epoch in range(max_epochs):
            val_f1 = validate(...)
            if es(val_f1):
                break
    """

    def __init__(self, patience: int = 3, min_delta: float = 0.001):
        """
        Args:
            patience:   Number of epochs with no improvement before stopping.
            min_delta:  Minimum improvement to qualify as an improvement.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = -float("inf")
        self.counter = 0
        self.best_epoch = 0

    def __call__(self, score: float, epoch: int) -> bool:
        """
        Args:
            score:  Current epoch's validation F1-score.
            epoch:  Current epoch number (for logging).

        Returns:
            True if training should stop, False otherwise.
        """
        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.counter = 0
            self.best_epoch = epoch
            return False
        else:
            self.counter += 1
            print(
                f"  [EARLY STOP] No improvement for {self.counter}/{self.patience} "
                f"epochs (best F1={self.best_score:.4f} at epoch {self.best_epoch})"
            )
            return self.counter >= self.patience


# ── Metric Persistence ────────────────────────────────────────────────────

def save_metrics(metrics: dict, path: str) -> None:
    """
    Serialize an evaluation metrics dict to a JSON file.

    Args:
        metrics:  Dictionary of metric_name → value.
        path:     Output file path (will be overwritten if exists).
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=4, default=str)
    print(f"  [SAVE] Metrics written to {path}")

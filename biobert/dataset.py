"""
==============================================================================
  BioBERT Fine-Tuning Pipeline — Dataset & Tokenisation
==============================================================================
  Handles:
    • Loading cleaned CSV data
    • Stratified 60/20/20 train-val-test split
    • Token-level head + tail truncation for long clinical texts
    • PyTorch Dataset & DataLoader creation
==============================================================================
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

# ── Constants ─────────────────────────────────────────────────────────────

MODEL_NAME = "dmis-lab/biobert-base-cased-v1.1"
MAX_LEN = 512          # BERT's absolute maximum
HEAD_TOKENS = 255      # first N content tokens
TAIL_TOKENS = 255      # last  N content tokens
# [CLS] + 255 head + 255 tail + [SEP] = 512 tokens exactly


# ── PyTorch Dataset ───────────────────────────────────────────────────────

class MutationDataset(Dataset):
    """
    A map-style PyTorch Dataset that wraps tokenised encodings and labels.

    This class stores pre-computed tensors and simply indexes into them,
    which is the most efficient pattern for moderate-sized datasets that
    fit in RAM.
    """

    def __init__(self, encodings: dict, labels: np.ndarray):
        """
        Args:
            encodings:  dict with keys 'input_ids', 'attention_mask',
                        'token_type_ids' — each a torch.Tensor of
                        shape (N, MAX_LEN).
            labels:     1-D integer array of class labels, length N.
        """
        self.encodings = encodings
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids":      self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "token_type_ids": self.encodings["token_type_ids"][idx],
            "labels":         self.labels[idx],
        }


# ── Head + Tail Tokenisation ─────────────────────────────────────────────

def head_tail_tokenize(
    texts: list[str],
    tokenizer: AutoTokenizer,
    max_len: int = MAX_LEN,
    head_len: int = HEAD_TOKENS,
    tail_len: int = TAIL_TOKENS,
) -> dict:
    """
    Tokenise a list of texts using a head + tail truncation strategy.

    For clinical / biomedical documents that often exceed 512 tokens, a
    simple 'truncation=True' discards the tail of the document — which
    frequently contains critical diagnostic conclusions.

    Strategy:
        1. Tokenise each text WITHOUT truncation to get ALL token IDs.
        2. If token count ≤ (max_len − 2):
               → pad / keep as-is (standard behaviour).
        3. If token count > (max_len − 2):
               → concatenate [CLS] + first `head_len` + last `tail_len` + [SEP].
        4. Build attention_mask (1 for real tokens, 0 for padding).
        5. Build token_type_ids (all zeros — single-segment input).

    Args:
        texts:      List of raw text strings.
        tokenizer:  HuggingFace tokenizer (must support .encode()).
        max_len:    Maximum sequence length (default 512).
        head_len:   Number of tokens to keep from the beginning.
        tail_len:   Number of tokens to keep from the end.

    Returns:
        dict with 'input_ids', 'attention_mask', 'token_type_ids',
        each a torch.LongTensor of shape (N, max_len).

    Common mistakes avoided:
        • NOT using tokenizer(..., truncation=True) — that silently drops
          the tail, losing diagnostic conclusions.
        • NOT accounting for [CLS] and [SEP] in the budget.
        • Forgetting to set attention_mask to 0 for padding tokens.
    """
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id

    all_input_ids = []
    all_attention_masks = []
    all_token_type_ids = []

    content_budget = max_len - 2  # space for [CLS] and [SEP]

    for text in texts:
        # Tokenize without special tokens — raw content IDs only
        token_ids = tokenizer.encode(text, add_special_tokens=False)

        if len(token_ids) <= content_budget:
            # Short text: use all tokens, pad to max_len
            truncated = token_ids
        else:
            # Long text: head + tail truncation
            head = token_ids[:head_len]
            tail = token_ids[-tail_len:]
            truncated = head + tail

        # Build the final sequence: [CLS] + content + [SEP]
        input_ids = [cls_id] + truncated + [sep_id]

        # Pad to max_len
        pad_len = max_len - len(input_ids)
        attention_mask = [1] * len(input_ids) + [0] * pad_len
        token_type_ids = [0] * max_len
        input_ids = input_ids + [pad_id] * pad_len

        all_input_ids.append(input_ids)
        all_attention_masks.append(attention_mask)
        all_token_type_ids.append(token_type_ids)

    return {
        "input_ids":      torch.tensor(all_input_ids,      dtype=torch.long),
        "attention_mask": torch.tensor(all_attention_masks, dtype=torch.long),
        "token_type_ids": torch.tensor(all_token_type_ids,  dtype=torch.long),
    }


# ── Data Loading & Splitting ─────────────────────────────────────────────

def load_and_split_data(
    data_path: str,
    test_size: float = 0.20,
    val_size: float = 0.25,   # 0.25 of the remaining 80% = 20% of total
    seed: int = 42,
) -> tuple:
    """
    Load the cleaned CSV and create a stratified 60/20/20 split.

    Two-stage splitting:
        Stage 1:  80% train+val  /  20% test
        Stage 2:  75% train  /  25% val  (of the 80%)  →  60% / 20% overall

    Args:
        data_path:  Path to 'clean_train.csv'.
        test_size:  Fraction reserved for test (default 0.20).
        val_size:   Fraction of (train+val) reserved for val (default 0.25).
        seed:       Random state for reproducibility.

    Returns:
        (train_texts, val_texts, test_texts,
         train_labels, val_labels, test_labels)
    """
    print(f"  [DATA] Loading {data_path}")
    df = pd.read_csv(data_path)

    # Use the preprocessed 'model_text' column and encoded 'label' column
    texts = df["model_text"].fillna("").astype(str).values
    labels = df["label"].values

    print(f"  [DATA] Total samples: {len(texts)}, Classes: {len(np.unique(labels))}")

    # Stage 1: split off test set (20%)
    X_temp, X_test, y_temp, y_test = train_test_split(
        texts, labels,
        test_size=test_size,
        random_state=seed,
        stratify=labels,
    )

    # Stage 2: split remaining 80% into train (60%) and val (20%)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_size,    # 25% of 80% = 20% of total
        random_state=seed,
        stratify=y_temp,
    )

    print(f"  [DATA] Split sizes →  train: {len(X_train)}  val: {len(X_val)}  test: {len(X_test)}")
    print(f"  [DATA] Split ratios → train: {len(X_train)/len(texts):.1%}  "
          f"val: {len(X_val)/len(texts):.1%}  test: {len(X_test)/len(texts):.1%}")

    return X_train, X_val, X_test, y_train, y_val, y_test


# ── DataLoader Factory ────────────────────────────────────────────────────

def create_data_loaders(
    train_dataset: MutationDataset,
    val_dataset: MutationDataset,
    test_dataset: MutationDataset,
    batch_size: int = 16,
) -> tuple:
    """
    Wrap datasets in DataLoaders with appropriate settings.

    - Training:   shuffle=True  (essential for SGD convergence)
    - Val / Test: shuffle=False (required for reproducible evaluation)

    Args:
        train_dataset, val_dataset, test_dataset:  MutationDataset instances.
        batch_size:  Mini-batch size (16 is GPU-safe for BERT on most cards).

    Returns:
        (train_loader, val_loader, test_loader)
    """
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  drop_last=False)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, drop_last=False)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, drop_last=False)

    print(f"  [LOADER] Batch size: {batch_size}")
    print(f"  [LOADER] Train batches: {len(train_loader)}  "
          f"Val batches: {len(val_loader)}  Test batches: {len(test_loader)}")

    return train_loader, val_loader, test_loader

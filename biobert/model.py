"""
==============================================================================
  BioBERT Fine-Tuning Pipeline — Model Definition
==============================================================================
  BioBERTClassifier:  Wraps the pre-trained BioBERT encoder with a task-
  specific dropout + linear classification head for 9-class mutation
  classification.
==============================================================================
"""

import torch
import torch.nn as nn
from transformers import AutoModel


# ── Model Constants ───────────────────────────────────────────────────────

MODEL_NAME = "dmis-lab/biobert-base-cased-v1.1"
HIDDEN_SIZE = 768       # BioBERT base hidden dimension
DROPOUT_RATE = 0.3      # Higher than default 0.1 to mitigate overfitting
                        # on small biomedical datasets (~3k samples)


class BioBERTClassifier(nn.Module):
    """
    BioBERT-based classifier for multi-class gene mutation classification.

    Architecture:
        Input  →  BioBERT Encoder  →  [CLS] pooled output (768-d)
               →  Dropout (0.3)
               →  Linear (768 → num_classes)
               →  Raw logits (loss function applies softmax internally)

    Design decisions:
        1. We extract the [CLS] token's hidden state as the sequence
           representation.  This is standard for BERT-family classification
           and works well for BioBERT.

        2. Dropout (0.3) is applied BEFORE the classification head.
           A rate of 0.3 (vs BERT's default 0.1) is justified because the
           MSKCC dataset is small (~3.3k samples) and class-imbalanced,
           making overfitting a serious risk.

        3. The forward pass returns RAW LOGITS (not softmax).
           CrossEntropyLoss expects logits and applies log-softmax internally,
           which is numerically more stable than manual softmax → log.

    Common mistakes avoided:
        • Do NOT apply softmax before CrossEntropyLoss — it doubles the
          softmax and degrades training.
        • Do NOT freeze all BERT layers and only train the head — fine-tuning
          the full model yields significantly better performance on
          domain-specific tasks.
    """

    def __init__(self, num_classes: int = 9, dropout: float = DROPOUT_RATE):
        """
        Args:
            num_classes:  Number of target classes (9 for MSKCC).
            dropout:      Dropout probability before the classification head.
        """
        super().__init__()

        self.bert = AutoModel.from_pretrained(MODEL_NAME)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(HIDDEN_SIZE, num_classes)

        print(f"  [MODEL] Loaded '{MODEL_NAME}'")
        print(f"  [MODEL] Classifier head: {HIDDEN_SIZE} → {num_classes}")
        print(f"  [MODEL] Dropout: {dropout}")

        # Log parameter counts
        total_params = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"  [MODEL] Total parameters:     {total_params:>12,}")
        print(f"  [MODEL] Trainable parameters: {trainable:>12,}")

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Forward pass: BioBERT → [CLS] → dropout → linear → logits.

        Args:
            input_ids:       (batch, seq_len)  Token IDs.
            attention_mask:  (batch, seq_len)  1 = real token, 0 = padding.
            token_type_ids:  (batch, seq_len)  Segment IDs (all zeros).

        Returns:
            logits:  (batch, num_classes)  Raw un-normalised scores.
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

        # Extract the [CLS] token's hidden state (first token)
        cls_output = outputs.last_hidden_state[:, 0, :]   # (batch, 768)

        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)               # (batch, num_classes)

        return logits

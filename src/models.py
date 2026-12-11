"""Architectures 1 and 2: the same Transformer encoder, randomly initialized or pretrained.

Both use Hugging Face's `AutoModelForMultipleChoice`:
    input (B, 2, L) -> flattened to (2B, L) -> encoder -> pooled first token (<s>/[CLS])
    -> dropout -> Linear(hidden, 1) = one plausibility score per candidate -> (B, 2) logits.
The SAME encoder and scorer are applied to both candidates (as the shared scorer in
project 1), trained with CrossEntropyLoss over the two scores; prediction = argmax.

init="pretrained": weights from the checkpoint (e.g. roberta-base); the scoring head is new.
init="scratch":    AutoConfig of the SAME checkpoint (identical layers, hidden size, heads,
                   FFN size, vocabulary, dropout), but all weights randomly initialized.
"""

from __future__ import annotations

import lightning as L
import torch
import torch.nn as nn
from torchmetrics import Accuracy
from transformers import AutoConfig, AutoModelForMultipleChoice


def build_encoder(model_name: str, init: str, dropout: float | None = None) -> nn.Module:
    """Create the multiple-choice model. `dropout` overrides hidden + attention dropout."""
    overrides = {}
    if dropout is not None:
        overrides = {"hidden_dropout_prob": dropout, "attention_probs_dropout_prob": dropout}
    if init == "pretrained":
        return AutoModelForMultipleChoice.from_pretrained(model_name, **overrides)
    if init == "scratch":
        config = AutoConfig.from_pretrained(model_name, **overrides)
        return AutoModelForMultipleChoice.from_config(config)
    raise ValueError(f"Unknown init {init!r}; choose 'pretrained' or 'scratch'")


class ARTTransformer(L.LightningModule):
    """Training logic shared by both architectures.

    Args:
        model_name: Hugging Face checkpoint whose config (and for init="pretrained" weights) is used.
        init: "pretrained" or "scratch".
        lr: peak learning rate of AdamW.
        weight_decay: decoupled weight decay (not applied to biases and LayerNorm weights).
        warmup_ratio: share of the planned training steps with linear warmup; then linear decay to 0.
        dropout: None keeps the checkpoint's default (0.1).
        encoder: optional pre-built model (used by the unit tests with a tiny config).
        **kwargs: extra hyperparameters (seed, wandb_run_id, ...) stored in the checkpoint.
    """

    def __init__(self, model_name: str = "FacebookAI/roberta-base", init: str = "pretrained",
                 lr: float = 1e-5, weight_decay: float = 0.01, warmup_ratio: float = 0.1,
                 dropout: float | None = None, encoder: nn.Module | None = None, **kwargs) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["encoder"])
        self.model = encoder if encoder is not None else build_encoder(model_name, init, dropout)
        self.loss_fn = nn.CrossEntropyLoss()
        # task="multiclass" = micro accuracy (fraction correct); MulticlassAccuracy defaults to macro.
        self.train_acc = Accuracy(task="multiclass", num_classes=2)
        self.val_acc = Accuracy(task="multiclass", num_classes=2)
        self.test_acc = Accuracy(task="multiclass", num_classes=2)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        out = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        return out.logits                                    # (B, 2), raw scores (no softmax)

    def _shared_step(self, batch):
        logits = self(batch)
        loss = self.loss_fn(logits, batch["labels"])         # applies log-softmax itself
        return loss, logits.argmax(dim=-1), batch["labels"]

    def training_step(self, batch, batch_idx):
        loss, preds, labels = self._shared_step(batch)
        self.train_acc(preds, labels)
        bs = labels.size(0)
        self.log("train_loss", loss, on_step=True, on_epoch=True, batch_size=bs)
        self.log("train_acc", self.train_acc, on_step=True, on_epoch=True, batch_size=bs)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, preds, labels = self._shared_step(batch)
        self.val_acc(preds, labels)
        bs = labels.size(0)
        self.log("val_loss", loss, on_epoch=True, prog_bar=True, batch_size=bs)
        self.log("val_acc", self.val_acc, on_epoch=True, prog_bar=True, batch_size=bs)

    def test_step(self, batch, batch_idx):
        loss, preds, labels = self._shared_step(batch)
        self.test_acc(preds, labels)
        bs = labels.size(0)
        self.log("test_loss", loss, on_epoch=True, batch_size=bs)
        self.log("test_acc", self.test_acc, on_epoch=True, batch_size=bs)

    def configure_optimizers(self):
        # Standard Transformer practice: no weight decay on biases and LayerNorm weights.
        decay, no_decay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (no_decay if p.ndim == 1 or name.endswith(".bias") else decay).append(p)
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": self.hparams.weight_decay},
             {"params": no_decay, "weight_decay": 0.0}], lr=self.hparams.lr)
        # One cycle: linear warmup, then linear decay to 0 over the PLANNED steps (max_epochs).
        # Warmup matters especially for the randomly initialized post-LN Transformer, which
        # diverges with a large learning rate at the start.
        total = max(1, int(self.trainer.estimated_stepping_batches))
        warmup = max(1, int(self.hparams.warmup_ratio * total))

        def factor(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            return max(0.0, (total - step) / max(1, total - warmup))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

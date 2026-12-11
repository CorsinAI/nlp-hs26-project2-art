"""Architectures 1 and 2: the same Transformer encoder, randomly initialized or pretrained.

    input (B, 2, L) -> reshape to (2B, L) -> encoder -> vector of the first token <s>
    (RoBERTa's [CLS]) -> dropout -> Linear(hidden, 1) = one score per candidate
    -> reshape to (B, 2) logits.
The SAME encoder and scorer are applied to both candidates (as the shared scorer in
project 1), trained with CrossEntropyLoss over the two scores; prediction = argmax.

init="pretrained": weights from the checkpoint (e.g. roberta-base); the scorer is new.
init="scratch":    AutoConfig of the SAME checkpoint (identical layers, hidden size, heads,
                   FFN size, vocabulary, dropout), but all weights randomly initialized.
"""

from __future__ import annotations

import lightning as L
import torch
import torch.nn as nn
from torchmetrics import Accuracy
from transformers import AutoConfig, AutoModel, get_linear_schedule_with_warmup


def build_encoder(model_name: str, init: str, dropout: float | None = None) -> nn.Module:
    """The Transformer encoder (without any task head).

    pretrained: the pretrained weights of `model_name`.
    scratch:    the same config (layers, hidden size, heads, vocabulary), random weights.
    `dropout` (optional) overrides the hidden and attention dropout of the config.
    """
    config = AutoConfig.from_pretrained(model_name)
    if dropout is not None:
        config.hidden_dropout_prob = dropout
        config.attention_probs_dropout_prob = dropout
    if init == "pretrained":
        return AutoModel.from_pretrained(model_name, config=config, add_pooling_layer=False)
    if init == "scratch":
        return AutoModel.from_config(config, add_pooling_layer=False)
    raise ValueError(f"Unknown init {init!r}; choose 'pretrained' or 'scratch'")


class ARTTransformer(L.LightningModule):
    """Training logic shared by both architectures.

    Args:
        model_name: Hugging Face checkpoint whose config (and for init="pretrained" weights) is used.
        init: "pretrained" or "scratch".
        lr: peak learning rate of AdamW.
        weight_decay: AdamW (decoupled) weight decay.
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
        self.encoder = encoder if encoder is not None else build_encoder(model_name, init, dropout)
        # Hugging Face returns models in eval mode (dropout off), and Lightning keeps the mode
        # a module has at the start of training. Switch to train mode so dropout is active
        # during training; Lightning still switches to eval mode for validation/test.
        self.encoder.train()
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(self.encoder.config.hidden_dropout_prob)
        self.scorer = nn.Linear(hidden, 1)                    # one plausibility score per candidate
        self.loss_fn = nn.CrossEntropyLoss()
        # task="multiclass" = micro accuracy (fraction correct); MulticlassAccuracy defaults to macro.
        self.train_acc = Accuracy(task="multiclass", num_classes=2)
        self.val_acc = Accuracy(task="multiclass", num_classes=2)
        self.test_acc = Accuracy(task="multiclass", num_classes=2)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        B, C, L = batch["input_ids"].shape                   # C = 2 candidates
        ids = batch["input_ids"].view(B * C, L)              # every candidate is its own sequence
        mask = batch["attention_mask"].view(B * C, L)
        hidden_states = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state  # (2B, L, H)
        first_token = hidden_states[:, 0]                    # <s> vector summarises the sequence (2B, H)
        scores = self.scorer(self.dropout(first_token))      # (2B, 1)
        return scores.view(B, C)                             # (B, 2) logits, no softmax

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
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr,
                                      weight_decay=self.hparams.weight_decay)
        # Learning rate: linear warmup over the first 10% of the planned steps, then linear
        # decay to 0. Warmup matters most for the randomly initialized Transformer.
        total_steps = self.trainer.estimated_stepping_batches
        scheduler = get_linear_schedule_with_warmup(optimizer, int(self.hparams.warmup_ratio * total_steps),
                                                    total_steps)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

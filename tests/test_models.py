"""Model tests with a tiny randomly initialized RoBERTa (no download)."""

import lightning as L
import torch
from torch.utils.data import DataLoader
from transformers import RobertaConfig, RobertaForMultipleChoice

from models import ARTTransformer

VOCAB, B, LEN = 50, 4, 12


def tiny_encoder():
    cfg = RobertaConfig(vocab_size=VOCAB, hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=32, max_position_embeddings=LEN + 4, pad_token_id=1)
    return RobertaForMultipleChoice(cfg)


def batch(n=B):
    ids = torch.randint(3, VOCAB, (n, 2, LEN))
    mask = torch.ones_like(ids)
    ids[0, 1, 8:] = 1
    mask[0, 1, 8:] = 0
    return {"input_ids": ids, "attention_mask": mask, "labels": torch.randint(0, 2, (n,))}


def test_forward_shape():
    model = ARTTransformer(encoder=tiny_encoder())
    assert model(batch()).shape == (B, 2)


def test_scorer_is_shared_and_symmetric():
    """Swapping the two candidates swaps the two logits (same scorer for both)."""
    model = ARTTransformer(encoder=tiny_encoder()).eval()
    b = batch()
    swapped = {k: v.flip(1) if k != "labels" else v for k, v in b.items()}
    with torch.no_grad():
        assert torch.allclose(model(b), model(swapped).flip(1), atol=1e-5)


def test_padding_does_not_change_scores():
    """Extra padding (masked) must not change the logits."""
    model = ARTTransformer(encoder=tiny_encoder()).eval()
    b = batch()
    padded = {k: v for k, v in b.items()}
    padded["input_ids"] = torch.cat([b["input_ids"], torch.ones(B, 2, 3, dtype=torch.long)], dim=-1)
    padded["attention_mask"] = torch.cat([b["attention_mask"], torch.zeros(B, 2, 3, dtype=torch.long)], dim=-1)
    with torch.no_grad():
        assert torch.allclose(model(b), model(padded), atol=1e-5)


def test_training_step_runs():
    data = [{k: v[i] for k, v in batch(8).items()} for i in range(8)]
    loader = DataLoader(data, batch_size=4)
    model = ARTTransformer(encoder=tiny_encoder(), lr=1e-3)
    trainer = L.Trainer(fast_dev_run=True, accelerator="cpu", logger=False, enable_progress_bar=False)
    trainer.fit(model, loader, loader)


def test_no_weight_decay_on_bias_and_layernorm():
    model = ARTTransformer(encoder=tiny_encoder())
    model.trainer = type("T", (), {"estimated_stepping_batches": 10})()  # stub
    opt = model.configure_optimizers()["optimizer"]
    decay, no_decay = opt.param_groups
    assert all(p.ndim > 1 for p in decay["params"]) and no_decay["weight_decay"] == 0.0

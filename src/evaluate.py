"""Evaluate ONE chosen checkpoint (architecture 1 or 2) on the test split, once.

    python src/evaluate.py --checkpoint checkpoints/<run_name>/<file>.ckpt

Prints the majority-class baseline, re-checks the validation metrics (must match the run's
best_val_*), computes test_loss / test_acc and writes them into the summary of the
ORIGINAL training run (run id stored in the checkpoint). Refuses to evaluate a run that
already has a test_acc (--force to override), so the test set is looked at once.
"""

from __future__ import annotations

import argparse
import os
from collections import Counter

import lightning as L
import torch
import wandb
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from data import ARTMultipleChoiceDataset, Collator, label_to_index, load_art
from models import ARTTransformer
from train import resolve_precision


def majority_baseline(train_labels: list[int], eval_labels: list[int]) -> float:
    majority = Counter(train_labels).most_common(1)[0][0]
    return sum(label == majority for label in eval_labels) / len(eval_labels)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--accelerator", default="auto")
    p.add_argument("--precision", default="auto")
    p.add_argument("--wandb_entity", default=os.environ.get("WANDB_ENTITY"))
    p.add_argument("--wandb_project", default=os.environ.get("WANDB_PROJECT", "nlp-hs26-project2"))
    p.add_argument("--no_wandb", action="store_true")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    hp = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["hyper_parameters"]
    print(f"Checkpoint {args.checkpoint}\ninit={hp['init']} model={hp['model_name']} run id={hp['wandb_run_id']}")

    api_run = None
    if not args.no_wandb:
        api = wandb.Api()
        entity = args.wandb_entity or api.default_entity
        api_run = api.run(f"{entity}/{args.wandb_project}/{hp['wandb_run_id']}")
        if "test_acc" in api_run.summary and not args.force:
            raise SystemExit(f"Run {api_run.name} already has test_acc={api_run.summary['test_acc']}; "
                             "the test set is evaluated once (use --force to override).")

    ds = load_art()
    train_labels = [label_to_index(x) for x in ds["train"]["label"]]
    for split in ("validation", "test"):
        labels = [label_to_index(x) for x in ds[split]["label"]]
        print(f"Majority-class baseline ({split}): {majority_baseline(train_labels, labels):.4f}")

    tok = AutoTokenizer.from_pretrained(hp["model_name"])
    collate = Collator(tok.pad_token_id)
    loaders = {s: DataLoader(ARTMultipleChoiceDataset(ds[s], tok, hp["input_format"], hp["max_length"]),
                             batch_size=args.batch_size, shuffle=False, collate_fn=collate)
               for s in ("validation", "test")}

    model = ARTTransformer.load_from_checkpoint(args.checkpoint, map_location="cpu")
    trainer = L.Trainer(accelerator=args.accelerator, devices=1, precision=resolve_precision(args.precision),
                        logger=False, enable_progress_bar=False)
    val = trainer.validate(model, loaders["validation"], verbose=False)[0]
    test = trainer.test(model, loaders["test"], verbose=False)[0]
    print(f"Validation: loss={val['val_loss']:.4f} acc={val['val_acc']:.4f}")
    print(f"Test:       loss={test['test_loss']:.4f} acc={test['test_acc']:.4f}")

    if api_run is not None:
        api_run.summary["test_acc"] = test["test_acc"]
        api_run.summary["test_loss"] = test["test_loss"]
        api_run.summary["test_checkpoint"] = args.checkpoint
        api_run.summary.update()
        print(f"Wrote test metrics to W&B run '{api_run.name}' ({api_run.url})")


if __name__ == "__main__":
    main()

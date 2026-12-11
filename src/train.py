"""Finetune architecture 1 (--init scratch) or 2 (--init pretrained) on ART.

  standalone: python src/train.py --init pretrained --lr 1e-5
  W&B sweep:  python scripts/create_sweep.py configs/sweep_pretrained.yaml, then `wandb agent ...`

The test split is never loaded here; model selection uses val_loss only (src/evaluate.py
evaluates the chosen checkpoint on test exactly once).
"""

from __future__ import annotations

import argparse
import math
import os

import lightning as L
import torch
import wandb
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from data import ARTMultipleChoiceDataset, Collator, INPUT_FORMATS, load_art
from models import ARTTransformer

DEFAULTS = {  # init -> (max_epochs, patience)
    "pretrained": (10, 3),
    "scratch": (20, 4),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", choices=["pretrained", "scratch"], required=True)
    p.add_argument("--model_name", default="FacebookAI/roberta-base")
    p.add_argument("--input_format", choices=INPUT_FORMATS, default="narrative")
    p.add_argument("--max_length", type=int, default=128, help="the longest story is ~60 words; check the BPE lengths with python src/data.py")
    p.add_argument("--dropout", type=float, default=None, help="default: the checkpoint's 0.1")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--batch_size", type=int, default=32, help="examples per batch (= 2x candidates)")
    p.add_argument("--accumulate_grad_batches", type=int, default=1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--max_epochs", type=int, default=None)
    p.add_argument("--patience", type=int, default=None, help="early stopping on val_loss")
    p.add_argument("--precision", default="auto", help="auto: bf16-mixed if the GPU supports it, else 32-true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--subset", type=int, default=None, help="first N train/val examples (smoke tests)")
    p.add_argument("--checkpoint_dir", default="checkpoints")
    p.add_argument("--accelerator", default="auto")
    p.add_argument("--fast_dev_run", action="store_true")
    p.add_argument("--wandb_entity", default=os.environ.get("WANDB_ENTITY"))
    p.add_argument("--wandb_project", default=os.environ.get("WANDB_PROJECT", "nlp-hs26-project2"))
    p.add_argument("--wandb_mode", choices=["online", "offline", "disabled"], default=None)
    p.add_argument("--group_prefix", default="")
    p.add_argument("--tags", nargs="*", default=[])
    args = p.parse_args(argv)
    max_epochs, patience = DEFAULTS[args.init]
    args.max_epochs = args.max_epochs or max_epochs
    args.patience = args.patience or patience
    return args


def resolve_precision(precision: str) -> str:
    """auto: bf16 mixed precision on GPUs that support it (faster, half the memory), else fp32."""
    if precision != "auto":
        return precision
    return "bf16-mixed" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "32-true"


def format_lr(lr: float) -> str:
    """1e-5 -> '1e-5', 10**-4.5 -> '1e-4.5' (exponential grid, see course advice)."""
    exp = math.log10(lr)
    if abs(exp - round(exp)) < 1e-3:
        return f"1e{int(round(exp))}"
    if abs(exp * 2 - round(exp * 2)) < 1e-3:
        return f"1e{exp:.1f}"
    return f"{lr:.1e}"


def short_model(name: str) -> str:
    return name.split("/")[-1]


def group_name(args) -> str:
    """W&B group, e.g. 'pretrained-roberta-base' or 'scratch-roberta-base-pair'."""
    g = f"{args.init}-{short_model(args.model_name)}"
    return g + ("" if args.input_format == "narrative" else f"-{args.input_format}")


def make_run_name(args) -> str:
    """e.g. 'pretrained-roberta-base_lr1e-5_bs32_s42'."""
    name = f"{group_name(args)}_lr{format_lr(args.lr)}_bs{args.batch_size}"
    if args.dropout is not None:
        name += f"_do{args.dropout:g}"
    return name + f"_s{args.seed}"


def make_dataloaders(args, tokenizer, train_split, val_split):
    collate = Collator(tokenizer.pad_token_id)
    train_ds = ARTMultipleChoiceDataset(train_split, tokenizer, args.input_format, args.max_length)
    val_ds = ARTMultipleChoiceDataset(val_split, tokenizer, args.input_format, args.max_length)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
                              num_workers=args.num_workers, persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=2 * args.batch_size, shuffle=False, collate_fn=collate,
                            num_workers=args.num_workers, persistent_workers=args.num_workers > 0)
    return train_loader, val_loader


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    in_sweep = "WANDB_SWEEP_ID" in os.environ
    run = wandb.init(entity=args.wandb_entity, project=args.wandb_project, name=make_run_name(args),
                     group=args.group_prefix + group_name(args),
                     tags=[args.init, short_model(args.model_name), "sweep" if in_sweep else "manual", *args.tags],
                     config=vars(args), mode=args.wandb_mode)
    if in_sweep:  # make sure the values chosen by the sweep are the ones we use
        for key in vars(args):
            if key in run.config:
                setattr(args, key, run.config[key])
        run.name = make_run_name(args)
    run_name = make_run_name(args)
    run.define_metric("val_loss", summary="min")
    run.define_metric("val_acc", summary="max")
    print(f"Run: {run_name} (id {run.id})\n{vars(args)}")

    L.seed_everything(args.seed, workers=True)

    ds = load_art()
    train_split, val_split = ds["train"], ds["validation"]       # test deliberately unused
    if args.subset:
        train_split = train_split.select(range(min(args.subset, len(train_split))))
        val_split = val_split.select(range(min(args.subset, len(val_split))))
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_loader, val_loader = make_dataloaders(args, tokenizer, train_split, val_split)

    model = ARTTransformer(**vars(args), wandb_run_id=run.id)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    precision = resolve_precision(args.precision)
    run.config.update({"run_name": run_name, "trainable_params": n_params, "n_train": len(train_split),
                       "n_val": len(val_split), "precision_used": precision,
                       "num_layers": model.encoder.config.num_hidden_layers,
                       "hidden_size": model.encoder.config.hidden_size,
                       "num_heads": model.encoder.config.num_attention_heads}, allow_val_change=True)
    print(f"Trainable parameters: {n_params:,} | precision {precision}")

    logger = WandbLogger(experiment=run, log_model=False)
    # Weights only (~0.5 GB for roberta-base): enough to evaluate; we never resume runs.
    checkpoint_cb = ModelCheckpoint(dirpath=os.path.join(args.checkpoint_dir, run_name),
                                    filename=run.id + "-{epoch:02d}-{val_loss:.4f}",
                                    monitor="val_loss", mode="min", save_top_k=1, save_weights_only=True)
    callbacks = [checkpoint_cb, EarlyStopping(monitor="val_loss", mode="min", patience=args.patience),
                 LearningRateMonitor(logging_interval="step")]
    trainer = L.Trainer(max_epochs=args.max_epochs, accelerator=args.accelerator, devices=1,
                        precision=precision, logger=logger, callbacks=callbacks, log_every_n_steps=20,
                        gradient_clip_val=args.grad_clip, accumulate_grad_batches=args.accumulate_grad_batches,
                        fast_dev_run=args.fast_dev_run, deterministic=False)
    trainer.fit(model, train_loader, val_loader)

    best_path = checkpoint_cb.best_model_path
    if best_path:
        best = ARTTransformer.load_from_checkpoint(best_path, map_location="cpu")
        ev = L.Trainer(accelerator=args.accelerator, devices=1, precision=precision, logger=False,
                       enable_checkpointing=False, enable_progress_bar=False)
        res = ev.validate(best, val_loader, verbose=False)[0]
        run.summary.update({"best_val_loss": res["val_loss"], "best_val_acc": res["val_acc"],
                            "best_epoch": int(torch.load(best_path, map_location="cpu", weights_only=False)["epoch"]),
                            "best_checkpoint": best_path})
        print(f"Best checkpoint {best_path}: val_loss={res['val_loss']:.4f} val_acc={res['val_acc']:.4f}")
    run.finish()


if __name__ == "__main__":
    main()

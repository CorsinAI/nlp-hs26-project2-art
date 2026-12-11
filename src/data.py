"""Data pipeline for Project 2 (Transformers on ART).

1. load the course version of ART from the Hugging Face hub,
2. turn every example into two candidates (one per hypothesis),
3. tokenize them with the subword tokenizer of the Transformer (no other preprocessing),
4. a torch Dataset and a collate function with dynamic padding.

Run `python src/data.py` for a length report of the tokenized candidates.
"""

from __future__ import annotations

from typing import Iterable

import torch
from datasets import DatasetDict, load_dataset
from torch.utils.data import Dataset

DATASET_NAME = "amarfurt/art-nlp-hs26"
TEXT_FIELDS = ("observation_1", "observation_2", "hypothesis_1", "hypothesis_2")
INPUT_FORMATS = ("narrative", "pair")


def load_art() -> DatasetDict:
    """Splits: train (16,801) / validation (1,000) / test (1,532). Labels are 1 or 2."""
    return load_dataset(DATASET_NAME)


def label_to_index(label: int) -> int:
    """Dataset label (1 or 2) -> 0-based index of the correct hypothesis (CrossEntropy target)."""
    if label not in (1, 2):
        raise ValueError(f"Unexpected label {label!r}; expected 1 or 2.")
    return label - 1


def clean(text: str) -> str:
    """Only whitespace normalisation. Subword models get the raw text: no lowercasing,
    stopword/punctuation removal, stemming or lemmatisation (the pretrained model saw
    natural text, and case/punctuation/function words carry information)."""
    return " ".join(text.split())


def candidate_texts(example: dict, hypothesis: str, input_format: str = "narrative") -> tuple[str, str | None]:
    """Text (or text pair) for one candidate (O1, H_i, O2).

    narrative: one sequence "O1 H_i O2" in story order. Plausibility of the hypothesis is
               then plausibility of a coherent short story, which is what a model
               pretrained on continuous text can judge.
    pair:      ("O1 O2", "H_i"): context and candidate as two segments, separated by the
               tokenizer's separator tokens (the format of Bhagavatula et al. 2020). Ablation.
    """
    o1, o2, h = clean(example["observation_1"]), clean(example["observation_2"]), clean(hypothesis)
    if input_format == "narrative":
        return f"{o1} {h} {o2}", None
    if input_format == "pair":
        return f"{o1} {o2}", h
    raise ValueError(f"Unknown input_format {input_format!r}; choose from {INPUT_FORMATS}")


def encode_example(example: dict, tokenizer, input_format: str = "narrative", max_length: int = 128) -> dict:
    """Tokenize both candidates of one example.

    Returns {"input_ids": [ids_cand1, ids_cand2], "label": 0|1} (lists of ints, unpadded).
    Special tokens (<s> ... </s>, or [CLS] ... [SEP]) are added by the tokenizer.
    """
    ids = []
    for key in ("hypothesis_1", "hypothesis_2"):
        a, b = candidate_texts(example, example[key], input_format)
        enc = tokenizer(a, b, truncation=True, max_length=max_length, add_special_tokens=True)
        ids.append(enc["input_ids"])
    return {"input_ids": ids, "label": label_to_index(example["label"])}


class ARTMultipleChoiceDataset(Dataset):
    """Pre-tokenized ART examples: each item has 2 candidate token sequences and a label."""

    def __init__(self, split: Iterable[dict], tokenizer, input_format: str = "narrative",
                 max_length: int = 128) -> None:
        self.items = [encode_example(ex, tokenizer, input_format, max_length) for ex in split]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        return self.items[idx]


class Collator:
    """Dynamic padding: pad every candidate to the longest candidate IN THE BATCH.

    Output: input_ids / attention_mask of shape (B, 2, L), labels (B,).
    attention_mask is 0 on padding, so no token attends to <pad> (the model sets those
    attention scores to -inf internally).
    """

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        max_len = max(len(ids) for item in batch for ids in item["input_ids"])
        input_ids = torch.full((len(batch), 2, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), 2, max_len), dtype=torch.long)
        for i, item in enumerate(batch):
            for j, ids in enumerate(item["input_ids"]):
                input_ids[i, j, : len(ids)] = torch.tensor(ids, dtype=torch.long)
                attention_mask[i, j, : len(ids)] = 1
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def length_report(split: Iterable[dict], tokenizer, input_format: str = "narrative") -> dict[str, float]:
    """Token lengths of the candidates (incl. special tokens), to choose max_length."""
    lengths = sorted(len(ids) for ex in split
                     for ids in encode_example(ex, tokenizer, input_format, max_length=10_000)["input_ids"])
    n = len(lengths)
    return {"n_candidates": n, "mean": sum(lengths) / n, "p95": lengths[int(0.95 * (n - 1))],
            "p99": lengths[int(0.99 * (n - 1))], "max": lengths[-1]}


def main() -> None:
    from transformers import AutoTokenizer

    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default="FacebookAI/roberta-base")
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model_name)
    ds = load_art()
    for name, split in ds.items():
        labels = [label_to_index(x) for x in split["label"]]
        print(f"{name}: {len(split)} examples, label 2 share {sum(labels) / len(labels):.1%}")
    for fmt in INPUT_FORMATS:
        for name in ("train", "validation", "test"):
            print(fmt, name, length_report(ds[name], tok, fmt))


if __name__ == "__main__":
    main()

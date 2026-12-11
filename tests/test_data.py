"""Tests for src/data.py with a fake tokenizer (offline, fast)."""

import pytest
import torch

from data import Collator, ARTMultipleChoiceDataset, candidate_texts, clean, encode_example, label_to_index

EX = {"observation_1": "The dog was  hungry.", "observation_2": "The dog slept well.",
      "hypothesis_1": "The dog didn't eat.", "hypothesis_2": "The dog ate dinner!", "label": 2}


class FakeTokenizer:
    """Word-level: <s>=0, </s>=2, pad=1; pairs as <s> A </s></s> B </s> (RoBERTa style)."""
    pad_token_id = 1

    def __init__(self):
        self.vocab = {}

    def _ids(self, text):
        return [self.vocab.setdefault(w, len(self.vocab) + 3) for w in text.split()]

    def __call__(self, a, b=None, truncation=True, max_length=128, add_special_tokens=True):
        ids = [0] + self._ids(a) + [2]
        if b is not None:
            ids += [2] + self._ids(b) + [2]
        if truncation:
            ids = ids[:max_length]
        return {"input_ids": ids}


def test_label_to_index():
    assert label_to_index(1) == 0 and label_to_index(2) == 1
    with pytest.raises(ValueError):
        label_to_index(0)


def test_clean_keeps_case_and_punctuation():
    assert clean("  The Dog  didn't!\n") == "The Dog didn't!"


def test_candidate_formats():
    assert candidate_texts(EX, EX["hypothesis_1"], "narrative") == (
        "The dog was hungry. The dog didn't eat. The dog slept well.", None)
    assert candidate_texts(EX, EX["hypothesis_2"], "pair") == (
        "The dog was hungry. The dog slept well.", "The dog ate dinner!")
    with pytest.raises(ValueError):
        candidate_texts(EX, EX["hypothesis_1"], "other")


def test_encode_example_two_candidates_and_label():
    enc = encode_example(EX, FakeTokenizer(), "narrative")
    assert len(enc["input_ids"]) == 2 and enc["label"] == 1
    assert enc["input_ids"][0][0] == 0 and enc["input_ids"][0][-1] == 2
    # candidates differ only in the hypothesis
    assert enc["input_ids"][0] != enc["input_ids"][1]


def test_collator_dynamic_padding_and_mask():
    tok = FakeTokenizer()
    ds = ARTMultipleChoiceDataset([EX, {**EX, "hypothesis_1": "x", "label": 1}], tok)
    batch = Collator(tok.pad_token_id)([ds[0], ds[1]])
    B, C, L = batch["input_ids"].shape
    assert (B, C) == (2, 2)
    assert L == max(len(ids) for item in (ds[0], ds[1]) for ids in item["input_ids"])
    # mask is 1 exactly on non-pad positions
    assert torch.equal(batch["attention_mask"].bool(), batch["input_ids"] != tok.pad_token_id)
    assert batch["labels"].tolist() == [1, 0]

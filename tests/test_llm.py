"""Tests for the LLM prompting logic (no model download)."""

import torch

import llm

EX = {"observation_1": "A", "observation_2": "D", "hypothesis_1": "B1", "hypothesis_2": "C2", "label": 2}


def test_messages_with_demos_and_swap():
    demos = [{**EX, "label": 1}, {**EX, "label": 2}]
    msgs = llm.build_messages(EX, "explained", demos)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert msgs[2]["content"] == "1" and msgs[4]["content"] == "2"
    swapped = llm.build_messages(EX, "basic", [], swap=True)[-1]["content"]
    assert "Hypothesis 1: C2" in swapped and "Hypothesis 2: B1" in swapped


def test_demos_are_label_balanced():
    train = [{**EX, "label": 1}] * 5 + [{**EX, "label": 2}] * 5
    demos = llm.pick_demonstrations(train, 4)
    assert [d["label"] for d in demos] == [1, 2, 1, 2]


def test_debias_cancels_constant_position_bias(monkeypatch):
    """A model that always prefers answer '1' gets 50% acc; with swap-averaging its
    probabilities become 0.5/0.5 for every example (bias removed)."""
    split = [{**EX, "label": 1}, {**EX, "label": 2}]
    monkeypatch.setattr(llm, "render", lambda tok, msgs: "prompt")
    monkeypatch.setattr(llm, "score_prompts",
                        lambda m, t, prompts, bs: torch.log(torch.tensor([[0.8, 0.2]] * len(prompts))))
    res = llm.evaluate_variant(None, None, split, [], "basic", debias=False, batch_size=2)
    assert res["acc"] == 0.5 and res["frac_pred_h1"] == 1.0
    res = llm.evaluate_variant(None, None, split, [], "basic", debias=True, batch_size=2)
    assert torch.allclose(res["probs"], torch.full((2, 2), 0.5))

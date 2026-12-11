"""Architecture 3: a prompted LLM (8B+ parameters), no training.

Scoring instead of free generation: the prompt ends where the answer starts, and we read
the next-token logits of the two answer tokens "1" and "2". softmax over these two
logits = the model's probability for each hypothesis. Benefits:
  * no output parsing, no invalid answers (cf. the MMLU output-format problem),
  * a probability per example, so we can report a loss (cross-entropy) like for the
    finetuned models, not only accuracy,
  * one forward pass per example (fast, deterministic).

Prompt-engineering dimensions (each combination is one W&B run on the validation set):
  --prompt basic|explained   bare question vs. task explanation (story with a gap)
  --k_shot 0|4|...           few-shot demonstrations from the TRAIN split (label-balanced)
  --debias                   also score the example with H1/H2 swapped and average,
                             which cancels a preference for answering "1" (position bias)

Usage:
  python src/llm.py --grid                          # all prompt variants on validation
  python src/llm.py --prompt explained --k_shot 4 --debias --split test --final   # once
"""

from __future__ import annotations

import argparse
import itertools
import os
import random

import torch
import wandb
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import clean, label_to_index, load_art

SYSTEM_BASIC = "You are a careful assistant. Answer with a single digit."
SYSTEM_EXPLAINED = (
    "You solve abductive commonsense reasoning tasks. A short five-sentence story is given with its "
    "first sentence (Observation 1) and its last sentence (Observation 2); the middle of the story is "
    "missing. Two hypotheses describe what might have happened in between. Choose the hypothesis that "
    "makes the most plausible, coherent story: it must follow naturally from Observation 1 AND explain "
    "why Observation 2 happens. The two hypotheses often differ in only a few words, so read them "
    "closely. Answer with a single digit: 1 or 2."
)


def format_question(o1: str, o2: str, h1: str, h2: str, prompt: str) -> str:
    o1, o2, h1, h2 = map(clean, (o1, o2, h1, h2))
    if prompt == "basic":
        return (f"Observation 1: {o1}\nObservation 2: {o2}\nHypothesis 1: {h1}\nHypothesis 2: {h2}\n"
                "Which hypothesis is more plausible? Answer with 1 or 2.")
    if prompt == "explained":
        # Story order: beginning, the two candidate middles, end.
        return (f"Beginning (Observation 1): {o1}\n"
                f"Hypothesis 1: {h1}\nHypothesis 2: {h2}\n"
                f"Ending (Observation 2): {o2}\n"
                "Which hypothesis best explains how the story gets from the beginning to the ending? "
                "Answer with 1 or 2.")
    raise ValueError(f"Unknown prompt {prompt!r}")


def pick_demonstrations(train_split, k: int, seed: int = 0) -> list[dict]:
    """k train examples, alternating correct answers 1, 2, 1, 2, ... (no label bias)."""
    if k == 0:
        return []
    rng = random.Random(seed)
    by_label = {1: [], 2: []}
    for ex in train_split:
        by_label[ex["label"]].append(ex)
    demos = []
    for i in range(k):
        demos.append(rng.choice(by_label[1 if i % 2 == 0 else 2]))
    return demos


def build_messages(example: dict, prompt: str, demos: list[dict], swap: bool = False) -> list[dict]:
    """Chat messages; demonstrations are earlier user/assistant turns."""
    system = SYSTEM_BASIC if prompt == "basic" else SYSTEM_EXPLAINED
    msgs = [{"role": "system", "content": system}]
    for d in demos:
        msgs.append({"role": "user", "content": format_question(
            d["observation_1"], d["observation_2"], d["hypothesis_1"], d["hypothesis_2"], prompt)})
        msgs.append({"role": "assistant", "content": str(d["label"])})
    h1, h2 = example["hypothesis_1"], example["hypothesis_2"]
    if swap:
        h1, h2 = h2, h1
    msgs.append({"role": "user", "content": format_question(
        example["observation_1"], example["observation_2"], h1, h2, prompt)})
    return msgs


def render(tokenizer, messages: list[dict]) -> str:
    """Chat template with the assistant turn opened, so the next token is the answer.
    enable_thinking=False switches off Qwen3's reasoning mode (ignored by other templates)."""
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def answer_token_ids(tokenizer) -> tuple[int, int]:
    ids = []
    for ans in ("1", "2"):
        tok = tokenizer.encode(ans, add_special_tokens=False)
        if len(tok) != 1:
            raise ValueError(f"Answer {ans!r} is not a single token for this tokenizer: {tok}")
        ids.append(tok[0])
    return ids[0], ids[1]


@torch.no_grad()
def score_prompts(model, tokenizer, prompts: list[str], batch_size: int) -> torch.Tensor:
    """Returns (N, 2) log-probabilities over the answers ("1", "2") for each prompt."""
    id1, id2 = answer_token_ids(tokenizer)
    out = []
    for i in range(0, len(prompts), batch_size):
        enc = tokenizer(prompts[i:i + batch_size], return_tensors="pt", padding=True,
                        add_special_tokens=False).to(model.device)
        # Left padding: position -1 is the last real token for every row.
        logits = model(**enc, logits_to_keep=1).logits[:, -1, :]
        two = logits[:, [id1, id2]].float()
        out.append(torch.log_softmax(two, dim=-1).cpu())
        print(f"\r  scored {min(i + batch_size, len(prompts))}/{len(prompts)}", end="", flush=True)
    print()
    return torch.cat(out)


def evaluate_variant(model, tokenizer, split, demos, prompt: str, debias: bool, batch_size: int) -> dict:
    labels = torch.tensor([label_to_index(ex["label"]) for ex in split])
    logp = score_prompts(model, tokenizer, [render(tokenizer, build_messages(ex, prompt, demos)) for ex in split],
                         batch_size)
    probs = logp.exp()                                         # (N, 2): p(H1), p(H2)
    if debias:
        logp_sw = score_prompts(model, tokenizer,
                                [render(tokenizer, build_messages(ex, prompt, demos, swap=True)) for ex in split],
                                batch_size)
        probs = 0.5 * (probs + logp_sw.exp().flip(-1))         # swapped answer "1" = original H2
    preds = probs.argmax(-1)
    p_correct = probs.gather(1, labels[:, None]).squeeze(1).clamp_min(1e-12)
    return {
        "acc": (preds == labels).float().mean().item(),
        "loss": (-p_correct.log()).mean().item(),
        "frac_pred_h1": (preds == 0).float().mean().item(),    # 0.5 = no position bias (labels ~balanced)
        "frac_label_h1": (labels == 0).float().mean().item(),
        "probs": probs, "preds": preds, "labels": labels,
    }


def load_model(name: str, load_in_4bit: bool):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = {"device_map": "auto", "dtype": torch.bfloat16}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    model.eval()
    return model, tok


def run_variant(args, model, tok, ds, prompt: str, k: int, debias: bool) -> None:
    split = ds[args.split]
    if args.subset:
        split = split.select(range(min(args.subset, len(split))))
    demos = pick_demonstrations(ds["train"], k, seed=args.demo_seed)
    short = args.model_name.split("/")[-1]
    name = f"llm-{short}_{prompt}_k{k}" + ("_debias" if debias else "") + f"_{args.split}"
    run = wandb.init(entity=args.wandb_entity, project=args.wandb_project, name=name,
                     group=f"llm-{short}" + ("-test" if args.split == "test" else ""),
                     tags=["llm", short, args.split, prompt, f"k{k}"] + (["debias"] if debias else []),
                     config={**vars(args), "prompt": prompt, "k_shot": k, "debias": debias,
                             "n_eval": len(split), "load_in_4bit": args.load_in_4bit},
                     mode=args.wandb_mode, reinit="finish_previous")
    example_prompt = render(tok, build_messages(split[0], prompt, demos))
    print(f"\n=== {name} ===\nExample prompt:\n{example_prompt}")
    res = evaluate_variant(model, tok, split, demos, prompt, debias, args.batch_size)
    prefix = "val" if args.split == "validation" else "test"
    metrics = {f"{prefix}_acc": res["acc"], f"{prefix}_loss": res["loss"],
               f"{prefix}_frac_pred_h1": res["frac_pred_h1"], "n_prompt_tokens_example": len(tok(example_prompt).input_ids)}
    run.log(metrics)
    run.summary.update(metrics)
    # Per-example predictions for error analysis (W&B table).
    table = wandb.Table(columns=["idx", "observation_1", "hypothesis_1", "hypothesis_2", "observation_2",
                                 "label", "pred", "p_h1", "correct"])
    for i, ex in enumerate(split):
        table.add_data(i, ex["observation_1"], ex["hypothesis_1"], ex["hypothesis_2"], ex["observation_2"],
                       int(res["labels"][i]) + 1, int(res["preds"][i]) + 1, float(res["probs"][i, 0]),
                       bool(res["preds"][i] == res["labels"][i]))
    run.log({f"{prefix}_predictions": table, "example_prompt": wandb.Html(f"<pre>{example_prompt}</pre>")})
    print(f"{name}: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
    run.finish()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_name", default="Qwen/Qwen3-8B")
    p.add_argument("--load_in_4bit", action="store_true", help="NF4 quantization if the GPU has < 20 GB")
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--final", action="store_true", help="required for --split test (evaluate test once)")
    p.add_argument("--prompt", choices=["basic", "explained"], default="explained")
    p.add_argument("--k_shot", type=int, default=0)
    p.add_argument("--debias", action="store_true")
    p.add_argument("--grid", action="store_true",
                   help="validation grid: prompt {basic, explained} x k_shot {0, 4} x debias {no, yes}")
    p.add_argument("--demo_seed", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--subset", type=int, default=None)
    p.add_argument("--wandb_entity", default=os.environ.get("WANDB_ENTITY"))
    p.add_argument("--wandb_project", default=os.environ.get("WANDB_PROJECT", "nlp-hs26-project2"))
    p.add_argument("--wandb_mode", choices=["online", "offline", "disabled"], default=None)
    args = p.parse_args()
    if args.split == "test" and not args.final:
        raise SystemExit("Choose the prompt on validation; pass --final to evaluate it on test (once).")
    if args.split == "test" and args.grid:
        raise SystemExit("--grid is only for the validation split.")

    ds = load_art()
    model, tok = load_model(args.model_name, args.load_in_4bit)
    print(f"Loaded {args.model_name}: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters")
    variants = (list(itertools.product(["basic", "explained"], [0, 4], [False, True])) if args.grid
                else [(args.prompt, args.k_shot, args.debias)])
    for prompt, k, debias in variants:
        run_variant(args, model, tok, ds, prompt, k, debias)


if __name__ == "__main__":
    main()

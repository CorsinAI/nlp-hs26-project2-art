# NLP Project 2: Abductive commonsense reasoning (ART) with Transformers

Given the beginning (**O1**) and the end (**O2**) of a short story, choose which of two hypotheses
(**H1**, **H2**) better explains what happened in between. Dataset:
[`amarfurt/art-nlp-hs26`](https://huggingface.co/datasets/amarfurt/art-nlp-hs26), train 16,801 /
validation 1,000 / test 1,532. Labels are balanced (majority class: 50.8% validation, 51.0% test).

Three models:

1. **Randomly initialized Transformer**: the `roberta-base` architecture (12 layers, hidden size 768,
   12 heads, FFN 3072, 125M parameters) with random weights, finetuned on ART.
2. **Pretrained Transformer**: `FacebookAI/roberta-base` (pretrained with masked language modelling
   on 160 GB of text, not trained on ART), same architecture, finetuned on ART.
3. **LLM**: `Qwen/Qwen3-8B` (8.2B parameters, instruction-tuned), prompt-engineered, no training.

**W&B workspace (saved view):** _add link_

## Repository structure

```
EXPECTATIONS.md              expected test accuracy per model, written before the experiments
configs/sweep_*.yaml         W&B grid sweeps over the learning rate (architectures 1 and 2)
src/data.py                  loading, candidate formatting, tokenization, dynamic padding
src/models.py                encoder (pretrained or scratch) + shared Linear scorer, LightningModule
src/train.py                 finetuning entry point (standalone and W&B sweep agent)
src/evaluate.py              one-time test evaluation of a chosen checkpoint, writes to W&B
src/llm.py                   LLM prompting: validation grid of prompt variants, one-time test run
scripts/run_all.sh           tests, LLM grid, both learning-rate grids in one go (for tmux on GPUHub)
scripts/run_seeds.sh         re-run a configuration with seeds 42, 43, 44
scripts/create_sweep.py      create a W&B sweep that uses the current (venv) Python
notebooks/02_results.ipynb   tables and plots pulled from W&B
tests/                       pytest unit tests (data, model, prompt logic), run offline on CPU
```

## Setup (HSLU GPUHub)

```bash
git clone <this repo> && cd nlp-hs26-project2-art
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
wandb login
export WANDB_ENTITY=<your entity> WANDB_PROJECT=nlp-hs26-project2
nvidia-smi                       # GPU memory decides batch size and whether the LLM needs --load_in_4bit
pytest -q                        # offline unit tests
```

Qwen3-8B in bf16 needs about 17 GB of GPU memory. With less, add `--load_in_4bit` (NF4, ~6 GB).
Downloads go to the Hugging Face cache (`~/.cache/huggingface`): roberta-base 0.5 GB, Qwen3-8B 16 GB.

## Running everything

Use `tmux` so runs survive a closed laptop or VPN drop (`tmux new -s p2`, detach `Ctrl-b d`,
reattach `tmux attach -t p2`).

```bash
bash scripts/run_all.sh 2>&1 | tee run_all.log     # tests, data report, LLM grid, both lr grids
```

or step by step:

```bash
python src/data.py                                               # label balance + token lengths
python src/train.py --init pretrained --fast_dev_run --wandb_mode offline   # smoke test

# 1. LLM: 8 prompt variants on validation (prompt x k_shot x debias)
python src/llm.py --grid

# 2./3. learning-rate grids (or the W&B sweeps in configs/)
for lr in 1e-4 3.16e-5 1e-5 3.16e-6; do python src/train.py --init pretrained --lr $lr --tags lr-grid; done
for lr in 1e-3 3.16e-4 1e-4 3.16e-5; do python src/train.py --init scratch --lr $lr --tags lr-grid; done

# 4. best lr per architecture (lowest best_val_loss, see notebook) with 3 seeds
bash scripts/run_seeds.sh --init pretrained --lr <best>
bash scripts/run_seeds.sh --init scratch --lr <best>

# 5. input-format ablation for the pretrained model
python src/train.py --init pretrained --lr <best> --input_format pair --tags ablation

# 6. test set, once per architecture
python src/evaluate.py --checkpoint checkpoints/<run_name>/<file>.ckpt
python src/llm.py --prompt <best> --k_shot <best> [--debias] --split test --final
```

If the batch of 32 examples (64 candidates) does not fit into memory, use `--batch_size 16
--accumulate_grad_batches 2` (same effective batch).

## Design decisions

| Area | Decision | Justification |
|---|---|---|
| Model (1, 2) | `roberta-base`, both from the same config | A well-documented encoder that was only pretrained (MLM) and, to our knowledge, never finetuned on ART. Same config for 1 and 2 means the only difference is the pretrained weights. |
| Scratch init | `AutoModel.from_config(AutoConfig.from_pretrained("roberta-base"))` | Same layers, hidden size, heads, FFN size, dropout and vocabulary; all weights random. |
| Tokenizer | roberta-base byte-level BPE (50,265 tokens) for both 1 and 2 | Identical inputs for both models. The tokenizer is not "knowledge": for model 1 all token embeddings are random. |
| Preprocessing | Only whitespace normalisation | Subword tokenizer, no OOV. No lowercasing (cased model), no stopword/punctuation removal, no stemming or lemmatisation: the pretrained model saw natural text, and negations and function words decide many examples. |
| Input format | One sequence per candidate: `<s> O1 H_i O2 </s>` (story order) | Plausibility of the hypothesis = coherence of the 3-sentence story, which an LM pretrained on continuous text can judge. Ablation `--input_format pair`: `<s> O1 O2 </s></s> H_i </s>` (Bhagavatula et al. 2020). |
| Truncation | `max_length = 128` | Longer than any candidate (stories are ≤ 60 words, `python src/data.py` prints the BPE lengths), so effectively no truncation. |
| Batching | Dynamic padding per batch, `attention_mask` 0 on padding, batch 32 examples = 64 candidates | No compute on padding; padding never attended to. Largest batch that fits comfortably on one GPU. |
| Output | reshape (B, 2, L) → (2B, L), encoder, `<s>` vector → dropout → Linear(768, 1) = score per candidate → reshape to (B, 2) logits | Same scorer for both hypotheses (as in project 1): symmetric, cannot exploit position. |
| Loss | CrossEntropy over the 2 scores, label 1/2 → index 0/1 | "Which of the two is more plausible" is a 2-way softmax. |
| Optimizer | AdamW, weight decay 0.01, gradient clipping 1.0 | Standard for Transformers; clipping protects the random-init model from early exploding gradients. |
| LR schedule | `get_linear_schedule_with_warmup`: linear warmup over 10% of the planned steps, then linear decay to 0 | One-cycle schedule recommended for Transformers. Warmup is essential for training post-LN Transformers from scratch. |
| Learning rate | Exponential grid: pretrained {1e-4, 1e-4.5, 1e-5, 1e-5.5}, scratch {1e-3, 1e-3.5, 1e-4, 1e-4.5} | Most important hyperparameter. Finetuning needs small LRs (else catastrophic forgetting), training from scratch larger ones. |
| Other hyperparameters | Kept at the checkpoint defaults (dropout 0.1), batch 32 | Limited budget goes into the LR and into seeds rather than a big grid. |
| Epochs / early stopping | Pretrained: max 10, patience 3. Scratch: max 20, patience 4 (on `val_loss`) | Finetuning converges in a few epochs; from scratch needs many more. |
| Checkpointing | Best `val_loss` only, weights only (`save_top_k=1`) | ~0.5 GB per run; runs are never resumed. |
| Precision | bf16 mixed precision if the GPU supports it, else fp32 | ~2× faster, half the activation memory, no accuracy loss for finetuning. |
| Seeds | Best config per architecture re-run with seeds 42, 43, 44 | Shows whether differences are larger than seed noise. |
| LLM | `Qwen/Qwen3-8B`, thinking mode off, bf16 (optional 4-bit NF4) | Open weights, ≥ 8B, strong instruction following, runs on one GPU. |
| LLM output | Score instead of generate: softmax over the next-token logits of "1" and "2" | No parsing errors or invalid answers; gives probabilities, so we can report a loss like for the finetuned models. |
| LLM prompts | Grid on validation: {basic, explained} × {0, 4 shots} × {with, without swap-debiasing} = 8 variants, best by `val_loss` | Prompt engineering = hyperparameter tuning on validation; test only once with the chosen prompt. |
| Few-shot examples | 4 train examples, alternating answers 1, 2, 1, 2, fixed seed | No label imbalance in the demonstrations, reproducible. |
| Debiasing | Score each example also with H1/H2 swapped and average | Cancels the LLM's position preference (logged as `val_frac_pred_h1`; 0.5 = unbiased). |
| Metrics | `train_loss`/`train_acc` (step + epoch), `val_loss`/`val_acc` (epoch); LLM: `val_*`/`test_*`, position bias, prediction table | Course requirements; the prediction table is used for error analysis. |
| Test set | Only in `evaluate.py` and `llm.py --split test --final`, once per model | No selection on test data. |

## Tools used

**Claude Code** (Anthropic's AI coding assistant) was used to help write the code, tests and
documentation of this project. Pretrained models and data from Hugging Face:
`FacebookAI/roberta-base`, `Qwen/Qwen3-8B`, `amarfurt/art-nlp-hs26`.

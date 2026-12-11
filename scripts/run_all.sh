#!/usr/bin/env bash
# Everything in order, for a GPUHub session. Run inside tmux/screen so it survives a disconnect:
#   tmux new -s p2   ->   bash scripts/run_all.sh 2>&1 | tee run_all.log   ->  detach with Ctrl-b d
# Sweeps run via plain loops here (same runs as the W&B sweep YAMLs, without needing an agent).
set -uo pipefail   # no -e: one failed run should not stop the remaining runs
PYTHON="${PYTHON:-python}"

echo "### 0. tests + data report"
"$PYTHON" -m pytest -q
"$PYTHON" src/data.py

echo "### 1. Pretrained roberta-base: learning-rate grid"
for lr in 1e-4 3.16e-5 1e-5 3.16e-6; do "$PYTHON" src/train.py --init pretrained --lr "$lr" --tags lr-grid; done

echo "### 2. Randomly initialized roberta-base: learning-rate grid"
for lr in 1e-3 3.16e-4 1e-4 3.16e-5; do "$PYTHON" src/train.py --init scratch --lr "$lr" --tags lr-grid; done

echo "### 3. LLM prompt grid on validation (8 runs)"
"$PYTHON" src/llm.py --grid ${LLM_ARGS:-}

echo "Now pick the best lr per architecture (lowest best_val_loss, notebooks/02_results.ipynb),"
echo "then: bash scripts/run_seeds.sh --init pretrained --lr <best>; same for scratch;"
echo "      python src/train.py --init pretrained --lr <best> --input_format pair --tags ablation"
echo "      python src/evaluate.py --checkpoint <chosen ckpt>  (once per architecture)"
echo "      python src/llm.py <best prompt flags> --split test --final"

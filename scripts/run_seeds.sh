#!/usr/bin/env bash
# Re-run the chosen configuration with seeds 42, 43, 44 (W&B group "final-<group>", tag "final").
#   bash scripts/run_seeds.sh --init pretrained --lr 1e-5
#   bash scripts/run_seeds.sh --init scratch --lr 1e-4
set -euo pipefail
if [ "$#" -eq 0 ]; then
  echo "Usage: bash scripts/run_seeds.sh --init {pretrained,scratch} --lr LR [more train.py args]" >&2
  exit 1
fi
PYTHON="${PYTHON:-python}"
for seed in 42 43 44; do
  echo "=== seed ${seed} ==="
  "$PYTHON" src/train.py "$@" --seed "${seed}" --group_prefix final- --tags final
done

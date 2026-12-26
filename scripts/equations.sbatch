#!/usr/bin/env bash
#SBATCH --job-name=cm-equations
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
data=${1:?Pass the JSONL file as the first argument}
seed=${2:-42}
root="outputs/equations/runs"

uv sync --locked
uv run --no-sync python -m cm.equations.corpus "$data"
uv run --no-sync python -m cm.equations.evaluate --base --data "$data" \
    --output "$root/$seed/base/custom-validation.json"
for stage in sft grpo fixed adaptive; do
    uv run --no-sync python -m cm.equations.train "$stage" --seed "$seed" --data "$data"
    uv run --no-sync python -m cm.equations.evaluate --data "$data" \
        --split validation --adapter "$root/$seed/$stage"
done
uv run --no-sync python -m cm.equations.compare "$root/$seed"

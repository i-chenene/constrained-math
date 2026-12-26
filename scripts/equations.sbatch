#!/usr/bin/env bash
#SBATCH --job-name=cm-equations
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a30:1
#SBATCH --cpus-per-task=4

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
data=${1:?Pass the JSONL file as the first argument}
seed=${2:-${SLURM_ARRAY_TASK_ID:-42}}
root="outputs/equations/runs"

uv sync --locked
uv run --no-sync python -m cm.equations.corpus "$data"
for mode in guided unguided; do
    uv run --no-sync python -m cm.equations.evaluate --base --data "$data" --mode "$mode" \
        --output "$root/$seed/base/custom-validation-$mode.json"
done
for stage in sft grpo fixed adaptive; do
    uv run --no-sync python -m cm.equations.train "$stage" --seed "$seed" --data "$data"
    for mode in guided unguided; do
        uv run --no-sync python -m cm.equations.evaluate --data "$data" --mode "$mode" \
            --split validation --adapter "$root/$seed/$stage"
    done
done
for mode in guided unguided; do
    uv run --no-sync python -m cm.equations.compare "$root/$seed" --mode "$mode"
done

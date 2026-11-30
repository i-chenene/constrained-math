# ConstrainedMath

I built ConstrainedMath to understand one idea from Weiqin Chen et al.'s 2025 paper, [*ConstrainedSQL: Training LLMs for Text2SQL via Constrained Reinforcement Learning*](https://arxiv.org/abs/2511.09693). When a model keeps missing a constraint, can we let the training loop learn how much that constraint should count? I reproduced the primal-dual update on a task I could check exactly and run on my RTX 3060 Ti. Qwen2.5-0.5B-Instruct solves arithmetic problems, and each extra token has a price.

## What I took from ConstrainedSQL

Chen et al. reward a SQL query when it returns the correct result. They also add constraints, such as whether the query executes and whether the response is long enough, and each constraint gets its own Lagrange multiplier that is updated during training.

I keep a single constraint and flip its direction: the mean number of generated tokens has to stay under a budget. Each answer is scored as

```
reward = correct - price * (tokens / budget - 1)
```

and after each optimizer step the adaptive price follows the mean length of the batch:

```
price = max(0, price + 0.05 * (mean_tokens / budget - 1))
```

The cost is linear, so the model can spend more tokens on a hard problem if it saves enough on easier ones. [LACONIC](https://arxiv.org/abs/2602.14468) studies the same question on reasoning models, but only charges for tokens above the budget. I compare the adaptive price with three fixed prices (0.1, 0.3 and 1.0) and an accuracy-only baseline.

## Five-arm validation results

Each arm used 64 optimizer steps, the same training prompts and seed 42. Validation sampled four answers to each of 128 held-out problems, and the budget was 8.85 tokens.

![Correct answers and mean tokens for each policy. The vertical line marks the token budget.](outputs/evaluation/42/validation/accuracy_length.png)

Training on accuracy alone gave 195 correct answers out of 512, up from 140 for the original model. Its answers averaged 9.56 tokens, above the budget. The adaptive run and the best fixed price (0.1) both solved 137 out of 512, with 6.48 and 6.73 tokens per answer. On this seed, both methods shortened the answers and neither improved accuracy over the original model. All the numbers are in [comparison.json](outputs/evaluation/42/validation/comparison.json).

![Adaptive multiplier over 64 updates, with a separate batch length trace for each training run.](outputs/evaluation/42/validation/training.png)

The adaptive price peaks at 0.16 around step 22, then drops back to zero and stays there from step 45, once the batches are well under the budget ([step log](outputs/runs/42/adaptive/steps.json)).

## Setup

- Problems are arithmetic expressions with one to three operations (+, -, *, /) on integers from 1 to 20. No expression appears twice, even with the operands of + or * reordered or regrouped. The splits hold 128 calibration, 512 train, 128 validation and 256 test problems.
- An answer counts if its final number is exactly right: an integer, fraction or decimal, alone or after `Final answer:`.
- The budget was fixed before training at 0.8 times the original model's mean length on the calibration split (11.06 tokens), with a 64-token cap.
- Training uses GRPO from TRL 0.24.0 with LoRA rank 8, two prompts with four answers each per step, no KL penalty and sampling at temperature 1.
- Everything ran on an RTX 3060 Ti (8 GB) under native Windows. Each run took about four to five minutes, and PyTorch's peak reserved memory stayed under 1.5 GiB. A two-step smoke run with a checkpoint reload ([outputs/smoke](outputs/smoke/42/adaptive/steps.json)) matches the first two steps of the full adaptive run.

## Run on Windows

The uv lock targets Windows x64, Python 3.11 and the CUDA 12.8 build of PyTorch, and the code needs a CUDA GPU with BF16 support. `outputs/` already contains the splits, the calibration and the seed 42 results (logs and metrics, not the adapters), so use a new seed to rerun the comparison:

```powershell
uv sync --locked
$seed = 43
uv run python -m cm.evaluate evaluate --arm base --seed $seed
foreach ($arm in 'accuracy','fixed01','fixed03','fixed10','adaptive') {
    uv run python -m cm.train --arm $arm --seed $seed
    uv run python -m cm.evaluate evaluate --arm $arm --seed $seed
}
uv run python -m cm.compare validation --seed $seed
```

To start from scratch, run `cm.data`, `cm.evaluate calibrate` and `cm.compare calibration` first. I haven't used the test split yet: the fixed price to compare against is picked on validation, then each arm is evaluated once with `--split test`.

## Code and outputs

| Path | Purpose |
|---|---|
| `experiment.toml` | Model revision, budget rule, prices and training settings |
| `cm/data.py` | Arithmetic problems and splits |
| `cm/rewards.py` | Answer parser, token count, reward and price update |
| `cm/model.py`, `cm/common.py` | Model loading, LoRA, sampling settings and JSON helpers |
| `cm/evaluate.py` | Calibration and evaluation with four answers per problem |
| `cm/train.py` | GRPO training, with a callback that updates the price after each step |
| `cm/compare.py` | Figures and `comparison.json` |
| `outputs/` | Splits, calibration, training logs, evaluation draws and metrics |

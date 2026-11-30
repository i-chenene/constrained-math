# ConstrainedMath

I built ConstrainedMath to understand one idea from Weiqin Chen et al.’s 2025 paper, *ConstrainedSQL: Training LLMs for Text2SQL via Constrained Reinforcement Learning*. When a model keeps missing a constraint, can we let the training loop learn how much that constraint should count? I reproduced the primal–dual update on a task I could check exactly and run on my RTX 3060 Ti. Qwen2.5-0.5B-Instruct solves arithmetic problems, and each extra token has a price. [Original paper](https://arxiv.org/abs/2511.09693)

## What I took from ConstrainedSQL

Chen et al. reward a SQL query when it returns the correct result. They also track properties such as whether the query executes and whether the response is long enough. Each constraint gets its own Lagrange multiplier. Two panels from their training curves show why those signals are worth measuring separately.

| SQL result reward | Length constraint satisfaction |
|:---:|:---:|
| <img src="https://arxiv.org/html/2511.09693v1/result.svg" width="270" alt="ConstrainedSQL Figure 1a, SQL result reward during training"> | <img src="https://arxiv.org/html/2511.09693v1/length.svg" width="270" alt="ConstrainedSQL Figure 1d, satisfaction of the minimum response length during training"> |

*Chen et al. (2025), Figure 1(a, d), hosted on arXiv. The right panel tracks how often responses satisfy the paper’s length criterion.* [Full figure and caption](https://arxiv.org/html/2511.09693v1#S4.F1)

In my version, the length constraint goes in the other direction. The model earns one point for a correct final number and has a budget on **average** completion length. It can spend more tokens on a difficult problem if it saves enough on easier ones. I compare a price learned during training with three fixed prices and an accuracy-only baseline. LACONIC studies this question directly on reasoning models. Here I use a linear cost so that every extra token has the same marginal price within a rollout batch. [LACONIC](https://arxiv.org/html/2602.14468v1) · [Derivation and protocol](THEORY.md)

## Five-arm validation results

Each arm used 64 optimizer steps, the same training prompts and seed 42. Validation sampled four answers to each of 128 held-out problems. The budget was 8.8453 generated tokens on average.

![Validation accuracy versus mean generated tokens for the initial model and five training arms, with the budget marked by a vertical line.](outputs/evaluation/42/validation/accuracy_length.png)

*Points to the left of the dashed line meet the budget. Training on accuracy alone solved the most problems. Among the policies within budget, the adaptive price and the fixed price of 0.1 each gave 137 correct answers.*

| Policy | Correct / 512 | Accuracy | Mean tokens | Within budget |
|---|---:|---:|---:|:---:|
| Initial | 140 | 27.34% | 10.44 | No |
| Accuracy only | 195 | 38.09% | 9.56 | No |
| Fixed 0.1 | 137 | 26.76% | 6.73 | Yes |
| Fixed 0.3 | 127 | 24.80% | 6.71 | Yes |
| Fixed 1.0 | 131 | 25.59% | 6.49 | Yes |
| Adaptive | 137 | 26.76% | 6.48 | Yes |

Validation selected the fixed price 0.1. The adaptive arm tied its observed accuracy and used 0.254 fewer tokens per answer. The paired 95% prompt-bootstrap intervals were [−2.34, +2.34] percentage points for accuracy and [−0.541, −0.063] tokens for length. These intervals describe variation across validation problems for one training seed. The same split selected the fixed comparator. Test evaluation is pending. [Per-problem draws and comparison](outputs/evaluation/42/validation/comparison.json) · [Accuracy versus length](outputs/evaluation/42/validation/accuracy_length.pdf) · [Price and length by step](outputs/evaluation/42/validation/training.pdf)

## Local pilot

![Calibration by number of arithmetic operations, showing accuracy, groups with mixed correctness, and cap hits at 64 and 128 tokens.](outputs/figures/calibration.png)

*The middle panel helped me judge whether GRPO had anything to learn from. A mixed group contains both correct and incorrect answers to the same question. At three operations, the initial model almost always got all four attempts wrong.*

The first local run used a GeForce RTX 3060 Ti (8 GiB), native Windows, CUDA-enabled PyTorch 2.8.0 and BF16 LoRA. Calibration used 128 problems at each cap.

| Cap | Correct / 512 | Mean tokens | Mean tokens if correct | Mixed groups / 128 | Cap hits | Seconds | Peak allocated / reserved (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 151 | 11.06 | 7.32 | 33 | 12 | 53.7 | 1083 / 1182 |
| 128 | 148 | 10.96 | 7.68 | 40 | 0 | 60.2 | 1103 / 1182 |

The registered rule selected all three difficulties, cap 64 and a mean budget of 8.8453125 tokens. At this cap, 143 correct draws fit individually within the budget. The one-, two- and three-operation accuracies were 125/172, 25/172 and 1/168. The verifier rejected 63/512 draws as unparseable, including a correct answer to 4 + 13 written as a prose sentence. Most correct outputs were short final answers. This pilot measures answer accuracy and visible length.

The two-step adaptive smoke run used 11.95 s including checkpoint handling within the training sessions, with peaks of 1026 MiB allocated and 1106 MiB reserved. The first step had eight wrong answers and zero reward gradient. Its mean length of 12.625 raised the price from 0 to 0.0213655. After checkpoint reload the second step averaged 7.875 tokens, reducing the price to 0.0158806. Its pre-clipping gradient norm was 2.3144 and 48 of 96 adapter tensors changed. These timings exclude process startup and model loading. [Calibration figure](outputs/figures/calibration.pdf) · [Smoke step log](outputs/smoke/42/adaptive/steps.json)

On the validation split, the base model scored 140/512 at 10.44 tokens and the smoke adapter scored 141/512 at 11.18 tokens. The paired prompt-bootstrap interval for the accuracy difference was −2.93 to +3.32 percentage points. Both mean lengths exceeded the budget. [Smoke validation comparison](outputs/smoke-evaluation/42/validation/comparison.json) · [Training trace](outputs/smoke-evaluation/42/validation/training.pdf)

## Run on Windows

The uv lock targets Windows x64, Python 3.11 and the CUDA 12.8 build of PyTorch. Run these PowerShell commands from the repository root. Model loading uses the pinned Hugging Face revision and the local Hub cache, or a snapshot under `outputs/model/<revision>/`.

```powershell
uv sync --locked
uv run python -m unittest -v
uv run python -m cm.data
uv run python -m cm.evaluate calibrate
uv run python -m cm.compare calibration
```

Calibration samples four answers per question at caps 64 and 128. Selection tries the smallest cap first, then the widest eligible mix of difficulty levels, with lexicographic order to break ties. It requires at least one correct completion within the proposed budget. The selected mix is applied to every split. Inspect the saved draws and parser failures alongside the summary before training.

### Smoke test with checkpoint recovery

```powershell
uv run python -m cm.train --arm adaptive --smoke --pause-after-one
uv run python -m cm.train --arm adaptive --smoke --resume outputs/smoke/42/adaptive/checkpoint-1
foreach ($arm in 'base','adaptive') {
    uv run python -m cm.evaluate evaluate --arm $arm --smoke
}
uv run python -m cm.compare validation --smoke
```

The smoke test stops after two optimizer steps. Its files are separate from the 64-step runs. On an existing machine that already has the smoke outputs, use another explicitly recorded seed with `--seed` on all four commands and adjust the checkpoint path.

### Five full runs

These commands use the saved calibration decision. The base evaluation provides step zero for the accuracy-only comparison. Check its validation progress and gradient norms before interpreting constrained runs.

```powershell
$seed = 42
uv run python -m cm.evaluate evaluate --arm base --seed $seed
foreach ($arm in 'accuracy','fixed01','fixed03','fixed10','adaptive') {
    uv run python -m cm.train --arm $arm --seed $seed
    if ($LASTEXITCODE) { throw "Training failed for $arm" }
    uv run python -m cm.evaluate evaluate --arm $arm --seed $seed
    if ($LASTEXITCODE) { throw "Validation failed for $arm" }
}
uv run python -m cm.compare validation --seed $seed
```

Read `outputs/evaluation/42/validation/comparison.json` before opening the test split. It selects the most accurate feasible fixed arm on validation (shorter mean breaks a tie). A null choice means the grid failed to bracket the budget. Any revised grid or protocol requires a separately recorded campaign. After freezing choices, run:

```powershell
foreach ($arm in 'base','accuracy','fixed01','fixed03','fixed10','adaptive') {
    uv run python -m cm.evaluate evaluate --split test --arm $arm --seed $seed
    if ($LASTEXITCODE) { throw "Test evaluation failed for $arm" }
}
uv run python -m cm.compare test --seed $seed
```

For additional paired seeds, repeat the full commands with e.g. 43 and 44. Keep the original calibration decision. Resume an interrupted training run with `--resume outputs/runs/42/adaptive/checkpoint-16` using its own arm, seed and last complete checkpoint.

## Code and outputs

| Path | Purpose |
|---|---|
| `cm/data.py`, `cm/rewards.py` | Canonical arithmetic splits, exact answer parser, token counting and projected dual step |
| `cm/model.py`, `cm/common.py` | Frozen model revision, LoRA, decoder, configuration and JSON I/O |
| `cm/evaluate.py` | Calibration and four-draw evaluation with per-problem records |
| `cm/train.py` | TRL training, step-level statistics and dual checkpoint state |
| `cm/compare.py` | Calibration plot, trade-off plot, training traces and paired prompt bootstrap intervals |
| `outputs/data`, `outputs/calibration` | Generated splits, raw calibration draws, metrics and selected budget |
| `outputs/runs/<seed>/<arm>` | Per-step logs, checkpoints, final adapter and timings |
| `outputs/evaluation/<seed>/<split>` | Raw outputs, uncertainty and comparison figures |
| `outputs/smoke`, `outputs/smoke-evaluation` | Hardware and pipeline verification only |

The task accepts a bare signed integer, fraction or finite decimal, or the same value following a unique terminal “Final answer:” marker. A correct final number earns credit even after invalid working. Strict parsing can reject mathematically correct text. Canonical keys group operand permutations of addition and multiplication, including regrouping. Different expressions may legitimately have the same numerical answer.

## Training details

![Token price and observed batch mean length over 64 optimizer steps for all five training arms.](outputs/evaluation/42/validation/training.png)

*Follow the adaptive curve across the two panels. Its first batch averaged 12.625 tokens against a budget of 8.8453, so the price rose from zero to 0.0214. The next batch averaged 7.875 and the price fell to 0.0159. Each move uses all eight sampled lengths, including the wrong answers.* [Adaptive step log](outputs/runs/42/adaptive/steps.json)

The policy samples categorically at temperature one from the full vocabulary with a single tokenizer EOS. The model card's sampling overrides are cleared for training and evaluation. Peak allocated and reserved memory are PyTorch allocator counters. They exclude driver allocations and other Windows processes.

In the pinned TRL 0.24.0 source, `_generate_single_turn` on the Transformers path strips the prompt and masks through the first EOS. `_calculate_rewards` receives those unpadded IDs. TRL computes group sample standard deviation on the combined scalar score and divides centered scores by that deviation plus 0.0001. The explicit GRPO loss averages within each completion. Eight draws are scored together and consumed in eight gradient microsteps. One optimizer-step callback consumes their mean length. Only this callback changes the price. Every Trainer checkpoint includes `dual.json` with the matching price, step history and protocol signature. The sampler, optimizer and RNG use the standard Trainer checkpoint. [TRL v0.24.0 implementation](https://github.com/huggingface/trl/blob/v0.24.0/trl/trainer/grpo_trainer.py)


Figures use the Space Grotesk typography, color palette and Matplotlib profile from the research report. The font license is bundled in `styles/fonts/`. Each plot is exported as PNG, PDF and SVG from saved metrics.

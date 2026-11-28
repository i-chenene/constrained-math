# ConstrainedMath

Can an adaptive token price attain higher final-answer accuracy at a given mean completion budget than a validation-tuned fixed price? This document records the approved experimental design. All numerical settings below are pilot choices. See the [README](README.md) for the subsequent hardware measurements and calibration.

## What carries over from ConstrainedSQL?

Chen et al. maximize the probability of a correct SQL result with a KL penalty to a reference model and lower bounds on expected indicator rewards. Their five indicators cover format, executability, response length, answer proportion and SQL proportion. In particular, their length indicator encourages sufficiently **long** outputs. Algorithm 1 alternates a GRPO policy step with projected dual descent. Theorem 1 bounds the optimal primal–dual gap under bounded signals, policy approximation and strict feasibility assumptions. It gives no finite-run accuracy or convergence prediction for LoRA. We transfer the optimization principle to one upper bound on mean math completion length. [ConstrainedSQL, §§ 2–4](https://arxiv.org/html/2511.09693v1)

The closest precedent is **LACONIC**, including its fixed-price sweep. Its practical policy reward charges for excess above a budget, while its dual update uses mean linear excess and caps the multiplier. We use linear cost throughout and project only onto nonnegative prices. This lets tokens saved on easy problems pay for longer solutions on hard ones. **L1** studies prompt-specified length targets. **Just Enough Thinking** adjusts penalties using per-prompt solve rates. These answer related questions about how to allocate generation effort. [LACONIC, Eqs. 6–9 and Table 8](https://arxiv.org/html/2602.14468v1) · [L1](https://cmu-l3.github.io/l1/) · [Just Enough Thinking](https://arxiv.org/abs/2506.05256)

## Objective and units

A problem $x$ is drawn uniformly from the chosen problem distribution. Its reference answer is hidden from the model. The policy samples a completion $y$ token by token, with probability $\pi_\theta(y\mid x)=\prod_t\pi_\theta(y_t\mid x,y_{<t})$. Stop at the first sampled end token or a common hard cap $H$. Count every generated token, including a sampled end token, excluding prompt and padding. A capped completion costs $H$ tokens. This measures visible generation work, including the final answer. Internal reasoning effort and proof validity are unobserved.

Let $r(x,y)\in\{0,1\}$ indicate a verified final answer and $T(y)$ denote the count. Expectations below average over problems and sampled completions. For a fixed positive budget $B<H$, the target is

$$
\max_\theta J_\beta(\theta)=\mathbb E[r]-\beta\,\mathbb E_x D_{\rm KL}(\pi_\theta(\cdot\mid x)\Vert\pi_0(\cdot\mid x))
\qquad\text{subject to}\qquad \mathbb E[T]\le B .
$$

Here $\pi_0$ is the frozen initial policy. Sequence KL is the expected sum of token log probability ratios against that reference on the same capped trajectories. Positive $\beta$ charges for moving away from the starting distribution. Choose $\beta=0$ across the pilot to study accuracy directly and avoid reference forwards. A later KL experiment would change the objective for every arm.

Define $c=T/B-1$. The Lagrangian is $\mathcal L=J_\beta-\lambda\mathbb E[c]$. For $\lambda\ge0$, $d(\lambda)=\sup_\theta\mathcal L(\theta,\lambda)$ upper-bounds the feasible optimum. Minimizing this convex upper bound gives the dual problem. At a saddle point, $\lambda\,\mathbb E[c]=0$. A positive equilibrium price accompanies a binding budget. The price of one extra token is $\lambda/B$ units of binary reward. With $B=40$ and $\lambda=0.5$, twenty extra tokens cost 0.25 reward units. These numbers illustrate the units.

## From the objective to an optimizer

For fixed $\lambda$ and $\beta=0$, the score-function identity gives $\nabla_\theta\mathcal L=\mathbb E[(r-\lambda c)\sum_t\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t})]$. A positive advantage increases the probability of the sampled tokens. An action-independent baseline can be subtracted from the return because the expected score is zero.

GRPO samples $G$ independent completions per prompt from the rollout policy $\pi_{\rm old}$. Set $s_i=r_i-\lambda c_i$ and $A_i=(s_i-\bar s)/(\operatorname{sd}(s)+\epsilon)$ within that group. A tied group gives zero reward gradient. Combine the two signals **before** normalization. The constant $+\lambda$ cancels on centering. Group scaling can give a tiny length difference almost the same influence as a correctness difference in another group. In an all-wrong group with varied lengths, even a small positive price favors brevity. Track the fraction of groups with mixed correctness as well as the fraction with nonzero shaped-reward variance.

With $\rho_{it}=\pi_\theta(y_{it}\mid x,y_{i,<t})/\pi_{\rm old}(y_{it}\mid x,y_{i,<t})$, the proposed standard GRPO surrogate averages the following over prompts:

$$
\frac1G\sum_i\frac1{T_i}\sum_t
\min\big(\rho_{it}A_i,\operatorname{clip}(\rho_{it},1-\delta,1+\delta)A_i\big).
$$

The old policy supplies sampled data and ratios. The reference policy defines optional KL regularization. Group standardization, clipping and division by each completion's length change the gradient relative to the sequence objective. In particular, the same positive advantage gives each token in a short answer more weight. Use the same explicit TRL settings in every arm (loss type “grpo”, group scaling, clipping width 0.2, one policy update per fresh batch). With a single on-policy update the ratio starts at one and clipping is initially inactive. [TRL 0.24.0 loss definitions](https://huggingface.co/docs/trl/v0.24.0/grpo_trainer)

The accuracy arm fixes $\lambda=0$. The fixed arms hold a positive $\lambda$ constant. The adaptive arm starts at zero. During rollout batch $k$, freeze $\lambda_k$, take one primal optimizer step on the surrogate, then apply exactly once

$$
\lambda_{k+1}=\max\{0,\lambda_k+\eta_\lambda(\bar T_k/B-1)\}.
$$

Compute $\bar T_k$ from raw token counts over **all** unique training completions in that batch. Count each sampled draw even if its text duplicates another draw. Aggregate sums and counts across microbatches. Reward callbacks and evaluation have no side effects. This uses pre-step samples to estimate the violation, a one-step lag relative to Algorithm 1's post-step policy evaluation. Centered advantages have zero group mean and erase the budget signal. A persistently rising price warrants checking feasibility, lag and step size. An immediate end token can meet many budgets with zero accuracy.

## Smallest informative pilot

1. **Tasks and scoring.** Generate exact rational arithmetic expressions with one to three operations and bounded integer operands, excluding zero divisors. Split by canonical expression before rendering, keeping equivalent operand permutations and paraphrases together. Use fixed generator seeds and reserve 128 problems for calibration, 512 for training, 128 for validation and 256 for a sealed local test. Shared templates limit conclusions to new instances of these families. Request one numeric final answer, optionally preceded by working. Parse a unique terminal answer field or a bare numeric answer. Accept signed integers, fractions and finite decimals by exact rational conversion. Reject conflicting final fields, lists, trailing guesses and malformed values. Never search the working for the gold value. Count capped outputs in both metrics and apply the same terminal-answer rule. Check hand-written cases including a wrong derivation ending in the right value, which earns answer credit. Audit a sample of accepted and rejected outputs for parser errors and lucky guesses.
2. **Calibrate before training.** Sample four completions per calibration problem from the untouched model at temperature 1 with unrestricted categorical sampling. Try caps 64 and 128. Inspect pass@1, length distribution, mixed-correctness groups, parser failures and cap-hit rate by difficulty. Prefer the smallest cap with fewer than 5% cap hits and a difficulty mix with at least 20% mixed groups. Propose $B=0.8$ times baseline mean length for that mix. Check that some correct responses fit the budget and that the baseline exceeds it. These are screening heuristics. If no setting gives a useful signal, revise the tasks and document calibration before comparing methods. Defer GSM8K.
3. **Compare.** Start with 64 optimizer steps, two prompts per step and four completions per prompt (512 completions per run). Pair initialization, training prompt order, optimizer settings and seeds across arms. Use fixed prices 0.1, 0.3 and 1.0 in reward units per $B$ tokens, and one adaptive run with $\eta_\lambda=0.05$. A 20% overshoot then adds 0.01 to the price. Freeze the model/tokenizer revisions, adapter settings, learning rate, decoder, cap, budget and evaluator before comparison. Check the accuracy-only arm against step zero for learning and inspect its gradients and mixed groups. If inconclusive, report the pilot as such. Equal rollout counts permit different realized token counts and runtimes.
4. **Decide on validation.** Plot every fixed price and the adaptive point in the accuracy–length plane. Select the most accurate feasible fixed arm, breaking ties by shorter length. If none meets $B$, report this and extend the grid on validation before claiming an adaptive advantage. A shorter answer with lower accuracy is a trade-off. For a promising pilot, freeze choices and repeat with three paired training seeds if affordable. Evaluate the final checkpoints on the sealed set using the same stochastic decoder and four draws per problem. Average correctness over draws for single-sample accuracy. Bootstrap paired differences by problem, retaining its draws together, and report individual seed results.
5. **Report.** For each arm record accuracy, mean $T$, mean $T$ among correct answers with its denominator (undefined if empty), signed gap $\bar T-B$, violation $\max(0,\bar T-B)$, cap-hit rate, elapsed training time and peak allocated/reserved GPU memory. Plot price and batch mean length by step. Report both test accuracy and the test budget gap with uncertainty, including failures. Conditional length can fall simply because the model stops solving difficult problems. Inspect results by difficulty. Finite data, seed variation and a coarse fixed-price grid limit conclusions about the attainable frontier.

## Hardware feasibility

The Qwen2.5-0.5B-Instruct card lists 0.49B parameters, about 0.91 GiB for base weights at two bytes per parameter. The inspected RTX 3060 Ti reported 8,192 MiB total and 1,415 MiB occupied under Windows. Weights alone omit activations, vocabulary logits, generation caches, adapter gradients, optimizer state and CUDA allocations. The 32 GB host RAM is separate. Short-context LoRA is plausible here. Peak VRAM and speed remain unmeasured. [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

On this Windows machine uv resolved Python 3.11 package constraints for torch 2.8.0+cu128, transformers 4.57.1, trl 0.24.0 and peft 0.17.1. This checks package metadata only. Before training, verify CUDA imports and allocation, then measure a complete generation, backward and optimizer step at the chosen cap, including optimizer initialization. Start with 16-bit frozen weights, rank-8 LoRA, gradient checkpointing, Transformers generation and one completion per training microbatch with accumulation over eight. Set generation batch size to eight so complete groups reach the scorer. Check available memory during generation separately. If memory is insufficient, try a smaller generation batch with complete groups or a 4-bit base, remeasure, then freeze one configuration for every comparison. Use WSL2 if native runtime support fails. [PyTorch binaries](https://pytorch.org/get-started/previous-versions/) · [TRL GRPO configuration](https://huggingface.co/docs/trl/v0.24.0/grpo_trainer) · [PEFT quantization](https://huggingface.co/docs/peft/developer_guides/quantization)

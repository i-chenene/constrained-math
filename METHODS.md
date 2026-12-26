# From ConstrainedSQL to equations

The research question is whether learning constraint weights improves agreement with human equations on held-out French word problems. The primary comparison is adaptive versus fixed weights. Execution accuracy is the task reward. Agreement with the annotated equation is a separate outcome.

The starting point is [Chen et al., *ConstrainedSQL* (2025), equations (2)–(4), Algorithm 1 and Section 4](https://arxiv.org/html/2511.09693v1). This is an adaptation to a different task. The numerical results and theoretical guarantees in that paper do not establish feasibility, convergence or performance for this implementation.

## What the verifier can establish

Let $D=\mathbb Z_{>0}$. A prediction is a single equation in $x$ with integer literals, parentheses and the four elementary operations. The [parser](cm/equations/algebra.py) walks an allowlist of syntax nodes. It limits the input to 96 characters, four occurrences of $x$ and integer literals up to 99999. A divisor must have a polynomial representation with denominator one. The verifier rejects division by the zero polynomial and identities.

For each side $s$, the parser constructs an **unreduced** pair $(A_s,B_s)$ in $\mathbb Z[x]^2$. Before cancellation it records the excluded inputs

$$H_s=\{n\in D:B_s(n)=0\}.$$

It reduces the rational function to $P_s/Q_s$ with coprime integer polynomials and positive leading coefficient in the denominator. Set $M=\operatorname{lcm}(Q_L,Q_R)$. The solver considers the polynomial

$$F=P_L(M/Q_L)-P_R(M/Q_R).$$

Only nonzero $F$ of degree at most two are supported. The solution set is

$$S=\{n\in D:F(n)=0\}\setminus(H_L\cup H_R).$$

Outside the holes, multiplying by $M$ preserves equality since $M$ is nonzero there. SymPy finds the rational roots exactly. Keeping positive integers and removing the holes gives all admissible solutions. For example, $(x-1)(x-2)/(x-1)=0$ has only the admissible root 2. Cancellation cannot restore the excluded input 1.

### Why compare the two sides?

For any two supported equations with the same unique solution $a$, their solution sets are both $\{a\}$. A metric based only on those sets necessarily accepts the shortcut $x=a$.

Instead, two sides match when their reduced rational functions and excluded sets agree. On the common domain, agreement of the functions is equivalent to the polynomial identity $P_1Q_2=P_2Q_1$. The converse follows because the domain contains infinitely many integers and a nonzero polynomial has finitely many roots. The implementation compares the canonical coefficient tuples and the holes of each side, allowing an exchange of the two sides.

| Report field | Criterion |
| --- | --- |
| `correct` | $S$ is the singleton containing the annotated answer. |
| `structure` | A reference has the same arithmetic tree after swapping sides and locally reordering children of additions and multiplications. |
| `form` | The solution is correct and at least one annotated pair of sides matches, subject to the exception below. |
| `answer_only` | The solution is correct but the form check fails. |

If one side reduces to $x$ and the other to a constant, comparing the reduced functions erases the entire calculation. In this case the verifier requires a tree match. For example, $x=6+12$ and $x=18$ receive different form scores against the first annotation.

The form check is conservative. Transposing a term can require a second annotation. Adding a redundant zero can pass the check. Neither a match nor a mismatch settles whether the equation faithfully represents the text. A manual audit should include both classes, especially cases where the policies disagree.

## Training objective

Let $q$ denote a problem, $y$ a generated equation, $r$ the correct-answer indicator and $c_i$ binary constraint indicators. The reference $\pi_{\rm ref}$ is the supervised model. The intended optimization problem is

$$\max_\theta\ \mathbb E_{q,y}[r(q,y)]-\beta\,\mathbb E_q[D_{\rm KL}(\pi_\theta(\cdot\mid q)\Vert\pi_{\rm ref}(\cdot\mid q))]$$

$$\text{subject to}\quad \mathbb E_{q,y}[c_i(q,y)]\ge b_i,\qquad y\sim\pi_\theta(\cdot\mid q).$$

The paper uses five indicators covering format, execution, length and proportions of the response devoted to the answer and SQL. Here the output is a single short equation. We replace the length and proportion requirements with a check for direct answer shortcuts. Each target is $b_i=0.95$, following the paper.

| Indicator | Event |
| --- | --- |
| `valid` | The equation passes the bounded parser and solver checks. |
| `unique` | It has exactly one solution in $D$, irrespective of the reference answer. |
| `setup` | It passes the verifier and the reduced members are not simply $x$ and a constant in either order. |

These indicators use no reference equation. A unique solution implies validity, so the validity constraint is redundant at equal thresholds. Its separate multiplier can still change training by distinguishing an invalid response from a valid equation with no admissible root.

The setup check also rejects a legitimate isolated calculation such as $x=6+12$, and accepts unrelated equations like $x+1=19$. The corpus validator counts isolated references in each split. The optional `--supervise-form` ablation replaces the setup indicator with form agreement. That changes the problem substantially because a 95% form target implies at least 95% accuracy whenever the constraint is satisfied.

### One adaptive update

1. Sample four equations for each of two training prompts under $\pi_{\theta_k}$. The [reward function](cm/equations/rewards.py) assigns each completion

$$R_k(q,y)=r(q,y)+\sum_i\lambda_{k,i}(c_i(q,y)-b_i).$$

2. TRL applies one GRPO optimizer step with group normalization and a separate KL penalty. Group centering cancels the constant offset $-\sum_i\lambda_{k,i} b_i$. A group with identical rewards supplies no relative preference signal. GRPO is a surrogate update, so the raw Lagrangian and the optimized loss are distinct.
3. After the optimizer step, draw eight training prompts uniformly with replacement. Generate one fresh sample per prompt under $\pi_{\theta_{k+1}}$. The [callback](cm/equations/train.py) uses a separate random stream. Let $\widehat c_{k+1,i}$ be the mean of the corresponding raw indicators.
4. Take a projected dual descent step as in Algorithm 1.

$$\lambda_{k+1,i}=\max\{0,\lambda_{k,i}+\eta_\lambda(b_i-\widehat c_{k+1,i})\}.$$

The sign follows from minimizing the Lagrangian in the nonnegative multipliers. A shortfall increases the weight. A surplus decreases it. With only eight draws the estimates are noisy. The targets apply to expectations and do not guarantee a per-batch or held-out success rate.

### Experimental choices

The following values belong to this implementation. Chen et al. use VERL and Qwen2.5-Coder for SQL. We use TRL and Qwen2.5-Math-7B-Instruct with LoRA on the query and value projections.

| Setting | Value |
| --- | --- |
| SFT | 2 epochs, learning rate $10^{-4}$, equation and end-token loss |
| GRPO | 96 steps, learning rate $5\times10^{-6}$, temperature 1, 48 new tokens |
| KL coefficient | $\beta=0.04$ |
| Initial weights | 0 for ordinary GRPO, 0.25 each for fixed and adaptive |
| Dual learning rate | $\eta_\lambda=0.05$ for adaptive, 0 otherwise |

The SFT adapter is merged into the frozen backbone before each GRPO run. A new LoRA adapter starts with zero output. Disabling it recovers the SFT reference for KL estimation. The comparison matches optimizer steps. The extra sampling in the adaptive arm increases its computational cost.

## Evaluation protocol

Keep all variants of a source exercise in one split. The corpus validator checks group IDs, duplicate question text and reference forms across splits. It cannot detect all paraphrases, shared templates or prior exposure to public exams during pretraining.

Use validation for model selection. Lock the references, training settings and evaluation rules before evaluating the held-out test split. Decode one greedy prediction per question for each policy. Training constraint rates describe a sampling policy and can differ from greedy evaluation rates.

For each seed and metric, count paired gains $G$ and losses $L$ of the adaptive policy relative to a comparator on the same $N$ questions. The difference in empirical rates is $(G-L)/N$. Report per-seed results and inspect changes by problem family. The [comparison script](cm/equations/compare.py) gives descriptive counts. A single seed or repeated questions from one exercise do not establish statistical significance.

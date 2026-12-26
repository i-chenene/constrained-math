# From ConstrainedSQL to equations

The research question is whether learning constraint weights improves agreement with reference equations on held-out French word problems. Claude produced the original references. A targeted review of the test inequalities amended three of them. The primary comparison is adaptive versus fixed weights. Execution accuracy is the task reward. Agreement with the annotated equation is a separate outcome.

The starting point is [Chen et al., *ConstrainedSQL* (2025), equations (2)–(4), Algorithm 1 and Section 4](https://arxiv.org/html/2511.09693v1). This is an adaptation to a different task. The numerical results and theoretical guarantees in that paper do not establish feasibility, convergence or performance for this implementation.

## What the verifier can establish

### Single equations with a positive integer answer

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

### Systems, inequalities and exact fractions

The [extended verifier](cm/equations/relations.py) accepts a conjunction of relations, separated by semicolons. It parses decimal digits as exact rationals. For example, `0.3x=1` has the exact solution $10/3$. A divisor that vanishes excludes a candidate even if it cancels algebraically.

The domain matters. Over the reals, $2x<6$ and $x\leq 2$ differ. Over the integers they define the same set. The execution reward requires equality of the **entire solution set** in the declared domain. An equation picking just one member of an interval fails this test.

- For one variable, intersect the sets satisfying each relation with its declared domain, excluding poles. The numerator and denominator of a rational inequality must each have degree at most two.
- For up to four variables, eliminate linear equalities. If one free parameter remains, solve the remaining quadratic constraints in that parameter or enumerate a bounded integer range of at most 1,024 values. Substitute candidates into the original relations and check each variable’s domain. The verifier rejects unresolved families and general multivariate inequalities.
- A form match allows reordering the relations, swapping equality sides and reversing the direction of an inequality when swapping its sides. Guided scoring fixes variable names. Similar systems obtained by adding equations together need a separate reference. For systems with divisors, the check conservatively compares the stored divisor expressions.

For example, the following training row declares two unknowns. One JSON object occupies one line.

```json
{"group":"example-1","split":"train","question":"Deux nombres ont pour somme 10 et pour différence 3. Quels sont-ils ?","variables":{"x":"le plus grand","y":"le plus petit"},"domain":{"x":"real","y":"real"},"equations":["x+y=10","x-y=3"],"answer":"x=13/2, y=7/2"}
```

Use `real`, `integer`, `positive integer` or `nonnegative integer` with optional bounds such as `integer, 0 <= x <= 20`. A missing domain defaults to the reals for extended rows. A single variable accepts a fraction as a string, a bound such as `x < 3`, or multiple solutions such as `x=-2 or x=2`. The original `equation` plus integer `answer` format keeps its positive-integer semantics.

Training and guided evaluation include variable descriptions and domains. Only supply information given in the question. A bound inferred by solving the problem would leak the answer. Keep subquestions separate and assign all variants of an exercise to one group and one split. Pending annotations and empty solution sets are excluded from training.

Unguided evaluation supplies the French statement and a generic format instruction. The verifier tries all bijections between predicted and annotated variable names, at most $4!=24$. It saves one mapping, prioritizing form agreement and then solution agreement. A different number of unknowns fails. This permits consistent renaming but cannot distinguish a swap in the intended meaning of two unlabeled variables. Both modes use the annotated domains during scoring. The unguided score therefore measures the relations under those domains. It does not measure whether the model inferred the domains independently.

For the two test items where the comparison holds throughout the stated domain, a prediction repeating the bounds alone can score as correct. Form agreement requires the price comparison. Both the comparison alone and its conjunction with the explicit bounds are accepted reference forms.

```sh
uv run --locked --no-default-groups python -m cm.equations --solve "x+y=10;x-y=3"
uv run --locked --no-default-groups python -m cm.equations --solve "2x<6" --domain "x:nonnegative integer"
uv run --locked --no-default-groups python -m cm.equations.coverage
```

The last command checks the draft systems against the local solvability report using real variables and the bounds written in the drafts. It records disagreements and unsupported cases in `outputs/equations/coverage.json`. Both calculations use SymPy. Agreement measures consistency between the two implementations and says nothing about the fit to the French text. The audit never creates training labels.

## Training objective

Let $q$ denote a problem, $y$ a generated equation, $r$ the correct-answer indicator and $c_i$ binary constraint indicators. The reference $\pi_{\rm ref}$ is the supervised model. The intended optimization problem is

$$\max_\theta\ \mathbb E_{q,y}[r(q,y)]-\beta\,\mathbb E_q[D_{\rm KL}(\pi_\theta(\cdot\mid q)\Vert\pi_{\rm ref}(\cdot\mid q))]$$

$$\text{subject to}\quad \mathbb E_{q,y}[c_i(q,y)]\ge b_i,\qquad y\sim\pi_\theta(\cdot\mid q).$$

The paper uses five indicators covering format, execution, length and proportions of the response devoted to the answer and SQL. Here the output is a short mathematical model. We replace the length and proportion requirements with a check for direct answer shortcuts. Each target is $b_i=0.95$, following the paper.

| Indicator | Event |
| --- | --- |
| `valid` | The equation passes the bounded parser and solver checks. |
| `solved` | A unique positive integer solution in the original task, or a nonempty solution set in the extended task. The report retains `unique` as a separate diagnostic. |
| `setup` | At least one relation requires more than comparing an isolated variable with a constant. |

These indicators use no reference equation. Solvability implies validity, so the validity constraint is redundant at equal thresholds. Its separate multiplier can still change training by distinguishing an invalid response from a valid equation with no admissible root.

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
| GRPO | 96 steps, learning rate $5\times10^{-6}$, temperature 1, at most 128 new tokens |
| KL coefficient | $\beta=0.04$ |
| Initial weights | 0 for ordinary GRPO, 0.25 each for fixed and adaptive |
| Dual learning rate | $\eta_\lambda=0.05$ for adaptive, 0 otherwise |

The SFT adapter is merged into the frozen backbone before each GRPO run. A new LoRA adapter starts with zero output. Disabling it recovers the SFT reference for KL estimation. The comparison matches optimizer steps. The extra sampling in the adaptive arm increases its computational cost.

## Evaluation protocol

Keep all variants of a source exercise in one split. The corpus validator checks group IDs, duplicate question text and reference forms across splits. It cannot detect all paraphrases, shared templates or prior exposure to public exams during pretraining.

Use validation for model selection. Lock the references, training settings and evaluation rules before evaluating the held-out test split. Decode one greedy prediction per question, policy and prompt mode. Report the two modes separately. Training constraint rates describe a sampling policy and can differ from greedy evaluation rates.

For each seed and metric, count paired gains $G$ and losses $L$ of the adaptive policy relative to a comparator on the same $N$ questions. The difference in empirical rates is $(G-L)/N$. Report per-seed results and inspect changes by problem family. The [comparison script](cm/equations/compare.py) gives descriptive counts. A single seed or repeated questions from one exercise do not establish statistical significance.

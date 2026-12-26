# ConstrainedMath

I started ConstrainedMath after reading Weiqin Chen et al.’s [*ConstrainedSQL*](https://arxiv.org/abs/2511.09693). They train a model to turn a question into a SQL query. I wanted to try their approach on a problem I could check with a symbolic solver. Could I give a model a maths problem in French and get back the equation I’d write down to solve it?

To find out, we’re building our own dataset from past *brevet* papers in the APMEP archives. The *brevet* is the exam students take at the end of middle school in France. For each problem we pick, we write down the equation we’d use to solve it and the answer we expect.

Here’s a made-up example to give you an idea.

> Un père a 42 ans et son fils a 12 ans. Dans combien d’années le père aura-t-il exactement le double de l’âge de son fils ?

If $x$ is the number of years we have to wait, I want the model to give me

$$42+x=2(12+x)$$

Then I can let SymPy solve it.

$$x=18$$

What I like about this example is that $x$ shows up twice. Both of them get older, and it’s the son’s age **in $x$ years** that we need to double. If I only check the final answer, a model that writes `x=18` gets exactly the same reward. So how do I reward it for setting up the equation in the first place?

## What I took from ConstrainedSQL

In ConstrainedSQL, the model gets a reward when running its query returns the right result. The authors also track constraints, like whether the query runs at all. Each constraint has its own Lagrange multiplier. If the model keeps missing a target, that multiplier goes up.

In my [first experiment](TOKEN_BUDGET.md), I used that rule to put a budget on the average number of tokens a model spent solving arithmetic problems. Here, SymPy plays the role of the SQL engine. I can solve the equation to check the answer and compare the two sides with the quantities in a human annotation.

## What counts as a good equation?

All four predictions below give $x=18$. Only two express the two ages in the same way as the reference.

| Prediction | Correct answer | Same two quantities | Same arithmetic tree |
| --- | :---: | :---: | :---: |
| $2(12+x)=x+42$ | Yes | Yes | Yes |
| $42+x=24+2x$ | Yes | Yes | No |
| $x+1=19$ | Yes | No | No |
| $x=18$ | Yes | No | No |

I compare the two sides as exact rational functions, including the values where each side is undefined. They can appear in either order. This accepts expanding a product or factoring a sum. Moving a term across the equals sign changes the quantities being compared, so I can supply another reference for that case.

The distinction matters when interpreting the results. A mismatch can be a legitimate reformulation, and matching a reference doesn’t prove the model understood the text. The [method and limitations](METHODS.md) spell out the checks.

## CPU demo

You can try the example on CPU with [uv](https://docs.astral.sh/uv/) and Python 3.11 on Windows or Linux x86-64. Run these from the root of the repo.

```sh
uv run --locked --no-default-groups python -m cm.equations
uv run --locked --no-default-groups python -m cm.equations "Un père a 42 ans et son fils a 12 ans. Dans combien d'années le père aura-t-il exactement le double de l'âge de son fils ?"
```

The CPU demo picks the closest of 12 sentence templates and plugs the numbers into the corresponding equation. It covers ages, rectangles, sharing a treasure and rental prices.

I tried it on 128 synthetic problems and it got every equation right. That sounds pretty good until you look at the questions. There are only four ways of phrasing them. When I tried 12 hand-written problems with things like extra numbers or the same information in a different order, it got 3 right.

| CPU demo | Matching equation | Correct answer |
| --- | ---: | ---: |
| Synthetic validation | 128/128 | 128/128 |
| Hand-written problems | 3/12 | 3/12 |

```sh
uv run --locked --no-default-groups python -m cm.equations.evaluate
uv run --locked --no-default-groups python -m cm.equations.evaluate --split challenge
uv run --locked --no-default-groups python -m unittest discover -s tests
```

## How we’re building our dataset

We keep one problem per line in a UTF-8 file called `brevet.jsonl`. Here’s how we’d annotate the example above.

```json
{"group":"demo-ages-01","split":"train","question":"Un père a 42 ans et son fils a 12 ans. Dans combien d’années le père aura-t-il exactement le double de l’âge de son fils ?","equation":"42+x=2*(12+x)","answer":18,"family":"ages","unknown":"années à attendre","source":"exemple personnel"}
```

Only `question` goes into the prompt, so it needs to make sense on its own. If a length is given in a diagram or a previous question, I include it in the text.

- `group` identifies the original exercise. All its variants stay together in one `split` (`train`, `validation` or `test`).
- `equation` is the equation before solving it. I use `x` for the quantity the question asks for, integers and `+ - * / ( )`.
- `answer` is a JSON number. For now I stick to equations with a single positive integer solution and degree at most two after clearing the denominators. The solver excludes values that would cause a division by zero.
- `family`, `unknown` and `source` are optional. I use them to record the topic, what $x$ stands for and where to find the exercise (URL, exam session, page and question).
- `alternatives` optionally lists other accepted equations for the same unknown. For example, a sharing problem annotated with `240/x-240/(x+4)=5` could also accept `240/x=240/(x+4)+5`. The first equation is the supervised target.

```sh
uv run --locked --no-default-groups python -m cm.equations.corpus brevet.jsonl
```

This flags duplicate questions, exercises or equations that appear in more than one split, and answers that disagree with the solver. I still have to read the question to check that I wrote the right equation.

## Training and evaluation

Does learning the constraint weights help more than keeping them fixed? I compare five policies on the same questions. The three GRPO runs each start from the same supervised model and run for 96 optimizer steps.

| Policy | Training objective |
| --- | --- |
| `base` | Qwen2.5-Math-7B-Instruct as released |
| `sft` | Two epochs of LoRA supervision on the reference equation and end token |
| `grpo` | Reward 1 for the right solution, 0 otherwise |
| `fixed` | Same reward with three constraint weights fixed at 0.25 |
| `adaptive` | Same initial weights, updated after each step using fresh generations |

All GRPO runs use a KL penalty relative to the supervised model. Following [Algorithm 1 and Section 4 of ConstrainedSQL](https://arxiv.org/html/2511.09693v1), the adaptive run targets a 95% success rate for each indicator. I use three checks suited to short equations. Can the verifier process the equation? Does it have a unique positive integer solution? Does it avoid reducing each side directly to $x$ and a constant?

The last check is deliberately weak. It catches `x=18` but lets `x+1=19` through. This makes the separate evaluation against human annotations important.

### The primal-dual algorithm

Here’s how I adapt [Algorithm 1 from ConstrainedSQL](https://arxiv.org/html/2511.09693v1#S3) to equations. For a problem $q$ and a generated equation $y$, let $r(q,y)$ be 1 if SymPy finds the expected answer as the unique positive integer solution, and 0 otherwise. Each of the three checks above gives a binary indicator $c_i(q,y)$ with target $b_i=0.95$.

I start from the supervised policy $\pi_{\theta_0}=\pi_{\mathrm{ref}}$ and set each multiplier to $\lambda_{0,i}=0.25$. Each training step has two parts.

**1. Update the model.** At step $k$, I sample four equations per problem and score each one using the current multipliers.

$$R_k(q,y)=r(q,y)+\sum_{i=1}^{3}\lambda_{k,i}\bigl(c_i(q,y)-b_i\bigr)$$

With the multipliers fixed, the objective is the expected score minus a KL penalty relative to the supervised policy.

$$\mathcal L(\theta,\lambda_k)=\mathbb E_{q}\left[\mathbb E_{y\sim\pi_\theta(\cdot\mid q)}[R_k(q,y)]-\beta D_{\mathrm{KL}}\bigl(\pi_\theta(\cdot\mid q)\Vert\pi_{\mathrm{ref}}(\cdot\mid q)\bigr)\right]$$

GRPO compares the four scores within each group to estimate an ascent direction. I use $\beta=0.04$ and take one AdamW step, passing the negative direction because the optimizer minimizes a loss.

$$\widehat g_k=\widehat{\nabla}_{\theta}^{\mathrm{GRPO}}\mathcal L(\theta_k,\lambda_k),\qquad \theta_{k+1}=\operatorname{AdamWStep}(\theta_k,-\widehat g_k)$$

**2. Update the multipliers.** I draw eight training problems with replacement and generate one fresh equation for each using the **updated** policy. For each constraint, I measure how often it holds.

$$\widehat c_{k+1,i}=\frac{1}{8}\sum_{j=1}^{8}c_i(q_j,y_j),\qquad y_j\sim\pi_{\theta_{k+1}}(\cdot\mid q_j)$$

I then take a projected gradient step on the dual variables.

$$\lambda_{k+1,i}=\max\bigl\{0,\ \lambda_{k,i}+\eta_\lambda(b_i-\widehat c_{k+1,i})\bigr\},\qquad \eta_\lambda=0.05$$

For example, if only six of the eight equations have a unique positive integer solution, that multiplier goes from $0.25$ to $0.25+0.05(0.95-6/8)=0.26$. On the next step, that check carries a little more weight. The 95% target applies to the expected success rate across problems and generations.

### Running the comparison

The [Slurm script](scripts/equations.sbatch) trains each adapter and evaluates it on the validation split. Run it from the repo root with uv, a CUDA 12.8 compatible driver and access to the packages and model weights, either online or cached. Adjust the GPU request to match your cluster.

```sh
sbatch scripts/equations.sbatch brevet.jsonl 42
```

The script needs at least two training examples and one validation example to run. Keep each seed folder intact. The GRPO adapters depend on the sibling `sft/` adapter. The report in `outputs/equations/runs/<seed>/comparison-validation.json` counts how often the adaptive model gains or loses a correct prediction against each other policy. Use a fresh seed for another run. The exam dataset and trained adapters aren’t included in this repo.

### Trying an adapter

The first command runs the age problem through the SFT adapter on GPU. The second evaluates it on the held-out test split. Keep that split for the final comparison after choosing the training settings on validation.

```sh
uv run --locked python -m cm.equations --adapter outputs/equations/runs/42/sft "Un père a 42 ans et son fils a 12 ans. Dans combien d'années le père aura-t-il exactement le double de l'âge de son fils ?"
uv run --locked python -m cm.equations.evaluate --adapter outputs/equations/runs/42/sft --data brevet.jsonl --split test
```

### Checking the training code on CPU

The smoke test uses the full training dependencies and a tiny randomly initialized Qwen. It gives the model a vocabulary of whole equations so even a random policy can produce different rewards. It checks gradients, parameter changes, the frozen reference and adapter reloads over two steps per stage.

```sh
uv run --locked python -m cm.equations.smoke
```

# ConstrainedMath

I started ConstrainedMath after reading Weiqin Chen et al.’s paper [*ConstrainedSQL: Training LLMs for Text2SQL via Constrained Reinforcement Learning*](https://arxiv.org/abs/2511.09693). They train a model to turn a question into a SQL query. What I wanted to try was pretty similar. Could I give a model a maths problem in French and get back the equation I’d write down to solve it?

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

That’s the training rule I borrowed from ConstrainedSQL. In my [first experiment](TOKEN_BUDGET.md), I used it to put a budget on the average number of tokens a model spent solving arithmetic problems. Here, SymPy plays the role of the SQL engine. I can check the answer by solving the equation, then separately check whether the model kept the operations in the original problem.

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

I track whether I can parse the equation, whether it has a unique positive integer solution, whether that solution is right and whether the equation matches the structure of the reference.

For example, `2*(x+12)=x+42` counts as a match. You can swap sides or change the order of the operands in a sum or product. Expanding the right side to get `42+x=24+2*x` is perfectly fine mathematically, but the current check will reject it. That’s one limitation I’ll have to keep in mind when I look at the model’s mistakes.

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

```sh
uv run --locked --no-default-groups python -m cm.equations.corpus brevet.jsonl
```

This flags duplicate questions, exercises or equations that appear in more than one split, and answers that disagree with the solver. I still have to read the question to check that I wrote the right equation.

## Training and evaluation

The idea is to see whether adding constraints helps the model write better equations on problems it hasn’t seen. Both GRPO runs start from the same LoRA adapter so we can compare them on the same questions.

- `sft` fine-tunes Qwen2.5-Math-7B-Instruct with LoRA for two epochs. The loss covers only the equation and the end of the response.
- `grpo` trains for 96 steps. It gets a reward of 1 if solving the generated equation gives the right answer and 0 otherwise.
- `adaptive` runs for the same 96 steps with three extra constraints. The targets are 95% valid equations, 90% with a unique positive integer solution and 85% matching the reference structure. Each weight goes up when the batch falls short of its target and down when it exceeds it, with a lower bound of zero.

### Running the comparison

The [Slurm script](scripts/equations.sbatch) trains each adapter and evaluates it on the validation split. Run it from the repo root with uv, a CUDA 12.8 compatible driver and access to the packages and model weights, either online or cached. Adjust the GPU request to match your cluster.

```sh
sbatch scripts/equations.sbatch brevet.jsonl 42
```

The script needs at least two training examples and one validation example to run. The adapters and reports go to `outputs/equations/runs/<seed>/<stage>`. Use a fresh seed for another run. The exam dataset and trained adapters aren’t included in this repo.

### Trying an adapter

The first command runs the age problem through the SFT adapter on GPU. The second evaluates it on the held-out test split. Keep that split for the final comparison after choosing the training settings on validation.

```sh
uv run --locked python -m cm.equations --adapter outputs/equations/runs/42/sft "Un père a 42 ans et son fils a 12 ans. Dans combien d'années le père aura-t-il exactement le double de l'âge de son fils ?"
uv run --locked python -m cm.equations.evaluate --adapter outputs/equations/runs/42/sft --data brevet.jsonl --split test
```

### Checking the training code on CPU

The smoke test uses the full training dependencies and a tiny randomly initialized Qwen. It runs two steps per stage and reloads each adapter.

```sh
uv run --locked python -m cm.equations.smoke
```

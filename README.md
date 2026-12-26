# ConstrainedMath

I started this project after reading Weiqin Chen et al.’s [*ConstrainedSQL*](https://arxiv.org/abs/2511.09693). They train a model to turn a question into a SQL query and check the result by running it. I wanted to try the same idea with maths. Can a model read a problem in French and write the equation I’d use to solve it?

Here’s a simple example.

> Un père a 42 ans et son fils a 12 ans. Dans combien d’années le père aura-t-il exactement le double de l’âge de son fils ?

Let $x$ be the number of years we have to wait. Both ages increase by $x$, so I want the model to write

$$42+x=2(12+x)$$

SymPy solves the equation and gives $x=18$. We can check it by hand. In 18 years, the father will be 60 and his son will be 30.

## Why checking the answer isn’t enough

Suppose the model gives me $x+1=19$. SymPy still returns 18. If I give the model one point for getting the right answer, what reason does it have to write the equation about the two ages?

I use two separate checks. First, does the equation give the right answer? Second, do its two sides represent the quantities in the reference equation?

| Prediction | Correct answer | Same two quantities |
| --- | :---: | :---: |
| $42+x=2(12+x)$ | Yes | Yes |
| $42+x=24+2x$ | Yes | Yes |
| $x+1=19$ | Yes | No |
| $x=18$ | Yes | No |

The second row works because $2(12+x)=24+2x$ for **every** value of $x$. The third row has the same solution, but neither side tells me anything about the ages.

This check has a limit too. Moving $x$ to the right gives $42=24+x$. It’s a valid rearrangement, but the left side now represents the father’s age today. I can include it as another accepted equation when annotating the problem.

## What I borrowed from ConstrainedSQL

How much should each constraint count? I use three yes-or-no checks during training.

1. Can the verifier read the equations or inequalities?
2. Do they give an admissible solution? For the age problem I require one positive integer. An inequality can give a whole interval.
3. Does the model do more than state the answer directly?

For example, $2x<6$ gives $x<3$ over the reals. If $x$ counts people, the possible values are 0, 1 and 2, assuming zero is allowed. I check the whole solution set in the stated domain.

I want each check to pass on at least 95% of responses on average. Each has a weight $\lambda_i$, called a Lagrange multiplier. I start all three at $0.25$ and follow the two steps in [Algorithm 1 of ConstrainedSQL](https://arxiv.org/html/2511.09693v1#S3).

**1. Update the model.** For the same problem, I ask the model to generate four equations. Each gets a score

$$R=r+\sum_{i=1}^{3}\lambda_i(c_i-0.95)$$

Here $r$ is 1 for the right answer and 0 otherwise. Each $c_i$ is 1 if the equation passes check $i$ and 0 if it fails. The training algorithm, GRPO, compares the four scores to encourage the higher-scoring responses.

Compare the first and last rows of the table. Both get the right answer and pass the first two checks. Only the first passes the third. Everything else cancels out, so the equation about the ages scores exactly $\lambda_3$ more than $x=18$.

**2. Update the weights.** I use the updated model to generate eight fresh responses. For each check, I measure the fraction $p_i$ that pass and adjust its weight.

$$\lambda_i^{\text{new}}=\max\bigl(0,\lambda_i+0.05(0.95-p_i)\bigr)$$

If six out of eight responses pass the third check, the gap is $0.95-0.75=0.20$. I take a small step of $0.05$ times that gap. The weight goes from $0.25$ to $0.26$. If all eight pass, the weight goes down. The maximum keeps it from going below zero.

The useful thing to notice is that the 95% target cancels out when you compare two scores at the same step. It matters when you update the weights for the **next** step.

## What I want to find out

The third check catches $x=18$, but $x+1=19$ still passes all three. That’s why I measure agreement with human annotations separately. **Does adjusting the weights help the model write equations that better reflect the problem?**

We’re building our own dataset from past *brevet* papers in the APMEP archives. The *brevet* is the exam students take at the end of middle school in France. For each problem, we specify what $x$ represents, write a reference equation and check its solution. Variants of the same exercise stay in the same split.

I fine-tune Qwen2.5-Math-7B-Instruct on our examples, then use that same model as the starting point for three runs. One rewards only the correct answer, one keeps the weights fixed at $0.25$, and one updates them.

The fixed weights run is the key comparison. If I only compared the adaptive model with the one rewarded for correct answers, I couldn’t tell whether any improvement came from adding the checks or from learning their weights.

## The dataset

I collected 2,792 *brevet* papers from 1951 to 2026 and kept 841 problems that you have to turn into an equation, a system or an inequality. The statements are copied word for word from the LaTeX sources. 840 of them are annotated, and 745 are ready for training.

```
python -m scripts.brevet                       # run every stage, from the download to the statistics
python -m scripts.brevet build statistics      # or only some of them
python -m unittest discover tests
```

| Stage | What it does |
| --- | --- |
| `crawl`, `download` | List the papers and fetch the missing files, one request at a time |
| `exercises` | Read the LaTeX and cut each paper into exercises and questions |
| `filtering` | Suggest which exercises to read |
| `build` | Extract the selected questions, merge duplicates and group variants into families |
| `solvability` | Solve draft equations with SymPy to find inconsistent statements |
| `annotate` | Check the annotations and copy them into the dataset |
| `splits` | Write the training file with its train, validation and test splits |

The problems are in `data/processed/dataset.jsonl`. `provenance.jsonl`, next to it, gives the source file, the line numbers and the family of each problem. All the questions of a family go in the same split.

`training.jsonl` is the file to pass to `--data`. The test split contains the problems whose answer is confirmed by a published correction. I drew 15% of the others for validation, separately for each type of problem, and left out 42 that were too close to a test problem.

| Type | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| System | 253 | 45 | 24 |
| Linear equation | 188 | 33 | 61 |
| Quadratic equation or higher | 25 | 4 | 21 |
| Inequality | 65 | 11 | 15 |
| Total | 531 | 93 | 121 |

The evaluation gives one score per type, and that’s how to read it. The test problems all date from 2008 or later, and 31 of them describe a sequence of operations on a number, against 5 in the training split.

To train on Google Colab, upload `scripts/colab.ipynb`, choose an A100 GPU and run every cell. The notebook asks once for an archive with the committed code and the training file, which this command creates.

```
git -c core.autocrlf=false archive --format=zip --prefix=data/processed/ --add-file=data/processed/training.jsonl --prefix= -o data/colab/constrained-math.zip HEAD cm experiment.toml pyproject.toml uv.lock
```

A model (Claude) selected the problems and wrote the annotations: the meaning and domain of each unknown, the equations, and the full solution set. I accepted them without checking them one by one, so they aren’t independent human labels. For 130 problems, the published corrections allow a comparison. They give the same answer in 123 cases. In the other seven, the correction contains a slip, uses a different number from the statement, or writes a strict inequality where the question allows equality.

The `data` folder isn’t in this repository. APMEP asks for the authors’ permission before anyone redistributes their LaTeX files, and commercial use isn’t allowed. The checks and limitations are in `reports/rapport_dataset.md`, in French, which stays local too because Git ignores it.

[Mathematical details and limitations](METHODS.md) · [Equation verifier](cm/equations/algebra.py) · [Reward update](cm/equations/rewards.py) · [Earlier experiment on token budgets](TOKEN_BUDGET.md)

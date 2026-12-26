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

The third check catches $x=18$, but $x+1=19$ still passes all three. That’s why I also measure agreement with the reference equations Claude wrote. **Does adjusting the weights help the model write equations that better reflect the problem?**

We’re building our own dataset from past *brevet* papers in the APMEP archives. The *brevet* is the exam students take at the end of middle school in France. For each problem, we specify what $x$ represents, write a reference equation and check its solution. Variants of the same exercise stay in the same split.

I fine-tune Qwen2.5-Math-7B-Instruct on our examples, then use that same model as the starting point for three runs. One rewards only the correct answer, one keeps the weights fixed at $0.25$, and one updates them.

The fixed weights run is the key comparison. If I only compared the adaptive model with the one rewarded for correct answers, I couldn’t tell whether any improvement came from adding the checks or from learning their weights.

I train with the unknowns and their domains in the prompt. Then I give each model the same problems twice.

| Evaluation | What Qwen sees |
| --- | --- |
| Guided | The French problem, what each unknown means and its domain |
| Unguided | The French problem and the output instructions. Qwen chooses the unknowns. |

In both cases, the verifier uses the annotated domains to check the answer. In the unguided run it also tries renaming the unknowns, so choosing $t$ instead of $x$ is fine. This tests how well the model writes the relations without hints. It still leaves domain selection to the verifier.

## The dataset

I collected 2,792 *brevet* papers from 1951 to 2026 and kept 841 problems that you have to turn into an equation, a system or an inequality. The statements come from the LaTeX sources. Claude annotated 840 of them. The final split contains 745 problems, including 531 for training.

These commands use the local selection and annotation files in `data/annotations/`. The downloads alone can’t reproduce the selection.

```
python -m scripts.brevet                       # run every stage, from the download to the statistics
python -m scripts.brevet build splits statistics     # rebuild and restore saved annotations
python -m scripts.brevet annotate splits statistics  # after editing the annotations
python -m unittest discover tests
```

| Stage | What it does |
| --- | --- |
| `crawl`, `download` | List the papers and fetch the missing files, one request at a time |
| `exercises` | Read the LaTeX and cut each paper into exercises and questions |
| `filtering` | Suggest which exercises to read |
| `build` | Extract the selected questions, merge duplicates, group variants and restore saved annotations |
| `solvability` | Solve draft equations with SymPy to find inconsistent statements |
| `annotate` | Check the annotations and copy them into the dataset |
| `splits` | Write the training file with its train, validation and test splits |

The problems are in `data/processed/dataset.jsonl`. `provenance.jsonl`, next to it, gives the source file, the line numbers and the family of each problem. All the questions of a family go in the same split.

`training.jsonl` is the file to pass to `--data`. I reserved problems whose answers agreed with published corrections for testing. I left out 42 related problems to keep their groups out of training and validation. I then set aside about 15% of the rest for validation, separately for each type of problem.

| Type | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| System | 253 | 45 | 24 |
| Linear equation | 188 | 33 | 61 |
| Quadratic equation or higher | 25 | 4 | 21 |
| Inequality | 65 | 11 | 15 |
| Total | 531 | 93 | 121 |

The evaluation gives one score per type, and that’s how to read it. The test problems all date from 2008 or later, and 31 of them describe a sequence of operations on a number, against 5 in the training split.

### Where the labels come from

Claude selected the problems and wrote the annotations. There was no independent human review of all 840 labels. The original comparison with published corrections recorded the same answer in 123 of 130 comparable cases. That checks the answer, which can still leave some of the reasoning out.

For example, one question asks « Pour une commande de 35 à 50 maillots, indiquer l'entreprise qui propose le tarif le plus avantageux. » The inequality $900+50x<80x$ holds from 31 shirts onwards. The question only covers $35\leq x\leq50$, so the second supplier wins over that whole range.

A second pass over the 15 test inequalities led to [three corrections](scripts/brevet/annotate.py). Two restore bounds given in the question. The third compares a membership plan with both competing offers. It is strictly cheaper for 6 to 19 downloads and ties the premium plan at 20. The original Claude rows stay unchanged.

## Running the experiment

Upload `scripts/colab.ipynb` to Google Colab, choose an A100 GPU and run every cell. The notebook asks for an archive with the committed code and training file. Create the `data/colab` directory first if needed.

```
git -c core.autocrlf=false archive --format=zip --prefix=data/processed/ --add-file=data/processed/training.jsonl --prefix= -o data/colab/constrained-math.zip HEAD cm experiment.toml pyproject.toml uv.lock
```

The notebook uses seeds 42, 43 and 44. It saves each completed stage to Drive and keeps separate results for each combination of code, data and training settings. Set `REIMPORTER = True` once to upload a new archive. Keep `TEST = False` until you have chosen your settings on validation.

For a single evaluation, use `python -m cm.equations.evaluate --base --data data/processed/training.jsonl --split validation --mode unguided`. Change `unguided` to `guided` for the other prompt, or replace `--base` with `--adapter PATH` for a trained model.

The `data` folder isn’t in this repository. APMEP asks for the authors’ permission before anyone redistributes their LaTeX files, and commercial use isn’t allowed. The checks and limitations are in `reports/rapport_dataset.md`, in French, which stays local too because Git ignores it.

[Mathematical details and limitations](METHODS.md) · [Equation verifier](cm/equations/algebra.py) · [Reward update](cm/equations/rewards.py) · [Earlier experiment on token budgets](TOKEN_BUDGET.md)

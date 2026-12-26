"""Stage 10: the training file, with its train, validation and test splits.

    python -m cm.equations.corpus data/processed/training.jsonl     check it with the training loader

Only the annotations that cm/equations/corpus.py accepts are used: one question, a nonempty answer.

test         the answer is confirmed by a published correction
validation   15 % of the other problems, for each type of problem
train        the rest

A group holds the variants of one exercise and the problems that share an equation. It never spans
two splits. An unconfirmed problem in the same group as a test problem is therefore left out.

"family" is the type of the problem, because evaluate.py reports one score per "family".
"""
import hashlib
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from sympy import Poly, fraction, together

from cm.equations.corpus import load_corpus, validate_models

from .algebra import relations
from .build import ANNOTATED, DATASET, PROVENANCE
from .common import ANNOTATIONS, PROCESSED, read_jsonl, write_jsonl
from .dedup import Groups

TRAINING = PROCESSED / "training.jsonl"
CORRECTIONS = ANNOTATIONS / "corrections.jsonl"
SHARE = 0.15
SEED = 42


def alternatives(row):
    """Accept an explicit restatement of the given bounds in these comparisons."""
    bounds = {
        "2023-brevet-metro-pro-sept-23-fh-ex3": "35<=x<=50",
        "2025-brevet-metropole-pro-26-06-2025-dv-ex3": "x>8",
    }
    if row["id"] in bounds:
        return [";".join([*row["equations"], bounds[row["id"]]])]
    return []


def forms(row):
    """The keys the loader uses to recognise an equation, or None if it refuses the row."""
    if row["annotation_status"] != "annotated" or isinstance(row["answer"], list):
        return None
    keys = {}
    try:
        validate_models({**row, "alternatives": alternatives(row)}, "train", keys)
    except ValueError:
        return None
    return list(keys)


def kind(row):
    if row["category"] != "équation":
        return row["category"]
    degree = 0
    for relation in (r for text in row["equations"] for r in relations(text)):
        numerator = fraction(together(relation.lhs - relation.rhs))[0]
        degree = max(degree, Poly(numerator, *numerator.free_symbols).total_degree())
    return "équation du premier degré" if degree == 1 else "équation du second degré ou plus"


def groups(families, keys):
    """One group per problem: same family, or same equation."""
    joined, first = Groups(len(families)), {}
    for i, (family, own) in enumerate(zip(families, keys)):
        for key in [("family", family), *(("form", k) for k in own)]:
            joined.join(first.setdefault(key, i), i)
    return [families[joined.find(i)] for i in range(len(families))]


def assign(names, kinds, confirmed, share=SHARE, seed=SEED):
    """The split of each problem, None when it is left out."""
    members = defaultdict(list)
    for i, name in enumerate(names):
        members[name].append(i)
    split = [None] * len(names)
    free = []
    for name, rows in members.items():
        if any(confirmed[i] for i in rows):
            for i in rows:
                split[i] = "test" if confirmed[i] else None
        else:
            free.append(name)
    quota = {k: round(share * n) for k, n in Counter(kinds[i] for g in free for i in members[g]).items()}
    # The order depends on the group name and the seed only, not on the other problems.
    for name in sorted(free, key=lambda g: hashlib.sha256(f"{seed} {g}".encode()).hexdigest()):
        count = Counter(kinds[i] for i in members[name])
        chosen = all(n <= quota[k] for k, n in count.items())
        for i in members[name]:
            split[i] = "validation" if chosen else "train"
        if chosen:
            for k, n in count.items():
                quota[k] -= n
    return split


def main():
    dataset = read_jsonl(DATASET)
    with ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        keys = list(pool.map(forms, dataset, chunksize=16))
    rows, keys = zip(*((d, k) for d, k in zip(dataset, keys) if k is not None))
    family = {p["id"]: p["family"] for p in read_jsonl(PROVENANCE)}
    same = {c["id"] for c in read_jsonl(CORRECTIONS) if c["result"] == "same"}
    names, kinds = groups([family[r["id"]] for r in rows], keys), [kind(r) for r in rows]
    split = assign(names, kinds, [r["id"] in same for r in rows])
    output = [{"id": r["id"], "split": s, "group": g, "family": k, "question": r["question"],
               **{f: r[f] for f in ANNOTATED}, "source": r["source"],
               **({"alternatives": variants} if (variants := alternatives(r)) else {})}
              for r, s, g, k in zip(rows, split, names, kinds) if s]
    staging = TRAINING.with_suffix(".pending.jsonl")
    write_jsonl(staging, output)
    try:
        corpus = load_corpus(staging)
        staging.replace(TRAINING)
    finally:
        staging.unlink(missing_ok=True)
    print(", ".join(f"{name}: {len(part)}" for name, part in corpus.items()) + f", left out: {split.count(None)}")


if __name__ == "__main__":
    main()

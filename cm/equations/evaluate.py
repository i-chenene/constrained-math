import argparse
import re
from collections import defaultdict
from itertools import permutations
from pathlib import Path
from statistics import mean

from cm.common import OUT, fingerprint, save
from .algebra import score
from .corpus import load_corpus
from .data import dataset
from .model import predictor
from .relations import NAME, TOKEN


def grade(row, prediction, mode):
    domain = row.get("domain")

    def assess(text):
        return score(text, row["equation"], row["answer"], row.get("alternatives", ()), domain)

    if mode == "guided" or len(prediction) > 256:
        return assess(prediction), {}
    letters = sorted({t for t in TOKEN.findall(prediction) if re.fullmatch(NAME, t)})
    targets = sorted(domain) if domain else ["x"]
    if len(letters) != len(targets) or len(letters) > 4:
        return assess(""), {}
    # Unguided predictions can use different names for the same unknowns.
    best_rank = ()
    for order in permutations(targets):
        mapping = dict(zip(letters, order))
        renamed = TOKEN.sub(lambda m: mapping.get(m[0], m[0]), prediction)
        metrics = assess(renamed)
        rank = tuple(metrics[k] for k in ("form", "correct", "valid", "solved", "setup"))
        if rank > best_rank:
            best_rank = rank
            best = metrics, mapping
        if metrics["form"]:
            break
    return best


def evaluate(rows, translate, *, mode="guided"):
    if mode not in ("guided", "unguided"):
        raise ValueError(f"Unknown evaluation mode: {mode}")
    results = []
    families = defaultdict(list)
    for row in rows:
        if mode == "guided" and row.get("domain"):
            prediction = translate(row["question"], domain=row["domain"], variables=row.get("variables"))
        else:
            prediction = translate(row["question"])
        metrics, mapping = grade(row, prediction, mode)
        result = dict(**row, prediction=prediction, renaming=mapping, metrics=metrics)
        results.append(result)
        families[row["family"]].append(result)

    def summarize(group):
        return dict(n=len(group), **{k: mean(r["metrics"][k] for r in group)
                                     for k in group[0]["metrics"]})

    return dict(mode=mode, total=summarize(results),
                families={f: summarize(families[f]) for f in sorted(families)},
                predictions=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["demo", "validation", "challenge", "test"], default="validation")
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--adapter", type=Path)
    model.add_argument("--base", action="store_true", help="Evaluate Qwen before fine-tuning")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--mode", choices=["guided", "unguided"], default="guided")
    args = parser.parse_args()
    folder = args.adapter or OUT / "equations" / "base"
    rows = (load_corpus(args.data) if args.data else dataset()).get(args.split)
    if not rows:
        parser.error(f"Aucun exemple dans {args.split}.")
    translate = predictor(args.adapter, mode=args.mode)
    report = evaluate(rows, translate, mode=args.mode)
    corpus = "custom" if args.data else "synthetic"
    report.update(split=args.split, corpus=fingerprint(args.data) if args.data else corpus,
                  stage=folder.name)
    save(args.output or folder / f"{corpus}-{args.split}-{args.mode}.json", report)
    print(report["total"])
    for family, metrics in report["families"].items():
        print(family, metrics)

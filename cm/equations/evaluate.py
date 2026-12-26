import argparse
import re
from itertools import permutations
from pathlib import Path
from statistics import mean

from cm.common import OUT, fingerprint, save
from .algebra import score
from .baseline import predict
from .corpus import load_corpus
from .data import dataset
from .model import predictor
from .relations import NAME, TOKEN


def grade(row, prediction, mode):
    """Keep arbitrary letter choices out of the unguided score."""
    domain = row.get("domain")

    def assess(text):
        return score(text, row["equation"], row["answer"], row.get("alternatives", ()), domain)

    if mode == "guided" or len(prediction) > 256:
        return assess(prediction), {}
    letters = sorted({t for t in TOKEN.findall(prediction) if re.fullmatch(NAME, t)})
    targets = sorted(domain or {"x": "positive integer"})
    if len(letters) != len(targets) or len(letters) > 4:
        return assess(""), {}
    best = None
    for order in permutations(targets):
        mapping = dict(zip(letters, order))
        renamed = TOKEN.sub(lambda m: mapping.get(m[0], m[0]), prediction)
        metrics = assess(renamed)
        rank = tuple(metrics[k] for k in ("form", "correct", "valid", "solved", "setup"))
        if best is None or rank > best[0]:
            best = rank, metrics, mapping
        if metrics["form"]:
            break
    return best[1], best[2]


def evaluate(rows, translate, *, mode="guided"):
    if mode not in ("guided", "unguided"):
        raise ValueError(f"Unknown evaluation mode: {mode}")
    results = []
    for row in rows:
        try:
            if mode == "guided" and row.get("domain") and translate is not predict:
                prediction = translate(row["question"], domain=row["domain"], variables=row.get("variables"))
            else:
                prediction = translate(row["question"])
        except ValueError:
            if translate is not predict:
                raise
            prediction = ""
        metrics, mapping = grade(row, prediction, mode)
        results.append(dict(**row, prediction=prediction, renaming=mapping, metrics=metrics))

    def summarize(group):
        return dict(n=len(group), **{k: mean(r["metrics"][k] for r in group)
                                     for k in group[0]["metrics"]})

    families = sorted({r["family"] for r in results})
    return dict(mode=mode, total=summarize(results),
                families={f: summarize([r for r in results if r["family"] == f]) for f in families},
                predictions=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["demo", "validation", "challenge", "test"], default="validation")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--adapter", type=Path)
    model.add_argument("--base", action="store_true", help="Evaluate Qwen before fine-tuning")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--mode", choices=["guided", "unguided"], default="guided")
    args = parser.parse_args()
    folder = args.adapter or OUT / "equations" / ("base" if args.base else "baseline")
    rows = (load_corpus(args.data) if args.data else dataset()).get(args.split)
    if not rows:
        parser.error(f"Aucun exemple dans {args.split}.")
    translate = predictor(args.adapter, mode=args.mode) if args.adapter or args.base else predict
    report = evaluate(rows, translate, mode=args.mode)
    corpus = "custom" if args.data else "synthetic"
    report.update(split=args.split, corpus=fingerprint(args.data) if args.data else corpus,
                  stage=folder.name)
    save(args.output or folder / f"{corpus}-{args.split}-{args.mode}.json", report)
    print(report["total"])
    for family, metrics in report["families"].items():
        print(family, metrics)

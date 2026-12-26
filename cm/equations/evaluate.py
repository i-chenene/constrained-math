import argparse
from pathlib import Path
from statistics import mean

from cm.common import OUT, fingerprint, save
from .algebra import score
from .baseline import predict
from .corpus import load_corpus
from .data import dataset
from .model import predictor


def evaluate(rows, translate):
    results = []
    for row in rows:
        try:
            if row.get("domain") and translate is not predict:
                prediction = translate(row["question"], domain=row["domain"], variables=row.get("variables"))
            else:
                prediction = translate(row["question"])
        except ValueError:
            if translate is not predict:
                raise
            prediction = ""
        metrics = score(prediction, row["equation"], row["answer"], row.get("alternatives", ()),
                        row.get("domain"))
        results.append(dict(**row, prediction=prediction, metrics=metrics))

    def summarize(group):
        return dict(n=len(group), **{k: mean(r["metrics"][k] for r in group)
                                     for k in group[0]["metrics"]})

    families = sorted({r["family"] for r in results})
    return dict(total=summarize(results),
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
    args = parser.parse_args()
    folder = args.adapter or OUT / "equations" / ("base" if args.base else "baseline")
    rows = (load_corpus(args.data) if args.data else dataset()).get(args.split)
    if not rows:
        parser.error(f"Aucun exemple dans {args.split}.")
    report = evaluate(rows, predictor(args.adapter) if args.adapter or args.base else predict)
    corpus = "custom" if args.data else "synthetic"
    report.update(split=args.split, corpus=fingerprint(args.data) if args.data else corpus,
                  stage=folder.name)
    save(args.output or folder / f"{corpus}-{args.split}.json", report)
    print(report["total"])
    for family, metrics in report["families"].items():
        print(family, metrics)

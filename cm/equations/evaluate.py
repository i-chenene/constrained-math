import argparse
from pathlib import Path
from statistics import mean

from cm.common import OUT, save
from .algebra import score
from .baseline import predict
from .data import dataset
from .model import predictor


def evaluate(rows, translate):
    results = []
    for row in rows:
        try:
            prediction = translate(row["question"])
        except ValueError:
            if translate is not predict:
                raise
            prediction = ""
        metrics = score(prediction, row["equation"], row["answer"])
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
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    folder = args.adapter or OUT / "equations/baseline"
    report = evaluate(dataset()[args.split], predictor(args.adapter) if args.adapter else predict)
    save(folder / f"{args.split}.json", report)
    print(report["total"])
    for family, metrics in report["families"].items():
        print(family, metrics)

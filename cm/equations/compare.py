"""Paired, descriptive comparisons on the same questions and split."""
import argparse
from pathlib import Path

from cm.common import read, save

STAGES = ("base", "sft", "grpo", "fixed", "adaptive")
METRICS = ("correct", "form", "answer_only")


def compare(reports):
    baseline = reports["base"]
    questions = [r["question"] for r in baseline["predictions"]]
    if not questions or len(set(questions)) != len(questions):
        raise ValueError("Expected distinct questions in the base report.")
    rows = {}
    for stage in STAGES:
        report = reports[stage]
        if (report["stage"] != stage or report["corpus"] != baseline["corpus"]
                or report["mode"] != baseline["mode"]
                or report["split"] != baseline["split"]
                or [r["question"] for r in report["predictions"]] != questions):
            raise ValueError(f"Unpaired predictions for {stage}")
        rows[stage] = [r["metrics"] for r in report["predictions"]]
    totals = {s: {k: sum(row[k] for row in rows[s]) for k in METRICS} for s in STAGES}
    pairs = {}
    for stage in STAGES[:-1]:
        pairs[stage] = {}
        for key in ("correct", "form"):
            changes = [int(a[key]) - int(b[key])
                       for a, b in zip(rows["adaptive"], rows[stage], strict=True)]
            pairs[stage][key] = dict(gains=changes.count(1), losses=changes.count(-1),
                                     difference=sum(changes)/len(questions))
    return dict(n=len(questions), corpus=baseline["corpus"], split=baseline["split"], mode=baseline["mode"],
                counts=totals, adaptive_vs=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--mode", choices=["guided", "unguided"], default="guided")
    args = parser.parse_args()
    reports = {s: read(args.folder / s / f"custom-{args.split}-{args.mode}.json") for s in STAGES}
    if any(r["mode"] != args.mode or r["split"] != args.split for r in reports.values()):
        parser.error("Report mode or split does not match the requested comparison.")
    report = compare(reports)
    save(args.folder / f"comparison-{args.split}-{args.mode}.json", report)
    print(f"Counts on {report['n']} questions")
    for stage, counts in report["counts"].items():
        print(stage, counts)
    print("Adaptive vs fixed", report["adaptive_vs"]["fixed"])

"""Audit proposal solvability, without promoting any proposal to an annotation."""
import argparse
import json
from collections import Counter
from pathlib import Path

from cm.common import OUT, save
from .corpus import validate_references
from .relations import S, expected_set, same_set, solve_model


def records(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]
    index = {r["id"]: r for r in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate identifiers in {path}")
    return index


def check(system, previous):
    try:
        model = solve_model(";".join(system))
    except ValueError as exc:
        return dict(status="unsupported", reason=str(exc))
    result = dict(variables=model.names, solutions=str(model.solutions))
    if previous.startswith("error:"):
        return dict(result, status="no_comparison")
    try:
        target = expected_set(previous, dict.fromkeys(model.names, "real"))
        if not same_set(model.solutions, target):
            return dict(result, status="disagreement", previous=previous)
    except ValueError as exc:
        return dict(result, status="no_comparison", reason=str(exc))
    return dict(result, status="empty" if model.solutions is S.EmptySet else "matched")


def audit(folder):
    proposals = records(folder / "annotations/proposals.jsonl")
    prior = records(folder / "processed/solvability.jsonl")
    if proposals.keys() != prior.keys():
        raise ValueError("Proposal and solvability identifiers differ. Check the dataset version.")
    counts, details = Counter(), []
    single_ok = 0
    for key, row in proposals.items():
        old = prior[key]
        if old["systems"] != row["systems"]:
            raise ValueError(f"Stale solution for {key}")
        if row.get("parameters"):
            counts["parameters"] += 1
            details.append(dict(id=key, status="parameters"))
            continue
        results = [check(system, answer) for system, answer in
                   zip(row["systems"], old["solutions"], strict=True)]
        statuses = {r["status"] for r in results}
        status = next((s for s in ("unsupported", "disagreement", "no_comparison", "empty")
                       if s in statuses), "matched")
        counts[status] += 1
        entry = dict(id=key, status=status, parts=results)
        if status == "matched" and len(results) == 1:
            # Test only the math fields in memory. A proposal remains unlabelled.
            proposal = dict(equations=row["systems"][0], answer=old["solutions"][0])
            try:
                validate_references(proposal, "audit", {})
                single_ok += 1
            except ValueError as exc:
                entry["validation_error"] = str(exc)
        details.append(entry)
    return dict(total=len(details), counts=dict(counts), single_math_fields_valid=single_ok,
                entries=details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    report = audit(args.data)
    save(OUT / "equations/coverage.json", report)
    print(report["total"], report["counts"])
    print("Single problems passing math validation:", report["single_math_fields_valid"])

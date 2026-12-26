"""Stage 8: is every statement consistent? Solve the equations proposed for it.

data/annotations/proposals.jsonl     equations written by a model while reading each statement
data/processed/solvability.jsonl     their solutions, computed here

A proposal shows that the statement has a solution. It is a draft and never reaches the dataset.
The annotations (stage 9) add the meaning and domain of each unknown.
"""
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from .algebra import COMPARISON, TOKEN, describe, solutions
from .build import DATASET
from .common import ANNOTATIONS, PROCESSED, read_jsonl, write_jsonl
from .selection import checksum

PROPOSALS = ANNOTATIONS / "proposals.jsonl"
SOLVABILITY = PROCESSED / "solvability.jsonl"


def letters(system):
    tokens = [m[1] for text in system for part in COMPARISON.split(text)[::2] for m in TOKEN.finditer(part)]
    return sorted({t for t in tokens if re.match(r"[A-Za-z]", t) and t != "sqrt"})


def solve_row(row):
    given = row.get("parameters", [])
    found = []
    for system in row["systems"]:
        unknowns = [u for u in letters(system) if u not in given]
        try:
            found.append(describe(solutions(system, unknowns, {p: f"0 < {p}" for p in given}), unknowns[0]))
        except (ValueError, NotImplementedError) as exc:
            found.append(f"error: {exc}")
    return {"id": row["id"], "systems": row["systems"], "solutions": found, "remark": row.get("remark")}


def main():
    questions = {r["id"]: r["question"] for r in read_jsonl(DATASET)}
    proposals = read_jsonl(PROPOSALS)
    stale = [p["id"] for p in proposals if checksum(questions.get(p["id"], "")) != p["sha1"]]
    if stale:
        raise SystemExit(f"text absent or changed since it was solved: {stale}")
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:
        rows = list(pool.map(solve_row, proposals, chunksize=16))
    write_jsonl(SOLVABILITY, rows)
    status = Counter(("solved by hand" if r["remark"] else "error") if any(s.startswith("error") for s in r["solutions"])
                     else "no solution" if "none" in r["solutions"] else "solved" for r in rows)
    print(dict(status), f"{len(questions.keys() - {r['id'] for r in rows})} entries without a proposal")


if __name__ == "__main__":
    main()

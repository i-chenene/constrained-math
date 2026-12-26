"""Stage 9: check the annotations and copy them into the dataset.

    python -m scripts.brevet.annotate --blank 20    add 20 empty rows to annotations.jsonl
    python -m scripts.brevet.annotate               check the completed rows and fill the dataset

data/annotations/annotations.jsonl is never overwritten by the pipeline. "annotator" says who, or
which model, wrote the row. A row reads

    {"id": "...", "sha1": "...", "category": "système",
     "variables": {"x": "prix d'un cahier en francs", "y": "prix d'un stylo en francs"},
     "equations": ["2*x+3*y=60", "3*x+2*y=70"],
     "domain": {"x": "0 <= x", "y": "0 <= y"},
     "answer": "x = 18, y = 8", "annotator": "..."}

An entry with several questions has a list of systems and a list of answers. A domain combines
"real", "integer", "positive integer" or "nonnegative integer" with bounds: "integer, x <= 15".
Several solutions are separated by " or ", an impossible problem is answered "none".

The equations are the target and the answer is their whole solution set in the domain. The check
compares the two. It cannot tell whether the equations fit the French text.
"""
import argparse
import json

from .algebra import answer, describe, domain_set, relations, same, solutions, symbol
from .build import ANNOTATED, DATASET
from .common import ANNOTATIONS, read_jsonl, write_jsonl
from .selection import checksum

FILE = ANNOTATIONS / "annotations.jsonl"

# Errata for the original Claude rows. Keep the unedited annotations and
# the historical comparisons against published corrections on disk.
ERRATA = {
    # Membership must beat both alternatives strictly. Premium ties at 20.
    "2015-brevet-caledonie-8dec-2015-ex8": (
        "967225ad62bb", ["10+2*x<4*x"], "x >= 6",
        dict(equations=["10+2*x<4*x", "10+2*x<50"], answer="6 <= x <= 19")),
    # The question restricts the order size before comparing the two quotes.
    "2023-brevet-metro-pro-sept-23-fh-ex3": (
        "4ff0fff7ae41", ["900+50*x<80*x"], "x >= 31",
        dict(domain={"x": "integer, 35 <= x <= 50"}, answer="35 <= x <= 50")),
    # Elsa explicitly buys more than eight tickets.
    "2025-brevet-metropole-pro-26-06-2025-dv-ex3": (
        "9881ad24495b", ["49+0.7*80*x<80*x"], "x >= 3",
        dict(domain={"x": "integer, x > 8"}, answer="x >= 9")),
}


def reviewed(row):
    if row["id"] not in ERRATA or not row.get("answer"):
        return row
    sha, equations, answer_text, changes = ERRATA[row["id"]]
    original = dict(sha1=sha, equations=equations, answer=answer_text, domain={"x": "nonnegative integer"})
    if all(row.get(k) == v for k, v in original.items()):
        return {**row, **changes}
    if all(row.get(k) == v for k, v in {**original, **changes}.items()):
        return row
    raise ValueError(f"{row['id']}: annotation changed, review the erratum")


def systems(row):
    """Pairs (equations, answer), one per question of the entry."""
    if isinstance(row["answer"], str):
        return [(row["equations"], row["answer"])]
    if len(row["equations"]) != len(row["answer"]):
        raise ValueError("one answer per system is needed")
    return list(zip(row["equations"], row["answer"]))


def check(row, question):
    """Raise ValueError unless the row is complete and its equations give its answer."""
    missing = [k for k in ANNOTATED if not row.get(k)]
    if missing:
        raise ValueError(f"empty fields: {', '.join(missing)}")
    if row["sha1"] != checksum(question):
        raise ValueError("the question changed after it was annotated")
    if set(row["domain"]) != set(row["variables"]):
        raise ValueError("variables and domain name different unknowns")
    used = set()
    for system, expected in systems(row):
        names = {str(s) for text in system for r in relations(text) for s in r.free_symbols}
        used |= names
        if names - set(row["variables"]):
            raise ValueError(f"undeclared unknowns: {', '.join(sorted(names - set(row['variables'])))}")
        target = answer(expected)
        # Parameters are declared like unknowns but the answer does not name them.
        unknowns = sorted({str(k) for s in target for k in s} if isinstance(target, list) and target else names)
        found = solutions(system, unknowns, {k: v for k, v in row["domain"].items() if k in names})
        if not isinstance(found, list) and not isinstance(target, list):
            target = target.intersect(domain_set(symbol(unknowns[0]), row["domain"]))
        if not same(found, target):
            raise ValueError(f"the equations give {describe(found, unknowns[0])}, the answer says {expected}")
    if used != set(row["variables"]):
        raise ValueError(f"unused unknowns: {', '.join(sorted(set(row['variables']) - used))}")


def merge(dataset, rows):
    """Fill the annotated entries. Return the errors by id."""
    entries = {d["id"]: d for d in dataset}
    errors, seen = {}, set()
    for row in rows:
        if not any(row.get(k) for k in ANNOTATED):
            continue
        try:
            if row["id"] not in entries:
                raise ValueError("unknown entry")
            if row["id"] in seen:
                raise ValueError("annotated twice")
            seen.add(row["id"])
            check(row, entries[row["id"]]["question"])
        except (ValueError, NotImplementedError) as exc:
            errors[row["id"]] = str(exc)
            continue
        entries[row["id"]].update({k: row[k] for k in ANNOTATED}, annotation_status="annotated")
    return errors


def blank(dataset, rows, count):
    known = {r["id"] for r in rows}
    todo = [d for d in dataset if d["id"] not in known][:count]
    return [{"id": d["id"], "sha1": checksum(d["question"]), "question": d["question"],
             **dict.fromkeys(ANNOTATED), "annotator": None} for d in todo]


def restore(dataset, rows):
    """Validate before replacing an existing dataset, including after a rebuild."""
    for d in dataset:
        d.update(dict.fromkeys(ANNOTATED), annotation_status="pending")
    errors = merge(dataset, map(reviewed, rows))
    if errors:
        raise ValueError("\n".join(f"{name}: {message}" for name, message in errors.items()))
    if not any(d["annotation_status"] == "annotated" for d in dataset):
        if any(d["annotation_status"] == "annotated" for d in read_jsonl(DATASET)):
            raise ValueError("No annotations found. Refusing to clear the existing dataset.")


def main():
    parser = argparse.ArgumentParser(description="Check and merge the annotations.")
    parser.add_argument("--blank", type=int, metavar="N", help="append N empty rows and stop")
    args = parser.parse_args()
    dataset, rows = read_jsonl(DATASET), read_jsonl(FILE)
    if args.blank:
        with open(FILE, "a", encoding="utf8", newline="\n") as f:
            for row in blank(dataset, rows, args.blank):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return
    restore(dataset, rows)
    write_jsonl(DATASET, dataset)
    print(f"{sum(d['annotation_status'] == 'annotated' for d in dataset)} annotated,",
          f"{sum(d['annotation_status'] == 'pending' for d in dataset)} pending")


if __name__ == "__main__":
    main()

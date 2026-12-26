"""Stage 11: every figure quoted in the report, recomputed from the data files.

Writes reports/statistics.json.
"""
import json
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from cm.equations import algebra as verifier
from cm.equations.corpus import validate_models

from .annotate import ERRATA, FILE, reviewed
from .build import DATASET, DUPLICATES, METADATA, PROVENANCE
from .common import ANNOTATIONS, PROCESSED, RAW, REPORTS, read_jsonl
from .crawl import CATALOG, MONTHS, ascii_fold
from .download import MANIFEST
from .exercises import EXERCISES
from .filtering import FILTER_LOG
from .selection import load
from .solvability import SOLVABILITY, letters
from .splits import TRAINING, alternatives

OUT = REPORTS / "statistics.json"
CORRECTIONS = ANNOTATIONS / "corrections.jsonl"  # annotated answers against the published corrections


def ranked(values):
    return dict(Counter(values).most_common())


def ordered(values):
    return {str(k): n for k, n in sorted(Counter(values).items())}


def month(session):
    m = re.search("|".join(MONTHS), ascii_fold(session).lower())
    return m[0] if m else "not printed"


def formulation(row):
    """What the proposed equations look like, and whether cm/equations accepts them as they are."""
    if len(row["systems"]) > 1:
        return "several questions"
    system = row["systems"][0]
    unknowns = letters(system)
    if any(re.search("[<>]", e) for e in system) and not any(re.fullmatch("[^<>]+=[^<>]+", e) for e in system):
        return "inequality"
    if len(unknowns) > 1:
        return "system"
    text = next(e for e in system if not re.search("[<>]", e)).replace(unknowns[0], "x")
    try:
        parsed = verifier.parse(text)
    except ValueError:
        return "one equation, outside the current verifier"
    return ("one equation, accepted by the current verifier" if parsed.answer is not None
            else "one equation, no single positive integer solution")


def loadable(row):
    """Would cm/equations/corpus.py accept this annotation, once it has a split and a group?"""
    if isinstance(row["answer"], list):
        return "refused, several questions"
    try:
        validate_models({**row, "alternatives": alternatives(row)}, "train", {})
    except ValueError as exc:
        return f"refused, {exc}"
    return "accepted"


def annotated(rows):
    with ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        loader = list(pool.map(loadable, rows, chunksize=16))
    return {
        "entries": len(rows), "annotators": ranked(r["annotator"] for r in rows),
        "categories": ranked(r["category"] for r in rows),
        "several_questions": sum(isinstance(r["answer"], list) for r in rows),
        "with_an_impossible_question": sum("none" in r["answer"] for r in rows),
        "with_an_integer_unknown": sum(any("integer" in d for d in r["domain"].values()) for r in rows),
        "loader": ranked(loader),
        "against_corrections": ranked(r["result"] for r in read_jsonl(CORRECTIONS))}


def collect():
    exams = [e for e in read_jsonl(CATALOG) if not e["compilation"]]
    files = read_jsonl(MANIFEST)
    exercises = read_jsonl(EXERCISES)
    selection = load()
    kept = [r for r in selection if r["decision"] == "keep"]
    readings = read_jsonl(ANNOTATIONS / "readings.jsonl")
    candidates = {r["exercise_id"] for r in readings if r["stage"] == "candidate"}
    subjects = {e["exercise_id"] for e in exercises if e["kind"] == "sujet" and not e["annex"]}
    dataset, provenance = read_jsonl(DATASET), read_jsonl(PROVENANCE)
    solved = read_jsonl(SOLVABILITY)
    words = sorted(len(d["question"].split()) for d in dataset)
    parsed = read_jsonl(PROCESSED / "parse_log.jsonl")
    return {
        "collection": {
            "exams": len(exams), "years": [min(e["year"] for e in exams), max(e["year"] for e in exams)],
            "exams_by_decade": ordered(e["year"] // 10 * 10 for e in exams),
            "locations": len({e["location"] for e in exams}),
            "exams_without_latex": sum(all(k["format"] == "pdf" for k in e["links"] if k["kind"] == "sujet")
                                       for e in exams),
            "exams_with_correction": sum(any(k["kind"] == "corrige" for k in e["links"]) for e in exams),
            "files": len(files), "failures": len(read_jsonl(RAW / "failures.jsonl")),
            "bytes": sum(f["bytes"] for f in files),
            "files_by_type": ranked(f"{f['kind']} {f['format']}" for f in files)},
        "parsing": {"status": ranked(p["status"] for p in parsed),
                    "exercises": ranked(("annexe" if e["annex"] else e["kind"]) for e in exercises)},
        "filtering": ranked(r["reason"] for r in read_jsonl(FILTER_LOG)),
        "reading": {
            "stages": ranked(r["stage"] for r in readings),
            "subject_exercises": len(subjects), "never_read": len(subjects - {r["exercise_id"] for r in readings}),
            "read_without_a_recorded_reason": len({r["exercise_id"] for r in readings}
                                                  - {r["exercise_id"] for r in selection}),
            "questions_kept": len(kept), "exercises_kept": len({r["exercise_id"] for r in kept}),
            "exercises_kept_outside_the_filter": len({r["exercise_id"] for r in kept} - candidates),
            "rejections": ranked(r["reason"] for r in selection if r["decision"] == "reject")},
        "deduplication": {
            "merged": ranked(d["relation"] for d in read_jsonl(DUPLICATES)),
            "reviewed_pairs": ranked(r["relation"] for r in read_jsonl(ANNOTATIONS / "duplicates.jsonl")),
            "families": len({p["family"] for p in provenance}),
            "family_sizes": ordered(Counter(p["family"] for p in provenance).values()),
            "entries_reprinted_in_other_exams": sum(bool(p["reprints"]) for p in provenance)},
        "dataset": {
            "entries": len(dataset),
            "status": ranked(d["annotation_status"] for d in dataset),
            "by_decade": ordered(d["source"]["year"] // 10 * 10 for d in dataset),
            "by_session_month": ranked(month(d["source"]["session"]) for d in dataset),
            "locations": len({d["source"]["location"] for d in dataset}),
            "without_exercise_number": sum(d["source"]["exercise_number"] is None for d in dataset),
            "words": {"min": words[0], "median": words[len(words) // 2], "max": words[-1]},
            "suggested_types": ranked(p["selection"]["suggested_type"] for p in provenance),
            "suggested_themes": ranked(p["selection"]["suggested_theme"] for p in provenance),
            "excerpts": sum(p["excerpt"] for p in provenance),
            "with_table": sum(p["table"] for p in provenance),
            "mentioning_a_figure": sum(p["mentions_figure"] for p in provenance),
            "with_source_notes": sum(bool(p["source_notes"]) for p in provenance),
            "with_metadata_note": sum(bool(p["metadata_note"]) for p in provenance),
            "with_correction": sum(bool(p["correction_urls"]) for p in provenance)},
        "metadata_checks": ranked(m["status"] for m in read_jsonl(METADATA)),
        "solvability": {
            "entries": len(solved),
            "solved_by_hand": sum(any(s.startswith("error") for s in r["solutions"]) for r in solved),
            "with_an_impossible_question": sum("none" in r["solutions"] for r in solved),
            "with_remark": sum(bool(r["remark"]) for r in solved),
            "formulations": ranked(map(formulation, solved))},
        "annotations": annotated([reviewed(r) for r in read_jsonl(FILE) if r.get("answer")]),
        "reviewed_inequalities": [d["id"] for d in dataset
                                  if d["id"] in ERRATA and d["annotation_status"] == "annotated"],
        "splits": {name: {"problems": len(rows), "groups": len({r["group"] for r in rows}),
                          "types": ranked(r["family"] for r in rows),
                          "years": [min(r["source"]["year"] for r in rows), max(r["source"]["year"] for r in rows)]}
                   for name in ("train", "validation", "test")
                   for rows in [[r for r in read_jsonl(TRAINING) if r["split"] == name]]},
    }


def main():
    OUT.parent.mkdir(exist_ok=True)
    statistics = collect()
    OUT.write_text(json.dumps(statistics, ensure_ascii=False, indent=2) + "\n", encoding="utf8", newline="\n")
    print(f"{OUT.relative_to(REPORTS.parent)}: {statistics['dataset']['entries']} entries")


if __name__ == "__main__":
    main()

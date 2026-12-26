"""Stage 7: write the dataset, one entry per distinct problem, and its provenance.

data/processed/dataset.jsonl     the published schema, with saved annotations restored
data/processed/provenance.jsonl  for each entry: file, lines, corrections, duplicates, family, flags
data/processed/duplicates.jsonl  full text of the wordings merged into another entry
"""
import re
from collections import Counter, defaultdict

from . import dedup
from .common import ANNOTATIONS, PROCESSED, RAW, read_jsonl, write_jsonl
from .crawl import CATALOG
from .download import MANIFEST
from .exercises import EXERCISES
from .selection import checksum, extract, load, parse_spec

DATASET = PROCESSED / "dataset.jsonl"
PROVENANCE = PROCESSED / "provenance.jsonl"
DUPLICATES = PROCESSED / "duplicates.jsonl"
METADATA = ANNOTATIONS / "metadata.jsonl"
NOTES = ANNOTATIONS / "source_notes.jsonl"
FIGURE = re.compile(r"\bfigure|\bschémas?\b|\bdessin|\bcroquis|\breprésentée? ci-", re.I)
ANNOTATED = ("category", "variables", "equations", "domain", "answer")


def label(text):
    """Site labels such as "septembre1980" lost a space with their HTML tags."""
    return re.sub(r"(?<=[a-zéû])(?=\d{4}\b)", " ", text)


def metadata(exercise, fixes):
    """Year, session and location, corrected when the document contradicts its listing."""
    fix = fixes.get(exercise["url"], {})
    return {k: label(v) if isinstance(v, str) else v
            for k in ("year", "session", "location") for v in [fix.get(k, exercise[k])]}


def entry(name, question, exercise, meta):
    return {"id": name, "question": question,
            "source": {"url": exercise["url"], "year": meta["year"], "session": meta["session"],
                       "location": meta["location"], "exercise_number": exercise["number"]},
            **dict.fromkeys(ANNOTATED), "annotation_status": "pending"}


def names(rows):
    """Stable identifiers: exam, exercise rank in the file, letter when an exercise gives several."""
    count = Counter(r["exercise_id"] for r in rows)
    order = defaultdict(list)
    for r in rows:
        order[r["exercise_id"]].append(r["pieces"])
    return [r["exercise_id"].replace("#", "-ex")
            + (chr(97 + order[r["exercise_id"]].index(r["pieces"])) if count[r["exercise_id"]] > 1 else "")
            for r in rows]


def questions(selection, exercises):
    """Selected texts, checked against the version that was read."""
    changed = []
    for row in selection:
        text, lines = extract(exercises[row["exercise_id"]], row["pieces"])
        if checksum(text) != row["sha1"]:
            changed.append(row["exercise_id"])
        yield row, text, lines
    if changed:
        raise SystemExit(f"text changed since it was read, review again: {changed}")


def build():
    exercises = {e["exercise_id"]: e for e in read_jsonl(EXERCISES)}
    rank = {k: i for i, k in enumerate(exercises)}
    fixes = {r["url"]: r for r in read_jsonl(METADATA)}
    notes = defaultdict(list)
    for n in read_jsonl(NOTES):
        notes[n["exercise_id"]].append({"printed": n["printed"], "probable": n["probable"]})
    files = {r["url"]: r for r in read_jsonl(MANIFEST)}
    exams = {link["url"]: exam for exam in read_jsonl(CATALOG) if not exam["compilation"]
             for link in exam["links"]}

    kept = [r for r in load() if r["decision"] == "keep"]
    name = dict(zip(map(dedup.question_key, kept), names(kept)))
    meta = {r["exercise_id"]: metadata(exercises[r["exercise_id"]], fixes) for r in kept}
    # The first text of a duplicate group represents it: earliest exam, undamaged source.
    kept.sort(key=lambda r: (meta[r["exercise_id"]]["year"], bool(notes.get(r["exercise_id"])),
                             rank[r["exercise_id"]]))
    items = list(questions(kept, exercises))
    texts = [text for _, text, _ in items]
    owners = [r["exercise_id"] for r in kept]
    groups = dedup.cluster(texts, owners, *dedup.load_reviewed(kept))

    selected = set(owners)
    others = [e for e in exercises.values() if e["kind"] == "sujet" and not e["annex"]
              and e["exercise_id"] not in selected]
    reprints = dedup.occurrences(texts, ["\n".join(p["text"] for p in e["pieces"]) for e in others])

    ids = [name[dedup.question_key(r)] for r in kept]
    members = defaultdict(list)
    for i, g in enumerate(groups):
        members[g["group"]].append(i)

    def reference(i):
        return {"id": ids[i], "exercise_id": owners[i], "url": exercises[owners[i]]["url"],
                **meta[owners[i]], "relation": groups[i]["relation"]}

    dataset, provenance, merged = [], [], []
    for i, (row, text, lines) in enumerate(items):
        exercise = exercises[row["exercise_id"]]
        if groups[i]["relation"] != "original":
            merged.append({**entry(ids[i], text, exercise, meta[owners[i]]),
                           "duplicate_of": ids[groups[i]["group"]], "relation": groups[i]["relation"]})
            continue
        dataset.append(entry(ids[i], text, exercise, meta[owners[i]]))
        chosen = {k for k, _ in parse_spec(row["pieces"])}
        exam, file = exams[exercise["url"]], files[exercise["url"]]
        fix = fixes.get(exercise["url"])
        provenance.append({
            "id": ids[i], "family": ids[groups[i]["family"]], "exercise_id": owners[i],
            "file": {"path": f"data/raw/{file['path']}", "member": exercise["member"],
                     "sha256": file["sha256"], "retrieved_at": file["retrieved_at"], "lines": lines},
            "page_url": exam["page_url"],
            "pdf_urls": [k["url"] for k in exam["links"] if k["kind"] == "sujet" and k["format"] == "pdf"],
            "correction_urls": [k["url"] for k in exam["links"] if k["kind"] == "corrige"],
            "series": exercise["series"], "track": exercise["track"], "section": exercise["section"],
            "title": exercise["title"],
            "selection": {"pieces": row["pieces"], "sha1": row["sha1"], "reviewer": row["reviewer"],
                          "suggested_type": row["suggested_type"], "suggested_theme": row["suggested_theme"]},
            "duplicates": [reference(j) for j in members[i] if j != i],
            "reprints": [{"exercise_id": others[j]["exercise_id"], "url": others[j]["url"],
                          "year": others[j]["year"], "session": others[j]["session"],
                          "location": others[j]["location"], "share": share} for j, share in reprints[i]],
            "excerpt": checksum(text) != checksum(extract(exercise, f"0-{len(exercise['pieces']) - 1}")[0]),
            "table": any(exercise["pieces"][k]["table"] and "|" in text for k in chosen),
            "mentions_figure": bool(FIGURE.search(text)),
            "source_notes": notes.get(owners[i], []),
            "metadata_note": {k: fix[k] for k in ("listed", "status", "evidence")} if fix else None,
        })
    # a family is named after its first published entry
    first = {}
    for p in provenance:
        p["family"] = first.setdefault(p["family"], p["id"])
    return dataset, provenance, merged


def main():
    from .annotate import FILE, restore

    dataset, provenance, merged = build()
    restore(dataset, read_jsonl(FILE))
    write_jsonl(DATASET, dataset)
    write_jsonl(PROVENANCE, provenance)
    write_jsonl(DUPLICATES, merged)
    print(f"{len(dataset)} entries, {len({p['family'] for p in provenance})} families,",
          f"{len(merged)} merged duplicates {dict(Counter(m['relation'] for m in merged))},",
          f"{sum(bool(p['reprints']) for p in provenance)} entries reprinted elsewhere")


if __name__ == "__main__":
    main()

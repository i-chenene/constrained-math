"""Stage 3b: cut every downloaded exam into exercises.

An exercise is a list of pieces: an introductory paragraph, or a first-level
question with its sub-questions. Selection later picks whole pieces, so an
extracted problem is always a verbatim part of the source.
"""
import argparse
import io
import os
import re
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from .common import PROCESSED, RAW, read_jsonl, sha256, write_jsonl
from .crawl import CATALOG, ascii_fold
from .download import MANIFEST, preferred
from .latex import Block, decode, parse

EXERCISES = PROCESSED / "exercises.jsonl"
PARSE_LOG = PROCESSED / "parse_log.jsonl"
ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8, "ix": 9, "x": 10}

EXERCISE = re.compile(r"^(?:exercices?|question|situation|probleme)\s*(?:n ?° ?|no ?)?"
                      r"(\d+|[ivx]+)\b(?!\s*(?:points?|pts?)\b)", re.I)
ORDINAL = re.compile(r"^(\d)\s?(?:er|re|e|eme|°|nd)\s+(?:exercice|probleme|question)", re.I)
SECTION = re.compile(
    r"^(?:[ivx\d]+\s*[-.–—)]+\s*)?(?:(?:premiere|deuxieme|seconde|troisieme|1re|2e|3e) partie\s*[-:.–—]*\s*)?"
    r"(?:algebre|geometrie|arithmetique|trigonometrie|problemes?\b|exercices?\b\s*$|calcul\b"
    r"|(?:activites?|travaux|partie|exercices?|questions?|epreuve)\s+(?:de\s+|d')?"
    r"(?:numeriques?|geometriques?|algebr\w*|geometrie|cours|statistiques?|gestion\w*))", re.I)
PART = re.compile(r"^(?:partie\s+[a-z\d]+|(?:premiere|deuxieme|seconde|troisieme|quatrieme|\d(?:re|e|ere|eme))"
                  r"\s+partie|[ivx]+\s*[-.)–—]?\s*$|[a-e]\s*[-.)]?\s*$|[ivx]+\s*[-.–—]\s+\w+)", re.I)
TITLE = re.compile(r"^(?:l.annee|brevet|b\. ?e\. ?p|diplome|duree|dnb|corrige|a\. ?p\. ?m|sujet|session"
                   r"|groupement|groupe |coefficient|bepc|l'usage|la calculatrice)", re.I)
ANNEX = re.compile(r"^(?:annexes?|document (?:reponse|a rendre)|feuille (?:annexe|a rendre)|formulaire"
                   r"|sujet a rendre)\b", re.I)
# "Programme A" or "Programme de calcul" is part of an exercise, not a school curriculum.
TRACK = re.compile(r"^(?:enseignement|mathematiques|serie|sections?|aspect"
                   r"|programmes? (?:(?:de )?\d{4}|modern|ancien|tradition|transitoire))", re.I)


def number(text):
    text = text.lower()
    return int(text) if text.isdigit() else ROMAN.get(text)


def heading(block):
    """Return (level, exercise number) when the block is a title, else None."""
    if block.kind != "par" or block.depth or len(block.text) > 130:
        return None
    text = ascii_fold(block.text).strip(" :.-–—*•")
    if "$" in text or not text:
        return None
    strong = block.bold or block.centered
    if not strong and not (len(text) < 45 and (EXERCISE.match(text) or SECTION.match(text))
                           and not re.search(r"[?;]|\b(?:on|est|sont|soit)\b", text)):
        return None
    m = ORDINAL.match(text) or EXERCISE.match(text)
    if m and (block.bold or len(text) < 45):
        return "exercise", number(m[1])
    if ANNEX.match(text):
        return "annex", None
    if TITLE.match(text):
        return "title", None
    if TRACK.match(text) and len(text) < 90:
        return "track", None
    if SECTION.match(text) and len(text) < 90:
        return "section", None
    if PART.match(text):
        return "part", None
    return None


def pieces(blocks):
    """Group blocks into pieces: one per paragraph outside lists, one per first-level question."""
    out, item = [], None
    for b in blocks:
        text = b.text
        if b.kind == "item" or (b.label and b.kind in ("table", "figure")):
            if b.depth <= 1:
                item = {"role": "question" if re.match(r"[\d(a-zA-Z]", b.label) else "bullet",
                        "label": b.label, "text": text, "lines": list(b.lines),
                        "figure": b.kind == "figure", "table": b.kind == "table"}
                out.append(item)
                continue
            text = f"{b.label} {text}".strip()
        elif b.depth == 0:
            item = None
        if item is None:
            out.append({"role": "part" if heading(b) else "text", "label": "", "text": text,
                        "lines": list(b.lines), "figure": b.kind == "figure", "table": b.kind == "table"})
        else:
            item["text"] = (item["text"] + "\n" + text).strip("\n")
            item["lines"][1] = b.lines[1]
            item["figure"] |= b.kind == "figure"
            item["table"] |= b.kind == "table"
    return out


def run_in(block):
    """Separate a title that opens a paragraph: "**Exercice 3** Dans une classe..."."""
    if block.kind == "par" and not block.depth and block.lead and not heading(block):
        title = Block("par", block.lead, bold=True, lines=block.lines)
        found = heading(title)
        if found and found[0] in ("exercise", "section") and block.text.startswith(block.lead):
            rest = block.text[len(block.lead):].lstrip(" :.-–—\n")
            return [title, replace(block, text=rest, lead="")] if rest else [title]
    return [block]


def split(document):
    """Exercises of one exam as (track, section, number, title, pieces)."""
    exercises, current = [], None
    track = section = ""
    by_part = False  # the current exercise was opened by a "part" title
    ordinal_sections = False  # "Première partie" opens the paper, so it is a section
    annex = False  # answer sheets at the end repeat the exercise titles
    seen = set()

    def start(title, num):
        nonlocal current, annex
        if num and (track, section, num) not in seen:  # an answer sheet printed between two exercises
            annex = False
            seen.add((track, section, num))
        current = {"track": track, "section": section, "number": num, "title": title,
                   "annex": annex, "blocks": []}
        exercises.append(current)

    for block in [part for b in document.blocks for part in run_in(b)]:
        found = heading(block)
        if found is None:
            if current is None:
                start("", None)
                by_part = False
            current["blocks"].append(block)
            continue
        level, num = found
        if level in ("title", "annex"):  # both end the current exercise
            current, annex = None, level == "annex"
        elif level == "track":
            track, current = block.text, None
        elif level == "section":
            section, by_part = block.text, False
            start(block.text, None)
        elif level == "exercise":
            by_part = False
            start(block.text, num)
        else:
            ordinal = re.search(r"\bpartie$|^\w+ partie\b", ascii_fold(block.text).strip(" :.-–—"))
            if ordinal and re.match(r"(?:premiere|1)", ascii_fold(block.text)) \
                    and not (current and (current["number"] or current["blocks"])):
                ordinal_sections = True
            if ordinal and ordinal_sections:
                section, by_part = block.text, False
                start(block.text, None)
            elif current and not by_part and (current["number"] or current["title"] or current["blocks"]):
                current["blocks"].append(block)
            else:
                by_part = True
                start(block.text, None)
    for e in exercises:
        e["pieces"] = pieces(e.pop("blocks"))
    return [e for e in exercises if e["pieces"]]


def tex_sources(path):
    """LaTeX documents contained in a file, as (member name, text)."""
    if path.suffix.lower() == ".tex":
        yield "", decode(path.read_bytes())[0]
    elif path.suffix.lower() == ".zip":
        with zipfile.ZipFile(io.BytesIO(path.read_bytes())) as z:
            for name in sorted(z.namelist()):
                if name.lower().endswith(".tex") and not name.startswith("__MACOSX"):
                    text = decode(z.read(name))[0]
                    if "\\begin{document}" in text:
                        yield name, text


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", ascii_fold(text)).strip("-")


def exam_id(exam, link):
    name = slug(link["url"].rsplit("/", 1)[-1].rsplit(".", 1)[0])
    return f"{exam['listed_year']}-{name}"


def parse_exam(job):
    name, exam, link, path, kind = job
    base = {"exam_id": name, "kind": kind, "url": link["url"], "year": exam["year"],
            "session": exam["session"], "location": exam["location"], "series": exam["series"]}
    rows, log = [], {**base, "status": "ok", "exercises": 0, "unknown": {}}
    try:
        for member, source in tex_sources(RAW / path):
            document = parse(source)
            for name, n in document.unknown.items():
                log["unknown"][name] = log["unknown"].get(name, 0) + n
            for e in split(document):
                rows.append({"exercise_id": f"{base['exam_id']}#{len(rows) + 1}", **base,
                             "member": member, **e})
    except Exception as e:  # keep going, the report lists failures
        log["status"] = f"error: {e!r}"
    if not rows and log["status"] == "ok":
        log["status"] = "no exercise found"
    log["exercises"] = len(rows)
    return rows, log


def jobs():
    manifest = {row["url"]: row for row in read_jsonl(MANIFEST)}
    seen, ids = set(), set()
    for exam in read_jsonl(CATALOG):
        if exam["compilation"]:
            continue
        for kind in ("sujet", "corrige"):
            for link in preferred(exam["links"], kind):
                if link["url"] in seen or link["format"] == "pdf":
                    continue
                seen.add(link["url"])
                name = exam_id(exam, link)
                if name in ids:  # two addresses that differ only by punctuation
                    name += "-" + sha256(link["url"].encode())[:6]
                ids.add(name)
                row = manifest.get(link["url"])
                if row:
                    yield name, exam, link, row["path"], kind


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    exercises, logs = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for rows, log in pool.map(parse_exam, list(jobs()), chunksize=16):
            exercises += rows
            logs.append(log)
    write_jsonl(EXERCISES, exercises)
    write_jsonl(PARSE_LOG, logs)
    print(f"{len(logs)} files, {len(exercises)} exercises,",
          dict(Counter(l["status"].split(":")[0] for l in logs)))


if __name__ == "__main__":
    main()

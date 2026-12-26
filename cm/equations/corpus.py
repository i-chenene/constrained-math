"""Validate user-authored JSONL before loading any GPU dependencies."""
import argparse
import json
import re
from pathlib import Path

from .algebra import parse


def load_corpus(path):
    splits = {name: [] for name in ("train", "validation", "test")}
    questions, groups, structures = set(), {}, {}
    for line, raw in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise ValueError("objet JSON attendu")
            for key in ("question", "equation", "split", "group"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"champ {key} vide ou absent")
            split = row["split"]
            if split not in splits:
                raise ValueError("split attendu : train, validation ou test")
            question = " ".join(row["question"].casefold().replace("’", "'").split())
            if question in questions:
                raise ValueError("énoncé dupliqué")
            questions.add(question)
            group = row["group"].strip().casefold()
            if groups.setdefault(group, split) != split:
                raise ValueError("même exercice dans plusieurs ensembles")
            equation = row["equation"].strip()
            parsed = parse(equation)
            if parsed.answer is None:
                raise ValueError("il faut une unique solution entière strictement positive")
            if type(row.get("answer")) is not int or row["answer"] != parsed.answer:
                raise ValueError(f"answer incorrect ou absent, solution calculée : {parsed.answer}")
            if re.fullmatch(r"(x=\d+|\d+=x)", equation.replace(" ", "")):
                raise ValueError("indiquer la mise en équation avant résolution")
            if structures.setdefault(parsed.structure, split) != split:
                raise ValueError("même équation dans plusieurs ensembles")
            row["equation"] = re.sub(r"(?<=[0-9x)]) *(?=[x(])", "*", equation)
            row.setdefault("family", "autre")
            if not isinstance(row["family"], str):
                raise ValueError("family doit être du texte")
            splits[split].append(row)
        except ValueError as exc:
            raise ValueError(f"{path}, ligne {line} — {exc}") from exc
    if not questions:
        raise ValueError("Fichier vide.")
    return splits


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    for split, rows in load_corpus(args.path).items():
        print(split, len(rows))

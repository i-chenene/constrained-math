"""Validate user-authored JSONL before loading any GPU dependencies."""
import argparse
import json
from pathlib import Path

from .algebra import explicit_products, parse
from .relations import S, expected_set, same_set, solve_model


def validate_models(row, split, forms):
    """Validate a conjunction against the complete annotated solution set."""
    texts = row.get("equations", [row.get("equation")])
    if not isinstance(texts, list) or not texts or not all(isinstance(s, str) for s in texts):
        raise ValueError("Une liste de relations est attendue. Séparer les sous-questions.")
    if "equations" in row and "equation" in row:
        raise ValueError("Utiliser equation ou equations, pas les deux.")
    text = ";".join(s.strip() for s in texts)
    model = solve_model(text, row.get("domain"))
    domain = row.get("domain") or dict.fromkeys(model.names, "real")
    if "variables" in row and (not isinstance(row["variables"], dict)
                                or set(row["variables"]) != set(domain)):
        raise ValueError("Variables et domaines incompatibles.")
    if model.solutions is S.EmptySet:
        raise ValueError("Aucune solution admissible. Vérification humaine nécessaire.")
    if not same_set(model.solutions, expected_set(row.get("answer"), domain)):
        raise ValueError(f"Réponse incompatible avec {model.solutions}.")
    seen = set()
    for candidate in [text, *row["alternatives"]]:
        parsed = solve_model(candidate, domain)
        if parsed.literal_answer:
            raise ValueError("Indiquer les relations avant résolution.")
        if not same_set(model.solutions, parsed.solutions):
            raise ValueError("Une variante modifie les solutions.")
        key = parsed.structure if parsed.isolated else parsed.form
        if key in seen or forms.setdefault(key, split) != split:
            raise ValueError("Modèle dupliqué ou présent dans plusieurs ensembles.")
        seen.add(key)
    row.update(equation=text, domain=domain, answer=str(row["answer"]))


def validate_references(row, split, forms):
    alternatives = row.get("alternatives", [])
    if not isinstance(alternatives, list) or not all(isinstance(s, str) for s in alternatives):
        raise ValueError("alternatives doit être une liste d'équations")
    row["alternatives"] = alternatives
    if ("equations" in row or "domain" in row or isinstance(row.get("answer"), str)):
        validate_models(row, split, forms)
        return
    normalized = []
    seen = set()
    for text in [row["equation"], *alternatives]:
        equation = explicit_products(text.strip())
        parsed = parse(equation)
        if parsed.answer is None:
            raise ValueError("il faut une unique solution entière strictement positive")
        if type(row.get("answer")) is not int or row["answer"] != parsed.answer:
            raise ValueError(f"answer incorrect ou absent, solution calculée : {parsed.answer}")
        if parsed.structure == tuple(sorted(("x", str(parsed.answer)))):
            raise ValueError("indiquer la mise en équation avant résolution")
        # Use the same keys as extended rows to catch cross-format duplicates.
        model = solve_model(equation, {"x": "positive integer"})
        key = model.structure if model.isolated else model.form
        if key in seen:
            raise ValueError("variante déjà couverte par le vérificateur")
        if forms.setdefault(key, split) != split:
            raise ValueError("même équation dans plusieurs ensembles")
        seen.add(key)
        normalized.append(equation)
    row["equation"] = normalized[0]
    row["alternatives"] = normalized[1:]


def load_corpus(path):
    splits = {name: [] for name in ("train", "validation", "test")}
    questions, groups, forms = set(), {}, {}
    for line, raw in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise ValueError("objet JSON attendu")
            if row.get("annotation_status", "annotated") != "annotated":
                raise ValueError("L'annotation n'est pas validée.")
            for key in ("question", "split", "group"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"champ {key} vide ou absent")
            if "equations" not in row and not isinstance(row.get("equation"), str):
                raise ValueError("Équation absente.")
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
            validate_references(row, split, forms)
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
        isolated = sum((solve_model(r["equation"], r["domain"]) if "domain" in r
                        else parse(r["equation"])).isolated for r in rows)
        print(f"{split}: {len(rows)} examples, {isolated} isolated references fail setup")

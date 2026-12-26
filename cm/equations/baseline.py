"""Fill the closest training template with numbers from the question."""
import re
import unicodedata
from difflib import SequenceMatcher

from .data import FAMILIES


def normalize(question):
    text = unicodedata.normalize("NFKD", question.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.findall(r"[a-z]+|[0-9]+", text))


def predict(question):
    if re.search(r"\d[.,]\d|-\d", question):
        raise ValueError("Seuls les entiers positifs sont pris en charge.")
    text = normalize(question)
    numbers = re.findall(r"\d+", text)
    masked = re.sub(r"\d+", "#", text)
    matches = []
    for family in FAMILIES.values():
        for template in family.train:
            slots = re.findall(r"\{(\d)\}", template)
            if len(slots) != len(numbers):
                continue
            reference = re.sub(r"\d+", "#", normalize(template))
            similarity = SequenceMatcher(None, reference, masked, autojunk=False).ratio()
            values = [n for _, n in sorted(zip(slots, numbers))]
            matches.append((similarity, family.formula.format(*values)))
    similarity, equation = max(matches, default=(0, ""))
    if similarity < 0.55:
        raise ValueError("Aucune formulation d'entraînement assez proche.")
    return equation

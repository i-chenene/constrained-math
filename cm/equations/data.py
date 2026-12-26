"""Synthetic problems. Each wording and numeric instance belongs to one split."""
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random

from cm.common import read
from .algebra import parse


@dataclass(frozen=True)
class Family:
    formula: str
    train: tuple[str, ...]
    validation: str
    test: str
    demo: tuple[int, ...]


# Placeholders follow formula order. The last demo value is the answer.
FAMILIES = {
    "ages": Family(
        "{0}+x=2*({1}+x)",
        ("Un père a {0} ans et son fils a {1} ans. Dans combien d'années le père aura-t-il le double de l'âge de son fils ?",
         "Une mère de {0} ans a une fille de {1} ans. Dans combien d'années sera-t-elle deux fois plus âgée que sa fille ?",
         "J'ai {1} ans et mon père a {0} ans. Dans combien d'années aura-t-il deux fois mon âge ?"),
        "Il a {0} ans et sa fille en a {1}. Combien d'années avant que son âge soit le double de celui de sa fille ?",
        "À {1} ans, Nina se demande dans combien d'années sa mère, qui a {0} ans, aura le double de son âge.",
        (42, 12, 18)),
    "rectangle": Family(
        "2*x+2*(x+{1})={0}",
        ("Un rectangle a un périmètre de {0} cm. Sa longueur mesure {1} cm de plus que sa largeur. Quelle est sa largeur ?",
         "La longueur d'un rectangle dépasse sa largeur de {1} cm. Son périmètre vaut {0} cm. Trouve sa largeur.",
         "Le périmètre d'un terrain rectangulaire est de {0} m. Sa longueur excède sa largeur de {1} m. Quelle est la largeur ?"),
        "Le périmètre d'un rectangle vaut {0} cm et sa longueur dépasse sa largeur de {1} cm. Calcule sa largeur.",
        "Une cour mesure {1} m de plus en longueur qu'en largeur. Quelle est sa largeur si son périmètre est de {0} m ?",
        (54, 3, 12)),
    "pirates": Family(
        "{0}/x-{0}/(x+{1})={2}",
        ("Des pirates se partagent {0} pièces d'or. S'ils étaient {1} de plus, chacun recevrait {2} pièces de moins. Combien sont-ils ?",
         "Un trésor de {0} pièces est réparti équitablement entre des pirates. Avec {1} pirates supplémentaires, chaque part diminuerait de {2} pièces. Combien y a-t-il de pirates au départ ?",
         "Si {1} marins rejoignaient l'équipage, chacun toucherait {2} pièces de moins sur les {0} pièces du butin. Quel est l'effectif actuel ?"),
        "Des corsaires partagent {0} pièces à parts égales. Avec {1} personnes en plus, chacun aurait {2} pièces de moins. Combien sont-ils initialement ?",
        "Avec {1} convives de plus, chaque invité recevrait {2} bonbons de moins. Il y a {0} bonbons à répartir également. Combien d'invités sont prévus ?",
        (240, 4, 5, 12)),
    "location": Family(
        "{0}+{1}*x={2}",
        ("Une location coûte {0} euros de frais fixes puis {1} euros par heure. Je paie {2} euros. Combien d'heures ai-je loué le vélo ?",
         "Pour louer un vélo, on paie {0} euros au départ puis {1} euros par heure. Pour {2} euros, combien d'heures peut-on rouler ?",
         "La location m'a coûté {2} euros, dont {0} euros fixes. Le tarif est de {1} euros par heure. Quelle a été la durée en heures ?"),
        "On facture {0} euros de forfait et {1} euros par heure. La facture atteint {2} euros. Combien d'heures ont été facturées ?",
        "J'ai dépensé {2} euros au total avec un droit d'entrée de {0} euros et un tarif horaire de {1} euros. Combien d'heures suis-je resté ?",
        (5, 3, 29, 8)),
}


def instances(name):
    for x, k in product(range(2, 33), range(2, 16)):
        if name == "ages":
            if 18 <= x + k <= 42:
                yield 2 * k + x, k, x
        elif name == "rectangle":
            yield 4 * x + 2 * k, k, x
        elif name == "location":
            for rate in range(2, 11):
                yield k, rate, k + rate * x, x
        elif name == "pirates":
            for drop in range(2, 12):
                # Both shares must be whole numbers of coins.
                share, remainder = divmod((x + k) * drop, k)
                if not remainder:
                    yield x * share, k, drop, x


def dataset():
    rng = Random(2026)
    splits = {key: [] for key in ("train", "validation", "test", "demo")}
    splits["challenge"] = read(Path(__file__).with_name("challenge.json"))
    reserved = {r["equation"] for r in splits["challenge"]}
    for row in splits["challenge"]:
        if parse(row["equation"]).answer != row["answer"]:
            raise ValueError(f"Inconsistent challenge label: {row}")
    for name, family in FAMILIES.items():
        pool = sorted(v for v in set(instances(name)) - {family.demo}
                      if family.formula.format(*v) not in reserved)
        rng.shuffle(pool)
        for split, count, templates in (("train", 192, family.train),
                                        ("validation", 32, (family.validation,)),
                                        ("test", 32, (family.test,)),
                                        ("demo", 1, family.train)):
            for i in range(count):
                *numbers, answer = family.demo if split == "demo" else pool.pop()
                wording = templates[i % len(templates)]
                equation = family.formula.format(*numbers)
                if parse(equation).answer != answer:
                    raise ValueError(f"Inconsistent label for {equation}")
                splits[split].append(dict(family=name, question=wording.format(*numbers),
                                          equation=equation, answer=answer))
    for rows in splits.values():
        rng.shuffle(rows)
    return splits


if __name__ == "__main__":
    from cm.common import OUT, save

    for split, rows in dataset().items():
        save(OUT / "equations/data" / f"{split}.json", rows)
        print(split, len(rows))

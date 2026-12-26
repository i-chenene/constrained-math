import argparse

from sympy import FiniteSet, latex

from .algebra import parse
from .data import dataset
from .model import predictor
from .relations import solve_model


def display_model(equation, domain):
    model = solve_model(equation, domain)
    names = ", ".join(model.names)
    values = model.solutions
    print(equation)
    if model.unique and isinstance(values, FiniteSet):
        point, = values
        point = (point,) if len(model.names) == 1 else point
        assignment = r",\quad ".join(f"{name}={latex(v)}" for name, v in zip(model.names, point))
        print(rf"\[{assignment}\]")
    else:
        lhs = f"({names})" if len(model.names) > 1 else names
        print(rf"\[{lhs}\in {latex(values)}\]")


def display(question, equation):
    parsed = parse(equation)
    if parsed.answer is None:
        raise ValueError("Il faut une unique solution entière strictement positive.")
    print(question)
    print(rf"\[{parsed.latex}\]")
    print(rf"\[x={parsed.answer}\]")


def main():
    parser = argparse.ArgumentParser(description="Énoncé français → équation et solution")
    parser.add_argument("question", nargs="?")
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--base", action="store_true", help="Utiliser Qwen avant entraînement.")
    model.add_argument("--adapter")
    parser.add_argument("--unguided", action="store_true", help="Laisser Qwen choisir les inconnues.")
    model.add_argument("--solve", help="Résoudre des relations séparées par un point-virgule.")
    parser.add_argument("--domain", action="append", metavar="NOM:DOMAINE",
                        help="Exemple : --domain 'x:integer, x>=0'. Répéter pour chaque inconnue.")
    args = parser.parse_args()
    try:
        domain = dict(v.split(":", 1) for v in args.domain) if args.domain else None
        if args.solve is not None:
            if args.unguided or args.question:
                parser.error("--solve attend uniquement des relations et leur domaine éventuel.")
            display_model(args.solve, domain)
            return
    except ValueError as exc:
        parser.error(str(exc))
    if domain and (args.unguided or not args.question):
        parser.error("--domain demande un énoncé en mode guidé.")
    translate = predictor(args.adapter, mode="unguided" if args.unguided else "guided")
    questions = [args.question] if args.question else [r["question"] for r in dataset()["demo"]]
    for question in questions:
        try:
            if args.unguided:
                display_model(translate(question), None)
            elif domain:
                display_model(translate(question, domain=domain), domain)
            else:
                display(question, translate(question))
        except ValueError as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()

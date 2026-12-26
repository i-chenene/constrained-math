import argparse

from .algebra import parse
from .baseline import predict
from .data import dataset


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
    args = parser.parse_args()
    questions = [args.question] if args.question else [r["question"] for r in dataset()["demo"]]
    for question in questions:
        try:
            display(question, predict(question))
        except ValueError as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()

"""Deduplicate canonical expression trees before assigning splits."""
from fractions import Fraction
from random import Random
from .common import CFG, OUT, save

SIZES = {"calibration": 128, "train": 512, "validation": 128, "test": 256}


def expression(rng, depth):
    if depth == 0:
        n = rng.randint(1, 20)
        return str(n), Fraction(n), ("number", n)
    split = rng.randrange(depth)
    left, a, left_key = expression(rng, split)
    right, b, right_key = expression(rng, depth - 1 - split)
    op = rng.choice("+-*/")
    children = [left_key, right_key]
    if op in "+*":
        # Flatten associative chains before sorting their commutative operands.
        children = sorted(term for key in children for term in
                          (key[1:] if key[0] == op else [key]))
    if op == "+":
        result = a + b
    elif op == "-":
        result = a - b
    elif op == "*":
        result = a * b
    else:
        result = a / b
    return f"({left} {op} {right})", result, (op, *children)


def generate():
    rng = Random(CFG["data_seed"])
    seen = set()
    for name, count in SIZES.items():
        rows = []
        while len(rows) < count:
            depth = 1 + len(rows) % 3
            try:
                expr, result, key = expression(rng, depth)
            except ZeroDivisionError:
                continue
            if key in seen:
                continue
            seen.add(key)
            rows.append(dict(id=repr(key), difficulty=depth, answer=str(result),
                             prompt=f"Compute {expr}. Give one exact number (integer, fraction or decimal). "
                                    "Keep any working brief. End with 'Final answer: <number>', or give just the number."))
        rng.shuffle(rows)
        save(OUT / "data" / f"{name}.json", rows)


if __name__ == "__main__":
    generate()


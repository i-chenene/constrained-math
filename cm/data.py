import operator
from fractions import Fraction
from random import Random

from .common import CFG, OUT, save

SIZES = {"calibration": 128, "train": 512, "validation": 128, "test": 256}
OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}


def expression(rng, depth):
    if depth == 0:
        n = rng.randint(1, 20)
        return str(n), Fraction(n), ("number", n)
    split = rng.randrange(depth)
    left, a, left_key = expression(rng, split)
    right, b, right_key = expression(rng, depth - 1 - split)
    op = rng.choice("+-*/")
    result = OPS[op](a, b)
    if op in "+*":
        # Ignore grouping and operand order when checking for duplicates.
        lhs = left_key[1:] if left_key[0] == op else (left_key,)
        rhs = right_key[1:] if right_key[0] == op else (right_key,)
        key = (op, *sorted(lhs + rhs))
    else:
        key = (op, left_key, right_key)
    return f"({left} {op} {right})", result, key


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
            prompt = (f"Compute {expr}. Give one exact number (integer, fraction or decimal). "
                      "Keep any working brief. End with 'Final answer: <number>', or give just the number.")
            rows.append(dict(id=repr(key), difficulty=depth, answer=str(result), prompt=prompt))
        rng.shuffle(rows)
        save(OUT / "data" / f"{name}.json", rows)


if __name__ == "__main__":
    generate()


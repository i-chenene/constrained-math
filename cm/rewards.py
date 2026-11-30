import re
from fractions import Fraction
from statistics import mean, median, quantiles

NUMBER = re.compile(r"[+-]?(?:\d+/\d+|\d+(?:\.\d+)?|\.\d+)", re.ASCII)
FIELD = re.compile(r"\bfinal\s+answer\s*:", re.I)


def answer(text):
    fields = list(FIELD.finditer(text))
    if len(fields) > 1:
        return None
    tail = text[fields[0].end():] if fields else text
    tail = tail.strip()
    if not NUMBER.fullmatch(tail):
        return None
    try:
        return Fraction(tail)
    except (ValueError, ZeroDivisionError):
        return None


def tokens(ids, eos):
    """Trim a generated suffix at its first sampled stop, including that ID."""
    for i, token in enumerate(ids):
        if token == eos:
            return i + 1, False
    return len(ids), True


def record(row, text, ids, eos):
    length, capped = tokens(ids, eos)
    value = answer(text)
    return dict(id=row["id"], difficulty=row["difficulty"], text=text, gold=row["answer"],
                correct=int(value == Fraction(row["answer"])), parsed=value is not None,
                length=length, capped=capped)


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["id"], []).append(row["correct"])
    correct = [r["length"] for r in rows if r["correct"]]
    lengths = [r["length"] for r in rows]
    return dict(draws=len(rows), accuracy=mean(r["correct"] for r in rows),
                median_length=median(lengths), p90_length=quantiles(lengths, n=10, method="inclusive")[8],
                length=mean(r["length"] for r in rows), correct_count=len(correct),
                length_correct=mean(correct) if correct else None,
                cap_rate=mean(r["capped"] for r in rows),
                parse_failure=mean(not r["parsed"] for r in rows),
                mixed=mean(min(g) != max(g) for g in groups.values()))


def relative_excess(tokens, budget):
    """Signed constraint residual, measured in multiples of the mean token budget."""
    return tokens / budget - 1.0


def lagrangian_score(correct, length, budget, price):
    """One draw of r - λc. One extra generated token costs λ/B reward units."""
    return correct - price * relative_excess(length, budget)


def next_price(price, mean_tokens, budget, eta):
    """Projected dual descent: dL/dλ = -E[c], so overspending increases λ."""
    return max(0.0, price + eta * relative_excess(mean_tokens, budget))


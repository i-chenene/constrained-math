import re
from fractions import Fraction
from statistics import mean, median, quantiles

NUMBER = re.compile(r"[+-]?(?:\d+/\d+|\d+(?:\.\d+)?|\.\d+)", re.ASCII)
FIELD = re.compile(r"\bfinal\s+answer\s*:", re.I)


def answer(text):
    parts = FIELD.split(text, maxsplit=2)
    if len(parts) > 2:
        return None
    tail = parts[-1].strip()
    if not NUMBER.fullmatch(tail):
        return None
    try:
        return Fraction(tail)
    except (ValueError, ZeroDivisionError):
        return None


def tokens(ids, eos):
    """Count the first EOS token, excluding any padding after it."""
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
        groups.setdefault(row["id"], set()).add(row["correct"])
    correct = [r["length"] for r in rows if r["correct"]]
    lengths = [r["length"] for r in rows]
    return dict(draws=len(rows), accuracy=mean(r["correct"] for r in rows),
                median_length=median(lengths), p90_length=quantiles(lengths, n=10, method="inclusive")[8],
                length=mean(lengths), correct_count=len(correct),
                length_correct=mean(correct) if correct else None,
                cap_rate=mean(r["capped"] for r in rows),
                parse_failure=mean(not r["parsed"] for r in rows),
                mixed=mean(len(outcomes) > 1 for outcomes in groups.values()))


def varying_groups(scores, size):
    return mean(len(set(scores[i:i + size])) > 1 for i in range(0, len(scores), size))


def relative_excess(tokens, budget):
    return tokens / budget - 1.0


def lagrangian_score(correct, length, budget, price):
    """Each extra token costs price / budget reward units."""
    return correct - price * relative_excess(length, budget)


def next_price(price, mean_tokens, budget, eta):
    return max(0.0, price + eta * relative_excess(mean_tokens, budget))


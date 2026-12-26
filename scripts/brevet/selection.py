"""Stage 6: turn reviewed exercises into dataset questions.

data/annotations/selection.jsonl holds one row per reading decision. A kept row names
the pieces to extract ("0-2,4" or "0-1,5:0,5:2" for single lines of a piece). The text
is always copied from the source, and a checksum detects any later change in parsing.
"""
import hashlib
import re

from .common import ANNOTATIONS, read_jsonl

SELECTION = ANNOTATIONS / "selection.jsonl"
REASONS = {
    "C": "direct computation",
    "E": "equation or formula already given",
    "F": "needs a figure, a table or a graph",
    "G": "formal algebra or geometry, no statement to translate",
    "A": "arithmetic (gcd, divisibility), not an equation",
    "M": "multiple choice",
    "X": "incomplete or inconsistent statement",
    "P": "probability or statistics",
}
TYPES = {"eq1": "first-degree equation", "eq2": "second-degree equation", "sys": "system of equations",
         "ineq": "inequality"}


def parse_spec(spec):
    """"0-2,5:0" -> [(0, None), (1, None), (2, None), (5, 0)]"""
    out = []
    for part in spec.split(","):
        m = re.fullmatch(r"(\d+)(?:-(\d+)|:(\d+)(?:-(\d+))?)?", part.strip())
        if not m:
            raise ValueError(f"bad piece selection {spec!r}")
        first = int(m[1])
        if m[3]:
            out += [(first, line) for line in range(int(m[3]), int(m[4] or m[3]) + 1)]
        else:
            out += [(k, None) for k in range(first, int(m[2] or first) + 1)]
    return out


def extract(exercise, spec):
    """Verbatim text of the selected pieces, with the source lines they come from."""
    chosen = parse_spec(spec)
    pieces = exercise["pieces"]
    labels = {k for k, _ in chosen if pieces[k]["role"] == "question"}
    texts, lines, previous = [], [], None
    for k, line in chosen:
        piece = pieces[k]
        text = piece["text"]
        if line is not None:
            text = re.sub(r"^(?:[a-h]|[ivx]+)\. ", "", text.split("\n")[line])
        if previous != k and piece["label"]:
            if piece["role"] != "question":
                text = f"• {text}"
            elif len(labels) > 1:
                text = f"{piece['label']} {text}"
        if text.strip():
            texts.append(text.strip())
        lines.append(tuple(piece["lines"]))
        previous = k
    return "\n".join(texts), sorted(set(lines))


def checksum(text):
    return hashlib.sha1(text.encode("utf8")).hexdigest()[:12]


def load():
    return read_jsonl(SELECTION)

"""A bounded equation language. Never evaluate text returned by a model."""
import ast
import re
from dataclasses import dataclass
from functools import lru_cache

from sympy import Poly, Symbol

X = Symbol("x")
ONE = Poly(1, X)
OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}


@dataclass(frozen=True)
class Term:
    num: Poly
    den: Poly
    key: str
    tex: str
    op: str = ""


def term(node):
    if isinstance(node, ast.Name) and node.id == "x":
        return Term(Poly(X, X), ONE, "x", "x")
    if isinstance(node, ast.Constant) and type(node.value) is int and node.value <= 99999:
        return Term(Poly(node.value, X), ONE, str(node.value), str(node.value))
    if not isinstance(node, ast.BinOp) or type(node.op) not in OPS:
        raise ValueError("Opération non prise en charge.")
    a, b = term(node.left), term(node.right)
    op = OPS[type(node.op)]
    keys = [a.key, b.key]
    if op in ("+", "*"):
        keys.sort()
    key = f"({keys[0]}{op}{keys[1]})"
    den = a.den * b.den
    if op in ("+", "-"):
        num = a.num * b.den + (1 if op == "+" else -1) * b.num * a.den
        rhs = f"({b.tex})" if op == "-" and b.op in ("+", "-") else b.tex
        tex = a.tex + op + rhs
    elif op == "*":
        num = a.num * b.num
        lhs, rhs = [f"({t.tex})" if t.op in ("+", "-") else t.tex for t in (a, b)]
        tex = lhs + ("" if rhs.startswith(("(", "x")) else r"\cdot ") + rhs
    else:
        if b.num.is_zero or b.den != ONE:
            raise ValueError("Diviseur nul ou fraction imbriquée.")
        # Keep factors even if they cancel, to exclude poles of the input.
        num, den = a.num, a.den * b.num
        tex = rf"\frac{{{a.tex}}}{{{b.tex}}}"
    return Term(num, den, key, tex, op)


@dataclass(frozen=True)
class Equation:
    structure: tuple[str, str]
    latex: str
    roots: tuple[int, ...]

    @property
    def answer(self):
        return self.roots[0] if len(self.roots) == 1 else None


@lru_cache(maxsize=4096)
def parse(text):
    if (len(text) > 96 or text.count("=") != 1 or text.count("x") > 4
            or not re.fullmatch(r"[0-9x+*/()= \-]+", text)):
        raise ValueError("Équation invalide.")
    # Support 2x and 2(12+x) as well as the explicit training syntax.
    text = re.sub(r"(?<=[0-9x)]) *(?=[x(])", "*", text)
    try:
        a, b = [term(ast.parse(s.strip(), mode="eval").body) for s in text.split("=")]
    except SyntaxError as exc:
        raise ValueError("Syntaxe invalide.") from exc
    residual = a.num * b.den - b.num * a.den
    if residual.is_zero or residual.degree() > 2:
        raise ValueError("Identité ou degré supérieur à deux.")
    roots = tuple(sorted(int(r) for r in residual.ground_roots()
                         if r.is_Integer and r > 0 and a.den.eval(r) and b.den.eval(r)))
    return Equation(tuple(sorted((a.key, b.key))), a.tex + "=" + b.tex, roots)


def score(prediction, equation, answer):
    """Distinguish solving the problem from preserving the reference operations."""
    try:
        eq = parse(prediction.strip())
    except ValueError:
        return dict(valid=False, unique=False, correct=False, structure=False)
    return dict(valid=True, unique=eq.answer is not None, correct=eq.answer == answer,
                structure=eq.structure == parse(equation).structure)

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

    def canonical(self):
        """Reduced function plus the original holes on the positive integers."""
        num, den = self.num, self.den
        if den != ONE:
            num, den = num.cancel(den, include=True)
        return Side(num, den, positive_roots(self.den))


def positive_roots(poly):
    """All positive integer roots of a nonzero polynomial in ZZ[x]."""
    if poly.degree() <= 0:
        return ()
    return tuple(sorted(int(r) for r in poly.ground_roots() if r.is_Integer and r > 0))


@dataclass(frozen=True)
class Side:
    num: Poly
    den: Poly
    holes: tuple[int, ...]

    @property
    def key(self):
        return (tuple(self.num.all_coeffs()), tuple(self.den.all_coeffs()), self.holes)


def term(node):
    if isinstance(node, ast.Name) and node.id == "x":
        return Term(Poly(X, X), ONE, "x", "x")
    if isinstance(node, ast.Constant) and type(node.value) is int and node.value <= 99999:
        return Term(Poly(node.value, X), ONE, str(node.value), str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        child = term(node.operand)
        if isinstance(node.op, ast.UAdd):
            return child
        text = f"({child.tex})" if child.op in ("+", "-", "neg") else child.tex
        return Term(-child.num, child.den, f"(-{child.key})", "-" + text, "neg")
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
        wrap = b.op == "neg" or (op == "-" and b.op in ("+", "-"))
        rhs = f"({b.tex})" if wrap else b.tex
        tex = a.tex + op + rhs
    elif op == "*":
        num = a.num * b.num
        lhs, rhs = [f"({t.tex})" if t.op in ("+", "-", "neg") else t.tex for t in (a, b)]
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
    sides: tuple[Side, Side]

    @property
    def form(self):
        """A fingerprint of the two partial functions, up to swapping sides."""
        return tuple(sorted(s.key for s in self.sides))

    @property
    def isolated(self):
        """One side simplifies to x and the other to a constant."""
        a, b = self.sides
        return any(u.num == Poly(X, X) and u.den == ONE and v.num.degree() <= 0
                   and v.den == ONE for u, v in ((a, b), (b, a)))

    @property
    def answer(self):
        return self.roots[0] if len(self.roots) == 1 else None


def explicit_products(text):
    if (len(text) > 96 or text.count("=") != 1 or not 1 <= text.count("x") <= 4
            or not re.fullmatch(r"[0-9x+*/()= \-]+", text)):
        raise ValueError("Équation invalide.")
    return re.sub(r"(?<=[0-9x)]) *(?=[x(])", "*", text)


@lru_cache(maxsize=4096)
def parse(text):
    text = explicit_products(text)
    try:
        a, b = [term(ast.parse(s.strip(), mode="eval").body) for s in text.split("=")]
    except SyntaxError as exc:
        raise ValueError("Syntaxe invalide.") from exc
    left, right = a.canonical(), b.canonical()
    # Clear the least common denominator, retaining every original exclusion.
    if left.den == right.den:
        residual = left.num - right.num
    else:
        common = left.den.gcd(right.den)
        residual = left.num * right.den.exquo(common) - right.num * left.den.exquo(common)
    if residual.is_zero or residual.degree() > 2:
        raise ValueError("Identité ou degré supérieur à deux.")
    roots = tuple(r for r in positive_roots(residual)
                  if r not in left.holes and r not in right.holes)
    return Equation(tuple(sorted((a.key, b.key))), a.tex + "=" + b.tex, roots, (left, right))


def score(prediction, equation, answer, alternatives=(), domain=None):
    """Compare with annotated models, never infer fidelity from a shared root."""
    if domain is not None or type(answer) is not int:
        from .relations import score_model
        return score_model(prediction, equation, answer, alternatives, domain)
    try:
        eq = parse(prediction.strip())
    except ValueError:
        return dict(valid=False, unique=False, solved=False, setup=False, correct=False, structure=False,
                    form=False, answer_only=False)
    references = [parse(text) for text in (equation, *alternatives)]
    correct = eq.answer == answer
    structure = any(eq.structure == ref.structure for ref in references)
    # For a reference such as x=6+12, simplifying the sides erases the entire
    # calculation. In that case require the original arithmetic tree.
    match = structure or (not eq.isolated and any(eq.form == ref.form for ref in references))
    return dict(valid=True, unique=eq.answer is not None, solved=eq.answer is not None,
                setup=not eq.isolated,
                correct=correct, structure=structure, form=correct and match,
                answer_only=correct and not match)

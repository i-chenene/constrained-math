"""Exact equations and inequalities written as text, solved with SymPy.

Language: numbers with a decimal point, one-letter unknowns (x, y, V_1), + - * / ^, sqrt(),
implicit products (3x, 2(x+1)) and = < <= > >=, possibly chained (0 <= x <= 5).
Text is parsed to a syntax tree and never evaluated.
"""
import ast
import re

from sympy import Eq, FiniteSet, Ge, Gt, Intersection, Le, Lt, Range, Rational, S, Symbol, Union, simplify, solve, solveset
from sympy import sqrt as root

TOKEN = re.compile(r"\s*(\d+(?:\.\d+)?|sqrt|[A-Za-z](?:_\d+)?|[-+*/^()])\s*")
COMPARISON = re.compile(r"(<=|>=|<|>|=)")
RELATIONS = {"=": Eq, "<": Lt, "<=": Le, ">": Gt, ">=": Ge}
SETS = {"real": S.Reals, "integer": S.Integers, "positive integer": S.Naturals,
        "nonnegative integer": S.Naturals0}


def symbol(name):
    return Symbol(name, real=True)


def expression(text):
    tokens, position = [], 0
    while position < len(text):
        m = TOKEN.match(text, position)
        if not m:
            raise ValueError(f"unreadable expression {text!r}")
        token, position = m[1], m.end()
        if tokens and re.match(r"[\w(]", token) and re.search(r"[\w)]$", tokens[-1]) and tokens[-1] != "sqrt":
            if token[0].isdigit() and tokens[-1][0].isdigit():
                raise ValueError(f"two numbers in a row in {text!r}")
            tokens.append("*")
        tokens.append("**" if token == "^" else token)
    try:
        return term(ast.parse(" ".join(tokens), mode="eval").body)
    except SyntaxError as exc:
        raise ValueError(f"unreadable expression {text!r}") from exc


def term(node):
    if isinstance(node, ast.Constant):
        return Rational(str(node.value))
    if isinstance(node, ast.Name):
        return symbol(node.id)
    if isinstance(node, ast.UnaryOp):
        return -term(node.operand) if isinstance(node.op, ast.USub) else term(node.operand)
    if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "sqrt" and len(node.args) == 1:
        return root(term(node.args[0]))
    if isinstance(node, ast.BinOp):
        a, b = term(node.left), term(node.right)
        match node.op:
            case ast.Add():
                return a + b
            case ast.Sub():
                return a - b
            case ast.Mult():
                return a * b
            case ast.Div() if b != 0:
                return a / b
            case ast.Pow() if b in (1, 2, 3):
                return a ** b
    raise ValueError("unsupported syntax")


def relations(text):
    """"0 <= x < 5" -> [0 <= x, x < 5]"""
    parts = COMPARISON.split(text)
    if len(parts) < 3:
        raise ValueError(f"no comparison in {text!r}")
    sides = [expression(p) for p in parts[::2]]
    return [RELATIONS[op](a, b, evaluate=False) for a, op, b in zip(sides, parts[1::2], sides[1:])]


def conditions(domain):
    """{"x": "integer, 0 <= x <= 5"} -> (sets by unknown, relations)"""
    sets, bounds = {}, []
    for name, text in domain.items():
        for part in map(str.strip, text.split(",")):
            if part in SETS:
                sets[symbol(name)] = SETS[part]
            else:
                bounds += relations(part)
    return sets, bounds


def domain_set(unknown, domain):
    sets, bounds = conditions(domain)
    return Intersection(sets.get(unknown, S.Reals), *(solveset(b, unknown, S.Reals) for b in bounds))


def holds(relation, values, positive):
    """False only when the relation is certainly false: parameters may leave it open."""
    signs = {p: Symbol(p.name, positive=True) for p in positive}
    return simplify(relation.subs(values).subs(signs)) != S.false


def lattice(found, unknowns, sets):
    """Integer points of a one-parameter family, when the domains leave finitely many."""
    free = set().union(*(v.free_symbols for v in found.values())) | (set(unknowns) - set(found))
    if len(free) != 1 or not free <= set(unknowns) or not all(sets.get(u, S.Reals) != S.Reals for u in unknowns):
        return None
    t = free.pop()
    point = {u: found.get(u, u) for u in unknowns}
    allowed = Intersection(sets[t], *(solveset(v >= sets[u].inf, t, S.Reals) for u, v in point.items()
                                      if u != t and sets[u] != S.Integers))
    if not allowed.is_finite_set or len(allowed) > 1000:
        return None
    return [{u: v.subs(t, k) for u, v in point.items()} for k in allowed]


def solutions(system, unknowns, domain=None):
    """All solutions: a list of {unknown: value}, or a set of reals for inequalities alone.

    Symbols that are not listed as unknowns are parameters. "0 < r" makes a parameter positive.
    """
    domain = domain or {}
    unknowns = [symbol(u) for u in unknowns]
    parsed = [r for text in system for r in relations(text)]
    equalities = [r for r in parsed if isinstance(r, Eq)]
    inequalities = [r for r in parsed if not isinstance(r, Eq)]
    if equalities:
        found = solve([r.lhs - r.rhs for r in equalities], unknowns, dict=True)
        sets, bounds = conditions(domain)
        if any(set(s) != set(unknowns) or v.free_symbols & set(unknowns) for s in found for v in s.values()):
            found = lattice(found[0], unknowns, sets) if len(found) == 1 else None
            if found is None:
                raise ValueError("the system does not determine every unknown")
        positive = [b.rhs for b in bounds if isinstance(b, Lt) and b.lhs == 0 and b.rhs.is_Symbol]
        return [s for s in found if all(holds(r, s, positive) for r in inequalities + bounds)
                and all(s[u] in values for u, values in sets.items() if u in s and s[u].is_number)]
    if len(unknowns) != 1:
        raise ValueError("inequalities in several unknowns are not supported")
    return Intersection(domain_set(unknowns[0], domain),
                        *(solveset(r, unknowns[0], S.Reals) for r in inequalities))


def answer(text):
    """"x = 3, y = 4 or x = 5, y = 0" or "x > 5/2" -> same types as solutions(). "none" is empty."""
    if text.strip() == "none":
        return []
    options = [[r for part in option.split(",") for r in relations(part)] for option in text.split(" or ")]
    if all(isinstance(r, Eq) for option in options for r in option):
        if not all(r.lhs.is_Symbol for option in options for r in option):
            raise ValueError("an answer reads unknown = value")
        return [{r.lhs: r.rhs for r in option} for option in options]
    names = {s for option in options for r in option for s in r.free_symbols}
    if len(names) != 1:
        raise ValueError("an answer with inequalities has one unknown")
    x = names.pop()
    return Union(*(Intersection(*(solveset(r, x, S.Reals) for r in option)) for option in options))


def points(found):
    """[{x: 1}, {x: 2}] -> {1, 2}, to compare a list of values with a set of reals."""
    if isinstance(found, list):
        return FiniteSet(*(v for s in found for v in s.values())) if all(len(s) == 1 for s in found) else None
    return FiniteSet(*found) if isinstance(found, Range) and found.is_finite_set else found


def same(found, expected):
    if isinstance(found, list) and isinstance(expected, list):
        def equal(a, b):
            return set(a) == set(b) and all(simplify(a[k] - b[k]) == 0 for k in a)
        return len(found) == len(expected) and all(any(equal(a, b) for b in expected) for a in found)
    return points(found) == points(expected)


def describe(found, unknown=None):
    """Text of a solution set, in the language read by answer()."""
    if isinstance(found, list):
        return " or ".join(", ".join(f"{k} = {v}" for k, v in s.items()).replace("**", "^") for s in found) or "none"
    if found is S.EmptySet:
        return "none"
    if isinstance(found, Union):
        return " or ".join(describe(part, unknown) for part in found.args)
    if isinstance(found, FiniteSet):
        return " or ".join(f"{unknown} = {v}" for v in found)
    if isinstance(found, Range):
        low, high = found.inf, found.sup
        if low == high:
            return f"{unknown} = {low}"
        return f"{unknown} >= {low}" if high.is_infinite else f"{low} <= {unknown} <= {high}"
    low, high = found.start, found.end
    if low.is_infinite:
        return f"{unknown} {'<' if found.right_open else '<='} {high}"
    if high.is_infinite:
        return f"{unknown} {'>' if found.left_open else '>='} {low}"
    return f"{low} {'<' if found.left_open else '<='} {unknown} {'<' if found.right_open else '<='} {high}"

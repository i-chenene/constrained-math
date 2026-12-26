"""Exact, bounded systems and inequalities for the brevet corpus.

Never pass a generated string to a symbolic evaluator. Only the syntax nodes
below can construct expressions. Keep divisors separately before cancellation.
"""
import ast
import re
from dataclasses import dataclass
from functools import lru_cache

from sympy import (Eq, FiniteSet, Ge, Gt, Intersection, Le, Lt, Poly, Range,
                   Rational, S, Symbol, Union, cancel, latex, linsolve, solveset, sqrt)
from sympy.polys.polyerrors import BasePolynomialError
from sympy.solvers.inequalities import solve_univariate_inequality

NAME = r"[A-Za-z](?:_[0-9]{1,2})?"
TOKEN = re.compile(rf"sqrt|{NAME}|[0-9]+(?:\.[0-9]+)?|[-+*/^()]")
COMPARE = re.compile(r"(<=|>=|=|<|>)")
OPS = {"=": Eq, "<": Lt, "<=": Le, ">": Gt, ">=": Ge}
DOMAINS = {"real": S.Reals, "integer": S.Integers, "positive integer": S.Naturals,
           "nonnegative integer": S.Naturals0}


@dataclass(frozen=True)
class Expression:
    value: object
    tree: str
    divisors: tuple = ()
    degree: int = 0


def expression(text):
    parts = []
    pos = 0
    previous = ""
    for match in TOKEN.finditer(text):
        if text[pos:match.start()].strip():
            raise ValueError("Caractère interdit.")
        token = match[0]
        if len(token) > 16:
            raise ValueError("Nombre trop long.")
        if (previous and previous != "sqrt" and (previous[-1].isalnum() or previous == ")")
                and (token[0].isalnum() or token == "(")):
            if previous[0].isdigit() and token[0].isdigit():
                raise ValueError("Nombres adjacents.")
            parts.append("*")
        parts.append("**" if token == "^" else token)
        previous, pos = token, match.end()
    if text[pos:].strip() or not parts or len(parts) > 64:
        raise ValueError("Expression invalide.")
    source = " ".join(parts)

    def visit(node):
        if isinstance(node, ast.Name) and re.fullmatch(NAME, node.id):
            return Expression(Symbol(node.id, real=True), node.id, (), 1)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            # Parse the original decimal digits, never the rounded Python float.
            value = Rational(source[node.col_offset:node.end_col_offset])
            return Expression(value, str(value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            a = visit(node.operand)
            if isinstance(node.op, ast.UAdd):
                return a
            return Expression(-a.value, f"(-{a.tree})", a.divisors, a.degree)
        if (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "sqrt"
                and len(node.args) == 1 and isinstance(node.args[0], ast.Constant)
                and type(node.args[0].value) is int and node.args[0].value <= 10000):
            return Expression(sqrt(node.args[0].value), f"sqrt({node.args[0].value})")
        if not isinstance(node, ast.BinOp):
            raise ValueError("Syntaxe non prise en charge.")
        a, b = visit(node.left), visit(node.right)
        op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "^"}.get(type(node.op))
        if op == "^" and not (isinstance(node.right, ast.Constant)
                              and (b.value == 2 or (b.value == 3 and not a.degree))):
            raise ValueError("Exposant interdit.")
        degree = 2*a.degree if op == "^" else a.degree + b.degree
        if degree > 12 or op is None:
            raise ValueError("Expression trop complexe.")
        keys = [a.tree, b.tree]
        if op in ("+", "*"):
            keys.sort()
        divisors = a.divisors + b.divisors
        if op == "/":
            if b.value.is_zero:
                raise ValueError("Division par zéro.")
            if b.value.free_symbols:
                divisors += (b.value.as_numer_denom()[0],)
        result = {"+": lambda: a.value+b.value, "-": lambda: a.value-b.value,
                  "*": lambda: a.value*b.value, "/": lambda: a.value/b.value,
                  "^": lambda: a.value**b.value}[op]()
        return Expression(result, f"({keys[0]}{op}{keys[1]})", divisors, degree)

    try:
        return visit(ast.parse(source, mode="eval").body)
    except SyntaxError as exc:
        raise ValueError("Expression invalide.") from exc


def relations(text):
    if (not text or len(text) > 256 or text.count(";") > 7 or len(COMPARE.findall(text)) > 12
            or text.count("^") > 4 or text.count("sqrt") > 4):
        raise ValueError("Modèle absent ou trop long.")
    for line in text.split(";"):
        parts = COMPARE.split(line)
        if len(parts) < 3 or (len(parts) > 3 and "=" in parts[1::2]):
            raise ValueError("Relation attendue.")
        sides = [expression(p) for p in parts[::2]]
        for a, op, b in zip(sides, parts[1::2], sides[1:]):
            if op in (">", ">="):
                a, b, op = b, a, op.replace(">", "<")
            yield a, op, b


def zeros(expr, x):
    if not expr.free_symbols:
        return S.Reals if expr == 0 else S.EmptySet
    if Poly(expr, x).degree() > 2:
        raise ValueError("Degré supérieur à deux.")
    roots = solveset(expr, x, domain=S.Reals)
    if not isinstance(roots, FiniteSet) and roots not in (S.EmptySet, S.Reals):
        raise ValueError("Racines indéterminées.")
    return roots


def one_variable(items, x, domain):
    result = domain
    for a, op, b in items:
        for divisor in a.divisors + b.divisors:
            result -= zeros(divisor, x)
        delta = cancel(a.value - b.value)
        num, den = delta.as_numer_denom()
        if op == "=":
            allowed = zeros(num, x)
        else:
            if any(Poly(p, x).degree() > 2 for p in (num, den)):
                raise ValueError("Inéquation de degré supérieur à deux.")
            relation = OPS[op](delta, 0)
            if relation in (S.true, S.false):
                allowed = S.Reals if relation is S.true else S.EmptySet
            else:
                allowed = solve_univariate_inequality(relation, x, relational=False)
        result = Intersection(result, allowed)
    return result


@lru_cache(maxsize=256)
def allowed_values(x, spec):
    domain = S.Reals
    bounds = []
    for part in map(str.strip, spec.split(",")):
        if part in DOMAINS:
            domain = Intersection(domain, DOMAINS[part])
        else:
            bounds.extend(relations(part))
    for a, _, b in bounds:
        if (a.value.free_symbols | b.value.free_symbols) != {x} or a.divisors or b.divisors:
            raise ValueError("Borne de domaine invalide.")
    return one_variable(bounds, x, domain)


def system(items, variables, domains):
    """Eliminate linear constraints first. At most one quadratic parameter remains."""
    linear, quadratic = [], []
    for a, op, b in items:
        if op != "=":
            continue
        num = cancel(a.value - b.value).as_numer_denom()[0]
        degree = Poly(num, *variables).total_degree()
        if degree > 2:
            raise ValueError("Système de degré supérieur à deux.")
        if degree <= 1:
            linear.append(num)
        else:
            # Clearing decimal denominators can scale two otherwise identical
            # quadratic parts differently. Normalize before subtracting them.
            quadratic.append(Poly(num, *variables).monic().as_expr())
    # Cancelling a shared quadratic part may reveal a linear constraint.
    # Keep the original equations for substitution and verification.
    for i, p in enumerate(quadratic):
        for q in quadratic[:i]:
            diff = Poly(p-q, *variables)
            if diff.total_degree() == 1:
                linear.append(diff.as_expr())
    if not linear:
        raise ValueError("Système sans équation linéaire.")
    affine = linsolve(linear, variables)
    if affine is S.EmptySet:
        return S.EmptySet
    point, = affine
    free = set().union(*(v.free_symbols for v in point))
    if not free:
        candidates = [point]
    elif len(free) == 1:
        t, = free
        remaining = S.Reals
        for equation in quadratic:
            remaining = Intersection(remaining, zeros(equation.subs(dict(zip(variables, point))), t))
        if remaining is S.Reals:
            # A single equation can determine a finite set on an integer lattice.
            # Bound the free coordinate first. Never enumerate an unbounded set.
            remaining = domains[variables.index(t)]
            for value, domain in zip(point, domains):
                if domain in (S.Naturals, S.Naturals0) and value.has(t):
                    remaining = Intersection(remaining, solve_univariate_inequality(
                        value >= domain.inf, t, relational=False))
            if not isinstance(remaining, Range) or remaining.size > 1024:
                raise ValueError("Système sous-déterminé.")
        candidates = [tuple(v.subs(t, root) for v in point) for root in remaining]
    else:
        raise ValueError("Système sous-déterminé.")
    valid = []
    for candidate in candidates:
        values = dict(zip(variables, candidate))
        if not all(domain.contains(v) is S.true for v, domain in zip(candidate, domains)):
            continue
        if any(d.subs(values).is_zero is not False for a, _, b in items
               for d in a.divisors + b.divisors):
            continue
        if all(OPS[op](a.value.subs(values), b.value.subs(values)) is S.true for a, op, b in items):
            valid.append(candidate)
    return FiniteSet(*valid)


@dataclass(frozen=True)
class Model:
    names: tuple
    solutions: object
    structure: tuple
    form: tuple
    isolated: bool
    latex: str

    @property
    def unique(self):
        return isinstance(self.solutions, FiniteSet) and len(self.solutions) == 1

    @property
    def literal_answer(self):
        return self.isolated and all(op == "=" and any(re.fullmatch(r"[0-9]+", t)
                                                      for t in (a, b))
                                     for op, a, b in self.structure)


def solve_model(text, domain=None):
    """Solve a conjunction, interpreting undeclared domains as real."""
    if not isinstance(text, str) or len(text) > 256:
        raise ValueError("Modèle invalide.")
    if domain is not None and (not isinstance(domain, dict) or
                               any(not isinstance(k, str) or not isinstance(v, str)
                                   or len(v) > 160 for k, v in domain.items())):
        raise ValueError("Domaine invalide.")
    try:
        return _solve(text, tuple(sorted(domain.items())) if domain is not None else None)
    except (NotImplementedError, TypeError, ArithmeticError, SyntaxError, BasePolynomialError) as exc:
        raise ValueError("Système non résolu.") from exc


@lru_cache(maxsize=2048)
def _solve(text, spec):
    items = list(relations(text))
    variables = sorted(set().union(*(p.free_symbols for a, _, b in items
                                     for p in (a.value, b.value, *a.divisors, *b.divisors))), key=str)
    names = tuple(map(str, variables))
    if not 1 <= len(variables) <= 4 or (spec is not None and names != tuple(k for k, _ in spec)):
        raise ValueError("Inconnues absentes, inattendues ou trop nombreuses.")
    domains = [allowed_values(x, dict(spec or ()).get(str(x), "real")) for x in variables]
    trees, forms, tex = [], [], []
    isolated = True
    for a, op, b in items:
        if cancel(a.value-b.value) == 0:
            raise ValueError("Relation triviale.")
        keys = []
        for side in (a, b):
            if len(variables) == 1:
                holes = Intersection(domains[0], Union(*(zeros(d, variables[0]) for d in side.divisors)))
            else:
                holes = tuple(sorted({str(cancel(d)) for d in side.divisors}))
            keys.append((str(cancel(side.value)), str(holes)))
        tree = [a.tree, b.tree]
        if op == "=":
            tree.sort()
            keys.sort()
        trees.append((op, *tree))
        forms.append((op, *keys))
        isolated &= ((cancel(a.value).is_Symbol and not b.value.free_symbols)
                     or (cancel(b.value).is_Symbol and not a.value.free_symbols))
        tex.append(latex(OPS[op](a.value, b.value, evaluate=False)))
    if len(variables) == 1:
        result = one_variable(items, variables[0], domains[0])
    else:
        result = system(items, variables, domains)
    if isinstance(result, Range) and result.size == 1:
        result = FiniteSet(result[0])
    return Model(names, result, tuple(sorted(trees)), tuple(sorted(forms)), isolated,
                 r" \quad ".join(tex))


def expected_set(answer, domain):
    """Interpret an annotation, including multiple assignments or intervals."""
    if type(answer) is int:
        answer = str(answer)
    if not isinstance(answer, str) or not answer.strip() or len(answer) > 512:
        raise ValueError("Réponse exacte attendue, par exemple x=1/3 ou x=2, y=4.")
    if answer.strip() == "none":
        return S.EmptySet
    result = S.EmptySet
    for option in answer.split(" or "):
        if not COMPARE.search(option) and len(domain) == 1:
            option = next(iter(domain)) + "=" + option
        assignments = option.replace(",", ";")
        if "=" in assignments and not any(op in assignments for op in "<>"):
            for part in assignments.split(";"):
                name, _, value = part.partition("=")
                if name.strip() not in domain or expression(value).value.free_symbols:
                    raise ValueError("La réponse doit donner la valeur de chaque variable.")
        values = solve_model(assignments, domain).solutions
        if values is S.EmptySet:
            raise ValueError("Réponse hors domaine.")
        result = Union(result, values)
    return result


def same_set(a, b):
    return a == b or a.symmetric_difference(b) is S.EmptySet


def score_model(prediction, equation, answer, alternatives=(), domain=None):
    ref = solve_model(equation, domain)
    domain = domain or dict.fromkeys(ref.names, "real")
    if not same_set(ref.solutions, expected_set(answer, domain)):
        raise ValueError("La réponse annotée ne correspond pas au modèle de référence.")
    try:
        candidate = solve_model(prediction.strip(), domain)
        correct = same_set(candidate.solutions, ref.solutions)
    except (ValueError, NotImplementedError, TypeError):
        return dict(valid=False, unique=False, solved=False, setup=False, correct=False,
                    structure=False, form=False, answer_only=False)
    refs = [ref, *(solve_model(text, domain) for text in alternatives)]
    structure = any(candidate.structure == r.structure for r in refs)
    match = structure or (not candidate.isolated and any(candidate.form == r.form for r in refs))
    return dict(valid=True, unique=candidate.unique, solved=candidate.solutions is not S.EmptySet,
                setup=not candidate.isolated, correct=correct, structure=structure,
                form=correct and match, answer_only=correct and not match)

"""Small frozen regular-expression algebra used by state elimination."""

from dataclasses import dataclass
import re


class RegexExpr:
    pass


@dataclass(frozen=True, slots=True)
class Empty(RegexExpr):
    pass


@dataclass(frozen=True, slots=True)
class Epsilon(RegexExpr):
    pass


@dataclass(frozen=True, slots=True)
class Literal(RegexExpr):
    token: str


@dataclass(frozen=True, slots=True)
class UnionExpr(RegexExpr):
    terms: tuple[RegexExpr, ...]


@dataclass(frozen=True, slots=True)
class Concat(RegexExpr):
    factors: tuple[RegexExpr, ...]


@dataclass(frozen=True, slots=True)
class Star(RegexExpr):
    expression: RegexExpr


EMPTY = Empty()
EPSILON = Epsilon()


def _key(expression):
    if isinstance(expression, Empty):
        return (0,)
    if isinstance(expression, Epsilon):
        return (1,)
    if isinstance(expression, Literal):
        return (2, expression.token)
    if isinstance(expression, Star):
        return (3, _key(expression.expression))
    if isinstance(expression, Concat):
        return (4, tuple(_key(item) for item in expression.factors))
    return (5, tuple(_key(item) for item in expression.terms))


def union(*expressions):
    terms = set()
    for expression in expressions:
        if isinstance(expression, Empty):
            continue
        if isinstance(expression, UnionExpr):
            terms.update(expression.terms)
        else:
            terms.add(expression)
    if not terms:
        return EMPTY
    ordered = tuple(sorted(terms, key=_key))
    if len(ordered) == 1:
        return ordered[0]
    return UnionExpr(ordered)


def concat(*expressions):
    factors = []
    for expression in expressions:
        if isinstance(expression, Empty):
            return EMPTY
        if isinstance(expression, Epsilon):
            continue
        if isinstance(expression, Concat):
            factors.extend(expression.factors)
        else:
            factors.append(expression)
    if not factors:
        return EPSILON
    if len(factors) == 1:
        return factors[0]
    return Concat(tuple(factors))


def star(expression):
    if isinstance(expression, (Empty, Epsilon)):
        return EPSILON
    if isinstance(expression, Star):
        return expression
    return Star(expression)


def _render(expression, parent_precedence=0):
    if isinstance(expression, Empty):
        return "(?!)"
    if isinstance(expression, Epsilon):
        return ""
    if isinstance(expression, Literal):
        return re.escape(expression.token)
    if isinstance(expression, UnionExpr):
        rendered = "|".join(_render(term, 1) for term in expression.terms)
        return f"(?:{rendered})" if parent_precedence > 1 else rendered
    if isinstance(expression, Concat):
        rendered = "".join(_render(factor, 2) for factor in expression.factors)
        return f"(?:{rendered})" if parent_precedence > 2 else rendered
    rendered = _render(expression.expression, 3)
    if isinstance(expression.expression, (Literal, Star)):
        value = f"{rendered}*"
    else:
        value = f"(?:{rendered})*"
    return f"(?:{value})" if parent_precedence > 3 else value


def render(expression):
    return _render(expression)

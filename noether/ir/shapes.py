"""Shape algebra: concrete and symbolic dimensions.

JAX gives us symbolic dims as ``jax._src.export.shape_poly._DimExpr`` objects.
Rather than depend on that private structure we parse their string form, which
is stable and documented (``n``, ``n - 1``, ``2*n``, ``n^2``).  The parsed form
is a small expression tree we can render into Lean naturals and evaluate in
Python for the reference interpreter.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Union

import numpy as np

from ..errors import UnsupportedShape


class DimExpr:
    """Base for symbolic dimension expressions."""

    def vars(self) -> frozenset[str]:
        raise NotImplementedError

    def eval(self, env: Mapping[str, int]) -> int:
        raise NotImplementedError

    def to_lean(self) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class DimVar(DimExpr):
    name: str

    def vars(self):
        return frozenset({self.name})

    def eval(self, env):
        return env[self.name]

    def to_lean(self):
        return self.name

    def __str__(self):
        return self.name

    __repr__ = __str__


@dataclass(frozen=True)
class DimOp(DimExpr):
    """Binary dimension arithmetic: ``+``, ``-``, ``*``, ``^``."""

    op: str
    lhs: Dim
    rhs: Dim

    def vars(self):
        return dim_vars(self.lhs) | dim_vars(self.rhs)

    def eval(self, env):
        a, b = eval_dim(self.lhs, env), eval_dim(self.rhs, env)
        if self.op == "+":
            return a + b
        if self.op == "-":
            return a - b
        if self.op == "*":
            return a * b
        if self.op == "^":
            return a**b
        raise UnsupportedShape(f"unknown dim operator {self.op!r}")

    def to_lean(self):
        a = dim_to_lean(self.lhs)
        b = dim_to_lean(self.rhs)
        return f"({a} {'^' if self.op == '^' else self.op} {b})"

    def __str__(self):
        return f"({self.lhs} {self.op} {self.rhs})"

    __repr__ = __str__


Dim = Union[int, DimVar, DimOp]
Shape = tuple


def dim_vars(d: Dim) -> frozenset[str]:
    return frozenset() if isinstance(d, int) else d.vars()


def eval_dim(d: Dim, env: Mapping[str, int]) -> int:
    return d if isinstance(d, int) else d.eval(env)


def dim_to_lean(d: Dim) -> str:
    return str(d) if isinstance(d, int) else d.to_lean()


def shape_vars(shape: Shape) -> frozenset[str]:
    out: frozenset[str] = frozenset()
    for d in shape:
        out |= dim_vars(d)
    return out


def eval_shape(shape: Shape, env: Mapping[str, int]) -> tuple[int, ...]:
    return tuple(eval_dim(d, env) for d in shape)


# --------------------------------------------------------------------------
# Parsing JAX symbolic dimensions
# --------------------------------------------------------------------------

_TOKEN = re.compile(r"\s*(\d+|[A-Za-z_][A-Za-z_0-9]*|\*\*|[-+*^()])")
_PREC = {"+": 1, "-": 1, "*": 2, "^": 3}


def _tokenize(s: str) -> list[str]:
    toks, pos = [], 0
    while pos < len(s):
        m = _TOKEN.match(s, pos)
        if not m:
            raise UnsupportedShape(
                f"cannot parse symbolic dimension {s!r}: unexpected character "
                f"at position {pos}"
            )
        tok = m.group(1)
        toks.append("^" if tok == "**" else tok)
        pos = m.end()
    return toks


def parse_dim(s: str) -> Dim:
    """Parse a symbolic-dimension string into a :class:`Dim`.

    Supports ``+ - * ^`` over non-negative integers and identifiers.  Anything
    else -- notably the ``mod``/``floordiv`` that JAX introduces when lowering
    ``jnp.roll`` at a symbolic length -- is rejected with a pointed message,
    because those shapes signal that structure was lost (see DESIGN.md section 6).
    """
    toks = _tokenize(s)
    pos = 0

    def atom() -> Dim:
        nonlocal pos
        if pos >= len(toks):
            raise UnsupportedShape(f"unexpected end of symbolic dimension {s!r}")
        tok = toks[pos]
        if tok == "(":
            pos += 1
            e = expr(0)
            if pos >= len(toks) or toks[pos] != ")":
                raise UnsupportedShape(f"unbalanced parentheses in {s!r}")
            pos += 1
            return e
        if tok == "-":  # unary minus
            pos += 1
            return DimOp("-", 0, atom())
        pos += 1
        if tok.isdigit():
            return int(tok)
        if tok.isidentifier():
            if pos < len(toks) and toks[pos] == "(":
                raise UnsupportedShape(
                    f"symbolic dimension {s!r} contains the call {tok}(...). "
                    "Non-affine index arithmetic in a shape usually means an "
                    "idiom was lowered away -- see `noether.numpy` for shape-"
                    "preserving versions of roll/diff/mean."
                )
            return DimVar(tok)
        raise UnsupportedShape(f"unexpected token {tok!r} in symbolic dimension {s!r}")

    def expr(min_prec: int) -> Dim:
        nonlocal pos
        lhs = atom()
        while pos < len(toks) and toks[pos] in _PREC and _PREC[toks[pos]] >= min_prec:
            op = toks[pos]
            pos += 1
            rhs = expr(_PREC[op] + 1)
            lhs = _fold(op, lhs, rhs)
        return lhs

    out = expr(0)
    if pos != len(toks):
        raise UnsupportedShape(f"trailing tokens in symbolic dimension {s!r}")
    return out


def _fold(op: str, lhs: Dim, rhs: Dim) -> Dim:
    """Constant-fold so ``2*3`` never reaches Lean as an expression."""
    if isinstance(lhs, int) and isinstance(rhs, int):
        return DimOp(op, lhs, rhs).eval({})
    if op == "+" and lhs == 0:
        return rhs
    if op in ("+", "-") and rhs == 0:
        return lhs
    if op == "*" and (lhs == 1):
        return rhs
    if op == "*" and (rhs == 1):
        return lhs
    return DimOp(op, lhs, rhs)


def dim_add(a: Dim, b: Dim) -> Dim:
    return _fold("+", a, b)


def dim_sub(a: Dim, b: Dim) -> Dim:
    return _fold("-", a, b)


def dim_mul(a: Dim, b: Dim) -> Dim:
    return _fold("*", a, b)


# --------------------------------------------------------------------------
# Comparing sizes written two ways
# --------------------------------------------------------------------------


def _poly(d: Dim) -> dict[tuple[tuple[str, int], ...], int] | None:
    """`d` as a polynomial with integer coefficients, monomial -> coefficient, reading `-` as
    the integers' subtraction (JAX's reading: every symbolic size is at least 1, and a shape
    such as `n - 1` is one JAX has checked is not negative). None for what is not a polynomial."""

    def mono_mul(a, b):
        out: dict[str, int] = dict(a)
        for v, k in b:
            out[v] = out.get(v, 0) + k
        return tuple(sorted(out.items()))

    def add(p, q, sign=1):
        out = dict(p)
        for m, c in q.items():
            out[m] = out.get(m, 0) + sign * c
        return {m: c for m, c in out.items() if c}

    def go(e):
        if isinstance(e, int):
            return {(): e} if e else {}
        if isinstance(e, DimVar):
            return {((e.name, 1),): 1}
        if isinstance(e, DimOp):
            a, b = go(e.lhs), go(e.rhs)
            if a is None or b is None:
                return None
            if e.op == "+":
                return add(a, b)
            if e.op == "-":
                return add(a, b, -1)
            if e.op == "*":
                out: dict = {}
                for ma, ca in a.items():
                    for mb, cb in b.items():
                        out = add(out, {mono_mul(ma, mb): ca * cb})
                return out
            if e.op == "^" and isinstance(e.rhs, int) and e.rhs >= 0:
                acc = {(): 1}
                for _ in range(e.rhs):
                    nxt: dict = {}
                    for ma, ca in acc.items():
                        for mb, cb in a.items():
                            nxt = add(nxt, {mono_mul(ma, mb): ca * cb})
                    acc = nxt
                return acc
        return None

    return go(d)


def _eval_nat(d: Dim, env: Mapping[str, int]) -> int:
    """`d` at `env` the way Lean's `ℕ` computes it: `a - b` is 0 when `b > a`."""
    if isinstance(d, int):
        return d
    if isinstance(d, DimVar):
        return env[d.name]
    a, b = _eval_nat(d.lhs, env), _eval_nat(d.rhs, env)
    if d.op == "-":
        return max(a - b, 0)
    return DimOp(d.op, a, b).eval({})


def _grid(names: frozenset[str], lo: int, hi: int):
    import itertools

    ordered = sorted(names)
    for values in itertools.product(range(lo, hi + 1), repeat=len(ordered)):
        yield dict(zip(ordered, values))


def dims_equal(a: Dim, b: Dim) -> str:
    """How two sizes compare: ``"same"`` when they are one expression, ``"always"`` when they
    agree at every natural number (`1 + n` and `n + 1`: Lean's `omega` can show it), ``"jax"``
    when they agree only with every name at least 1, as JAX assumes (`1 + (n - 1)` and `n`, which
    at `n = 0` are 1 and 0), and ``"never"`` otherwise. The middle two are checked on small
    values, together with the polynomial normal form; Lean checks the claim itself."""
    if a == b:
        return "same"
    pa, pb = _poly(a), _poly(b)
    if pa is None or pb is None or pa != pb:
        return "never"
    names = dim_vars(a) | dim_vars(b)
    if len(names) > 4:
        return "never"
    if all(_eval_nat(a, env) == _eval_nat(b, env) for env in _grid(names, 0, 4)):
        return "always"
    if all(_eval_nat(a, env) == _eval_nat(b, env) for env in _grid(names, 1, 5)):
        return "jax"
    return "never"


def dim_le_always(a: Dim, b: Dim) -> bool | None:
    """Whether `a ≤ b` at every natural number, on small values: True, False when it fails only
    at a name 0 (where JAX would not look), None when it fails with every name at least 1."""
    names = dim_vars(a) | dim_vars(b)
    if len(names) > 4:
        return True
    if all(_eval_nat(a, env) <= _eval_nat(b, env) for env in _grid(names, 0, 4)):
        return True
    if all(_eval_nat(a, env) <= _eval_nat(b, env) for env in _grid(names, 1, 5)):
        return False
    return None


def from_jax_dim(d) -> Dim:
    """Convert one JAX dimension (``int`` or ``_DimExpr``) to a :class:`Dim`."""
    if isinstance(d, (int, np.integer)):
        return int(d)
    return parse_dim(str(d))


def from_jax_shape(shape) -> Shape:
    return tuple(from_jax_dim(d) for d in shape)

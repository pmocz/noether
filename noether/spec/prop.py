"""The propositional layer.

Values inside a property are ordinary JAX -- traced, lowered, and emitted like
any other kernel code.  Only the *logical skeleton* is Noether's own, and it is
deliberately tiny: equality, the four order relations, conjunction, implication
and quantification over indices.

The split matters.  Users write ``jnp.sum(out) == jnp.sum(u)``-shaped maths in
the language they already know, and touch this module only for the connectives.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from ..errors import SpecError


class Prop:
    """A proposition about traced values."""

    def leaves(self) -> Iterator[Slot]:
        raise NotImplementedError

    def map_leaves(self, fn: Callable[[Any], Any]) -> Prop:
        raise NotImplementedError


@dataclass(frozen=True)
class Slot:
    """A placeholder for a value that was collected during tracing.

    After the trace, ``index`` selects the corresponding output of the traced
    function, so the Prop skeleton and the IR share exactly one let-chain.
    """

    index: int


@dataclass(frozen=True)
class Compare(Prop):
    op: str  # "=" | "≤" | "<" | "≥" | ">" | "≠"
    lhs: Any
    rhs: Any

    def leaves(self):
        yield self.lhs
        yield self.rhs

    def map_leaves(self, fn):
        return Compare(self.op, fn(self.lhs), fn(self.rhs))


@dataclass(frozen=True)
class Conj(Prop):
    parts: tuple[Prop, ...]

    def leaves(self):
        for p in self.parts:
            yield from p.leaves()

    def map_leaves(self, fn):
        return Conj(tuple(p.map_leaves(fn) for p in self.parts))


@dataclass(frozen=True)
class Disj(Prop):
    parts: tuple[Prop, ...]

    def leaves(self):
        for p in self.parts:
            yield from p.leaves()

    def map_leaves(self, fn):
        return Disj(tuple(p.map_leaves(fn) for p in self.parts))


@dataclass(frozen=True)
class Implies(Prop):
    hyp: Prop
    concl: Prop

    def leaves(self):
        yield from self.hyp.leaves()
        yield from self.concl.leaves()

    def map_leaves(self, fn):
        return Implies(self.hyp.map_leaves(fn), self.concl.map_leaves(fn))


@dataclass(frozen=True)
class Not(Prop):
    inner: Prop

    def leaves(self):
        yield from self.inner.leaves()

    def map_leaves(self, fn):
        return Not(self.inner.map_leaves(fn))


@dataclass(frozen=True)
class ForallIdx(Prop):
    """``∀ i, P(i)`` over the index set of a traced array.

    ``body`` receives a symbolic index and returns a proposition about the
    indexed elements; the array being indexed is identified by ``over``.
    """

    over: Any  # a traced array, becomes a Slot
    body: Callable[[Any], Prop]
    _expanded: Prop | None = None
    ivar: IndexVar | None = None

    def leaves(self):
        yield self.over
        if self._expanded is not None:
            yield from self._expanded.leaves()

    def map_leaves(self, fn):
        return ForallIdx(
            fn(self.over),
            self.body,
            self._expanded.map_leaves(fn) if self._expanded is not None else None,
            self.ivar,
        )


@dataclass(frozen=True)
class HasDeriv(Prop):
    """``value``, as a function of the scalar parameter ``wrt``, has derivative ``deriv`` there.

    Both values are rank 0. Lean states it as ``HasDerivAt (fun wrt => value) deriv wrt``, with
    every other parameter held fixed.
    """

    value: Any
    wrt: str
    deriv: Any

    def leaves(self):
        yield self.value
        yield self.deriv

    def map_leaves(self, fn):
        return HasDeriv(fn(self.value), self.wrt, fn(self.deriv))


@dataclass(frozen=True)
class Accuracy(Prop):
    """``value``, with each sample parameter set to ``f (x + offset * step)``, approximates the
    ``derivative``-th derivative of ``f`` at ``x`` with error at most
    ``constant * M * step ^ order``, for every ``f`` whose ``(degree + 1)``-th derivative is
    bounded by ``M``. ``weights`` are the stencil's, the proof's hint and not part of the claim.
    """

    value: Any
    samples: tuple[tuple[str, Exact], ...]
    step: str
    derivative: int
    order: int
    degree: int
    constant: Exact
    weights: tuple[Exact, ...]

    def leaves(self):
        yield self.value

    def map_leaves(self, fn):
        return Accuracy(
            fn(self.value), self.samples, self.step, self.derivative, self.order, self.degree,
            self.constant, self.weights,
        )


# --------------------------------------------------------------------------
# The user-facing constructors
# --------------------------------------------------------------------------


def eq(lhs, rhs) -> Prop:
    """``lhs = rhs``.  On arrays this is *extensional* equality, not
    elementwise comparison -- Lean proves the two tensors equal as functions."""
    return Compare("=", lhs, rhs)


def ne(lhs, rhs) -> Prop:
    return Compare("≠", lhs, rhs)


def le(lhs, rhs) -> Prop:
    return Compare("≤", lhs, rhs)


def lt(lhs, rhs) -> Prop:
    return Compare("<", lhs, rhs)


def ge(lhs, rhs) -> Prop:
    return Compare("≥", lhs, rhs)


def gt(lhs, rhs) -> Prop:
    return Compare(">", lhs, rhs)


def and_(*parts: Prop) -> Prop:
    parts = tuple(_check(p) for p in parts)
    if not parts:
        raise SpecError("and_() needs at least one proposition")
    return parts[0] if len(parts) == 1 else Conj(parts)


def or_(*parts: Prop) -> Prop:
    parts = tuple(_check(p) for p in parts)
    if not parts:
        raise SpecError("or_() needs at least one proposition")
    return parts[0] if len(parts) == 1 else Disj(parts)


def implies(hyp: Prop, concl: Prop) -> Prop:
    return Implies(_check(hyp), _check(concl))


def not_(inner: Prop) -> Prop:
    return Not(_check(inner))


def forall_idx(over, body: Callable[[Any], Prop]) -> Prop:
    """``∀ i, body(i)`` ranging over the indices of the array ``over``.

    Inside ``body``, index the array with ``nth.at(arr, i)``.
    """
    return ForallIdx(over, body)


@dataclass(frozen=True)
class Exact:
    """An exact rational in a proposition, emitted as ``(num/den : ℝ)`` rather than traced as a
    double: ``eq(gamma, exact(5, 3))`` says gamma is 5/3, which no float literal does."""

    num: int
    den: int = 1


def exact(num, den: int = 1) -> Exact:
    """The rational ``num/den``; ``num`` may also be a ``fractions.Fraction``."""
    from fractions import Fraction

    q = Fraction(num) / den
    return Exact(q.numerator, q.denominator)


def has_deriv(value, wrt: str, equals) -> Prop:
    """``value`` has derivative ``equals`` in the kernel parameter named ``wrt``, the others
    held fixed: ``HasDerivAt (fun wrt => value) equals wrt``. ``wrt`` must be a rank-0
    parameter, and both values rank 0."""
    if not isinstance(wrt, str):
        raise SpecError("has_deriv takes the parameter's name, e.g. has_deriv(e, 't', c)")
    return HasDeriv(value, wrt, equals)


def nonneg(arr) -> Prop:
    """Every element is ``≥ 0``.

    Emitted as ``Tensor.Nonneg e`` rather than the unfolded ``∀ i, 0 ≤ e i``.
    The two are definitionally the same statement, but the named form lets
    ``noether_pos`` decompose it through the structure of ``e``; the raw
    quantified form would need the hypothesis instantiated at every index term
    in the goal, which no standard tactic does.
    """
    return Pointwise("nonneg", arr)


def positive(arr) -> Prop:
    """Every element is ``> 0``."""
    return Pointwise("positive", arr)


@dataclass(frozen=True)
class Pointwise(Prop):
    """A named pointwise sign property of a whole tensor."""

    kind: str  # "nonneg" | "positive"
    over: Any

    def leaves(self):
        yield self.over

    def map_leaves(self, fn):
        return Pointwise(self.kind, fn(self.over))


@dataclass(frozen=True)
class Indexed:
    """``arr[i]`` for a symbolic index -- resolved by the emitter."""

    array: Any
    index: IndexVar


@dataclass(frozen=True)
class IndexVar:
    name: str


def at(arr, i: IndexVar) -> Indexed:
    if not isinstance(i, IndexVar):
        raise SpecError(
            "nth.at() takes the index bound by forall_idx; for a concrete "
            "element just index the array with Python (arr[3])"
        )
    return Indexed(arr, i)


def _check(p: Prop) -> Prop:
    if not isinstance(p, Prop):
        raise SpecError(
            f"expected a Noether proposition, got {type(p).__name__}. "
            "Python's `==` on JAX arrays builds an elementwise array, not a "
            "proposition -- use nth.eq(a, b)."
        )
    return p


def walk(p: Prop) -> Iterator[Prop]:
    yield p
    if isinstance(p, (Conj, Disj)):
        for q in p.parts:
            yield from walk(q)
    elif isinstance(p, Implies):
        yield from walk(p.hyp)
        yield from walk(p.concl)
    elif isinstance(p, Not):
        yield from walk(p.inner)
    elif isinstance(p, ForallIdx) and p._expanded is not None:
        yield from walk(p._expanded)

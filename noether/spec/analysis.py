"""Properties of a scheme's analysis: bounds, order, energy and derivatives.

These say what a numerical analyst proves about a scheme by hand before trusting it: that the
state stays in a box or a region, that the update is monotone, that the operator is self-adjoint
or dissipative or satisfies summation by parts, and that a hand-written derivative is the true
one.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import jax.numpy as jnp

from ..errors import SpecError
from . import prop as P
from .properties import Property
from .structure import _call, _check_names, _fields, _fresh, _names, _with_params


def _rank(v: Any) -> int:
    return len(getattr(v, "shape", ()))


def _bound(b: Any, kw: Mapping[str, Any], what: str) -> Any:
    """A bound is a number, or a function of kernel parameters by name: ``lambda cmax: -cmax``."""
    if callable(b):
        return _with_params(b, (), kw, what)
    return b


def _in_box(v: Any, lo: Any, hi: Any) -> P.Prop:
    """Every entry of ``v`` lies in ``[lo, hi]``; a missing bound is no constraint."""

    def at(x):
        parts = []
        if lo is not None:
            parts.append(P.le(lo, x))
        if hi is not None:
            parts.append(P.le(x, hi))
        return P.and_(*parts)

    if _rank(v) == 0:
        return at(v)
    return P.forall_idx(v, lambda i: at(P.at(v, i)))


def _props(p: Any, what: str) -> list[P.Prop]:
    ps = list(p) if isinstance(p, (list, tuple)) else [p]
    for q in ps:
        if not isinstance(q, P.Prop):
            raise SpecError(f"{what}: the region must return propositions, got {type(q).__name__}")
    return ps


def _single(fn, specs, kw, what: str, **overrides):
    out = _call(fn, specs, kw, **overrides)
    if isinstance(out, (tuple, list)):
        raise SpecError(f"{what}: the kernel returns {len(out)} fields; this property needs one")
    return out


@dataclass
class Bounded(Property):
    """Every entry of the output lies in ``[lo, hi]``, when the inputs lie in theirs.

    ``given`` bounds the inputs: ``given={"u": (0.0, 1.0)}``. A bound is a number, ``None`` for
    no bound, or a function of the kernel's parameters by name, so a box can depend on a
    parameter: ``lo=lambda umin: umin``. A limiter that clips, a gate that saturates and an
    upwind step under its CFL condition are the uses.
    """

    lo: Any = None
    hi: Any = None
    given: Mapping[str, tuple[Any, Any]] = field(default_factory=dict)
    key: str = "bounded"

    def describe(self):
        lo = "-∞" if self.lo is None else _show(self.lo)
        return f"bounded in [{lo}, {_show(self.hi)}]"

    def obligations(self, fn, specs, source):
        if self.lo is None and self.hi is None:
            raise SpecError("Bounded needs lo=, hi= or both")
        _check_names(self.key, list(self.given), specs)

        def build(**kw):
            hyps = [
                _in_box(kw[a], _bound(lo, kw, self.key), _bound(hi, kw, self.key))
                for a, (lo, hi) in self.given.items()
            ]
            lo, hi = _bound(self.lo, kw, self.key), _bound(self.hi, kw, self.key)
            out = _fields(_call(fn, specs, kw))
            return hyps, P.and_(*[_in_box(v, lo, hi) for v in out])

        return [self._obligation(f"{fn.__name__}_bounded", build, specs, source)]


def _show(b):
    """A bound as the description shows it: ``lambda lo: lo`` reads as ``lo``."""
    if b is None:
        return "∞"
    if not callable(b):
        return str(b)
    name = getattr(b, "__name__", "bound")
    if name != "<lambda>":
        return name
    import inspect

    return ", ".join(inspect.signature(b).parameters) or "bound"


@dataclass
class InvariantRegion(Property):
    """``x ∈ R → f(x) ∈ R``: the step keeps the state in a region.

    ``region`` takes the state's fields, in the order ``of`` names them, and returns a
    proposition or a list of them: ``region=lambda rho, e: [nth.positive(rho),
    nth.positive(e)]``. The kernel returns the same fields, in the same order. A density and an
    energy that stay positive, a probability that stays in ``[0, 1]`` are the uses.
    """

    region: Callable[..., Any] | None = None
    of: str | Sequence[str] | None = None
    name: str = "region"
    key: str = "invariant_region"

    def describe(self):
        return f"keeps {self.name}"

    def obligations(self, fn, specs, source):
        if self.region is None:
            raise SpecError("InvariantRegion needs `region=`")
        of = _names(self.of) or (self._check_arg(None, specs),)
        _check_names(self.key, of, specs)

        def build(**kw):
            out = _fields(_call(fn, specs, kw))
            if len(out) != len(of):
                raise SpecError(
                    f"{self.key}: the kernel returns {len(out)} field(s) but of= names {len(of)}"
                )
            before = _props(self.region(*(kw[a] for a in of)), self.key)
            after = _props(self.region(*out), self.key)
            return before, P.and_(*after)

        return [self._obligation(f"{fn.__name__}_keeps_{self.name}", build, specs, source)]


@dataclass
class Monotone(Property):
    """``x ≤ y → f(x) ≤ f(y)``, entry by entry: raising any input entry raises no output entry.

    A monotone scheme cannot create a new extremum or an oscillation, so monotonicity is the
    check behind Godunov's theorem and behind an upwind step's CFL condition. ``decreasing=True``
    claims the reverse order. The comparison state is a new parameter, ``{in_}_hi``.
    """

    in_: str | None = None
    decreasing: bool = False
    key: str = "monotone"

    def describe(self):
        return f"{'decreasing' if self.decreasing else 'monotone'} in {self.in_ or 'state'}"

    def obligations(self, fn, specs, source):
        arg = self._check_arg(self.in_, specs)
        hi = f"{arg}_hi"
        _fresh(self.key, specs, hi)
        wide = {**specs, hi: specs[arg]}

        def build(**kw):
            x, y = kw[arg], kw[hi]
            lo_out = _fields(_call(fn, specs, kw))
            hi_out = _fields(_call(fn, specs, kw, **{arg: y}))
            if self.decreasing:
                lo_out, hi_out = hi_out, lo_out
            hyp = (
                P.le(x, y)
                if _rank(x) == 0
                else P.forall_idx(x, lambda i: P.le(P.at(x, i), P.at(y, i)))
            )
            parts = [
                P.le(a, b)
                if _rank(a) == 0
                else P.forall_idx(a, lambda i, a=a, b=b: P.le(P.at(a, i), P.at(b, i)))
                for a, b in zip(lo_out, hi_out)
            ]
            return [hyp], P.and_(*parts)

        word = "decreasing" if self.decreasing else "monotone"
        return [self._obligation(f"{fn.__name__}_{word}_{arg}", build, wide, source)]


class _Bilinear(Property):
    """Shared by the properties about ``⟨f u, v⟩``: a second state ``_v`` of ``u``'s shape."""

    def _second(self, fn, specs):
        arg = self._check_arg(getattr(self, "of", None), specs)
        if not specs[arg].shape:
            raise SpecError(f"{self.key}: {arg!r} is a scalar; this property is about arrays")
        _fresh(self.key, specs, "_v")
        return arg, {**specs, "_v": specs[arg]}


@dataclass
class SelfAdjoint(_Bilinear):
    """``⟨f u, v⟩ = ⟨u, f v⟩``: the operator is symmetric in the sum inner product.

    A centred second difference is; a one-sided first difference is not. The other kernel
    arguments are held fixed, so ``f`` should be linear in ``of``.
    """

    of: str | None = None
    key: str = "self_adjoint"

    def describe(self):
        return f"self-adjoint in {self.of or 'state'}"

    def obligations(self, fn, specs, source):
        arg, wide = self._second(fn, specs)

        def build(**kw):
            u, v = kw[arg], kw["_v"]
            fu = _single(fn, specs, kw, self.key)
            fv = _single(fn, specs, kw, self.key, **{arg: v})
            return [], P.eq(jnp.sum(fu * v), jnp.sum(u * fv))

        return [self._obligation(f"{fn.__name__}_self_adjoint_{arg}", build, wide, source)]


@dataclass
class Dissipative(Property):
    """``⟨u, f u⟩ ≤ 0``: the operator never adds energy ``Σ u²``.

    A semi-discrete ``du/dt = f(u)`` with a dissipative ``f`` has ``d/dt Σ u² ≤ 0``; a
    diffusion operator is the use, and its sign error the failure.
    """

    of: str | None = None
    key: str = "dissipative"

    def describe(self):
        return f"dissipative in {self.of or 'state'}"

    def obligations(self, fn, specs, source):
        arg = self._check_arg(self.of, specs)

        def build(**kw):
            fu = _single(fn, specs, kw, self.key)
            return [], P.le(jnp.sum(kw[arg] * fu), 0.0)

        return [self._obligation(f"{fn.__name__}_dissipative_{arg}", build, specs, source)]


@dataclass
class SummationByParts(_Bilinear):
    """``⟨f u, v⟩ = -⟨u, g v⟩``: the discrete integration by parts, with ``g = adjoint``.

    A forward difference and a backward difference are such a pair, and an SBP pair is what
    makes a discrete energy estimate go through as the continuous one does. ``adjoint`` takes an
    array of ``of``'s shape, and any further parameter by name from the kernel's.
    """

    of: str | None = None
    adjoint: Callable[..., Any] | None = None
    key: str = "summation_by_parts"

    def describe(self):
        g = getattr(self.adjoint, "__name__", "<lambda>")
        return "summation by parts" + ("" if g == "<lambda>" else f" with {g}")

    def obligations(self, fn, specs, source):
        if self.adjoint is None:
            raise SpecError("SummationByParts needs `adjoint=`, the operator g in ⟨f u, v⟩ = -⟨u, g v⟩")
        arg, wide = self._second(fn, specs)

        def build(**kw):
            u, v = kw[arg], kw["_v"]
            fu = _single(fn, specs, kw, self.key)
            gv = _with_params(self.adjoint, (v,), kw, self.key)
            return [], P.eq(jnp.sum(fu * v), -jnp.sum(u * gv))

        name = f"{fn.__name__}_summation_by_parts_{arg}"
        return [self._obligation(name, build, wide, source)]


@dataclass
class CorrectDerivative(Property):
    """The kernel is the derivative of ``of`` in ``wrt``: ``HasDerivAt (fun x => of(x)) f(x) x``.

    For a hand-written derivative, a Jacobian entry or an analytic flux derivative that a
    solver uses in place of automatic differentiation. ``of`` takes kernel parameters by name.
    Both it and the kernel return a scalar, and ``wrt`` is a scalar parameter.
    """

    of: Callable[..., Any] | None = None
    wrt: str | None = None
    key: str = "correct_derivative"

    def describe(self):
        g = getattr(self.of, "__name__", "of")
        return f"d{g}/d{self.wrt}"

    def obligations(self, fn, specs, source):
        if self.of is None or self.wrt is None:
            raise SpecError("CorrectDerivative needs `of=` (the primal) and `wrt=`")
        _check_names(self.key, [self.wrt], specs)
        if specs[self.wrt].shape:
            raise SpecError(f"{self.key}: wrt={self.wrt!r} must be a scalar parameter")

        def build(**kw):
            primal = _with_params(self.of, (), kw, self.key)
            deriv = _single(fn, specs, kw, self.key)
            if _rank(primal) or _rank(deriv):
                raise SpecError(f"{self.key}: the primal and the kernel must both return a scalar")
            return [], P.has_deriv(primal, self.wrt, deriv)

        g = getattr(self.of, "__name__", "primal")
        name = f"{fn.__name__}_derivative_of_{g}_{self.wrt}"
        return [self._obligation(name, build, specs, source)]

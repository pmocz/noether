"""Structural identities: properties that are equations between two runs of a kernel.

Each one here states that the kernel, composed with something else, equals something simple: a
symmetry that changes nothing, a scale that comes out as a power, an inverse that undoes it, a
step backwards that returns to the start. Their proofs are algebra on the kernel's definition,
so ``noether_auto``'s rewriting and ring normalisation close them without new Lean.

A kernel may return several fields as a tuple, as a Riemann solver or a two-variable integrator
does. These properties then compare field by field, and call the kernel inline, because Lean
has no tuple-valued definition to call.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp

from ..errors import SpecError
from ..typing import Real
from . import prop as P
from .properties import Property, _require_unary
from .trace import opaque


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _names(x: str | Sequence[str] | None) -> tuple[str, ...]:
    if x is None:
        return ()
    if isinstance(x, str):
        return (x,)
    return tuple(x)


def _fields(v: Any) -> tuple:
    return tuple(v) if isinstance(v, (tuple, list)) else (v,)


def _eq_all(lhs: Any, rhs: Any, what: str) -> P.Prop:
    """``lhs = rhs``, field by field when either side is a tuple."""
    a, b = _fields(lhs), _fields(rhs)
    if len(a) != len(b):
        raise SpecError(f"{what}: one side has {len(a)} field(s), the other {len(b)}")
    return P.and_(*[P.eq(x, y) for x, y in zip(a, b)])


def _call(fn: Callable, specs: Mapping[str, Any], kw: Mapping[str, Any], **overrides) -> Any:
    """The kernel at ``kw`` with ``overrides``: through one shared definition when it returns a
    single array, inline when it returns a tuple."""
    args = [overrides.get(k, kw.get(k)) for k in specs]
    leaves, treedef = jax.tree_util.tree_flatten(args)
    dyn_mask = [isinstance(x, (jax.Array, jax.core.Tracer)) for x in leaves]
    dyn_vals = [x for x, d in zip(leaves, dyn_mask) if d]
    static_vals = [x for x, d in zip(leaves, dyn_mask) if not d]

    def _eval(*dyn):
        it_d, it_s = iter(dyn), iter(static_vals)
        rebuilt = [next(it_d) if d else next(it_s) for d in dyn_mask]
        return fn(*jax.tree_util.tree_unflatten(treedef, rebuilt))

    if isinstance(jax.eval_shape(_eval, *dyn_vals), (tuple, list)):
        return fn(*args)
    return opaque(fn)(*args)


def _params(g: Callable) -> list[inspect.Parameter]:
    try:
        return list(inspect.signature(g).parameters.values())
    except (TypeError, ValueError):
        return []


def _with_params(g: Callable, leading: Sequence[Any], kw: Mapping[str, Any], what: str) -> Any:
    """Call ``g`` with ``leading`` positionally and each of its remaining parameters taken from
    the kernel's arguments by name: ``inverse(out, gamma)`` gets the kernel's ``gamma``. A
    parameter with a default is passed only when the kernel has one of that name."""
    rest = [
        p
        for p in _params(g)[len(leading) :]
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    ]
    missing = [p.name for p in rest if p.default is p.empty and p.name not in kw]
    if missing:
        raise SpecError(
            f"{what}: {getattr(g, '__name__', 'the function')} asks for {missing}, which are "
            f"not parameters of the kernel (parameters: {sorted(kw)})"
        )
    return g(*leading, **{p.name: kw[p.name] for p in rest if p.name in kw})


def _check_names(key: str, names: Sequence[str], specs: Mapping[str, Any]) -> None:
    for n in names:
        if n not in specs:
            raise SpecError(f"{key}: {n!r} is not a parameter of the kernel (parameters: {list(specs)})")


def _fresh(key: str, specs: Mapping[str, Any], name: str) -> None:
    if name in specs:
        raise SpecError(
            f"{key} needs to introduce a parameter named {name!r}, which already exists; "
            "rename the kernel parameter"
        )


# --------------------------------------------------------------------------
# properties
# --------------------------------------------------------------------------


@dataclass
class Invariant(Property):
    """``f(g x) = f(x)``: the kernel cannot see the transformation ``g``.

    The counterpart of ``Equivariant``, where ``g`` passes through to the output. Softmax and
    layer norm are invariant under adding a constant, a metric under permuting its inputs.
    """

    under: Callable[[Any], Any] | None = None
    in_: str | None = None
    key: str = "invariant"

    def describe(self):
        gname = getattr(self.under, "__name__", "g")
        return f"invariant under {gname}({self.in_ or 'state'})"

    def obligations(self, fn, specs, source):
        if self.under is None:
            raise SpecError("Invariant needs `under=`, e.g. under=lambda x: x + 1.0")
        _require_unary(self.under)
        arg = self._check_arg(self.in_, specs)
        g = self.under

        def build(**kw):
            moved = _call(fn, specs, kw, **{arg: g(kw[arg])})
            return [], _eq_all(moved, _call(fn, specs, kw), self.key)

        return [self._obligation(f"{fn.__name__}_invariant_{arg}", build, specs, source)]


@dataclass
class Homogeneous(Property):
    """``f(λ x) = λᵏ f(x)``: scaling the inputs scales the output by a power.

    ``in_`` names the arguments scaled together; by default the kernel's only array. The Euler
    flux is homogeneous of degree 1 in the conserved state, which flux-vector splitting relies
    on; a normalisation is homogeneous of degree 0. ``scale="positive"`` restricts λ to λ > 0,
    as degree 0 usually needs.
    """

    degree: int = 1
    in_: str | Sequence[str] | None = None
    scale: str = "any"
    key: str = "homogeneous"

    def describe(self):
        return f"homogeneous of degree {self.degree} in {', '.join(self._args or ['state'])}"

    _args: tuple = field(default=(), init=False, repr=False)

    def obligations(self, fn, specs, source):
        if self.scale not in ("any", "positive"):
            raise SpecError(f"Homogeneous(scale={self.scale!r}): expected 'any' or 'positive'")
        if self.degree < 0:
            raise SpecError("Homogeneous: degree must be at least 0")
        args = _names(self.in_) or (self._check_arg(None, specs),)
        _check_names(self.key, args, specs)
        self._args = args
        _fresh(self.key, specs, "_lambda")
        wide = {**specs, "_lambda": Real[()]}

        def build(**kw):
            lam = kw["_lambda"]
            scaled = _call(fn, specs, kw, **{a: lam * kw[a] for a in args})
            plain = _fields(_call(fn, specs, kw))
            factor = lam**self.degree if self.degree > 1 else lam
            rhs = plain if self.degree == 0 else tuple(factor * v for v in plain)
            hyps = [P.gt(lam, 0.0)] if self.scale == "positive" else []
            return hyps, _eq_all(scaled, rhs, self.key)

        name = f"{fn.__name__}_homogeneous{self.degree}_{'_'.join(args)}"
        return [self._obligation(name, build, wide, source)]


@dataclass
class RoundTrip(Property):
    """``inverse(f(x)) = x``: a second function undoes the kernel.

    ``inverse`` takes the kernel's output (each field as its own argument when the kernel returns
    a tuple), and any further parameter by name from the kernel's arguments. ``of`` names the
    arguments it reconstructs. Conversions between primitive and conserved variables are the
    use: ``pressure(total_energy(rho, v, p, gamma), rho, v, gamma) = p``.
    """

    inverse: Callable[..., Any] | None = None
    of: str | Sequence[str] | None = None
    key: str = "round_trip"

    def describe(self):
        g = getattr(self.inverse, "__name__", "inverse")
        return f"{g} undoes it on {', '.join(_names(self.of)) or 'state'}"

    def obligations(self, fn, specs, source):
        if self.inverse is None:
            raise SpecError("RoundTrip needs `inverse=`")
        of = _names(self.of) or (self._check_arg(None, specs),)
        _check_names(self.key, of, specs)

        def build(**kw):
            out = _fields(_call(fn, specs, kw))
            back = _with_params(self.inverse, out, kw, self.key)
            return [], _eq_all(back, tuple(kw[a] for a in of), self.key)

        name = f"{fn.__name__}_round_trip_{'_'.join(of)}"
        return [self._obligation(name, build, specs, source)]


@dataclass
class Reversible(Property):
    """A step run backwards returns to where it started.

    ``of`` names the state the kernel maps to its output, field for field. Two ways to run it
    backwards: ``negate="dt"`` runs the step again with the time step negated,
    ``f(f(x, dt), -dt) = x``; ``flip=g`` reverses the momenta instead, ``g(f(g(f(x)))) = x``,
    with ``g`` taking and returning the state's fields. Symmetric integrators such as the
    leapfrog are reversible both ways.
    """

    of: str | Sequence[str] | None = None
    negate: str | None = None
    flip: Callable[..., Any] | None = None
    key: str = "reversible"

    def describe(self):
        how = f"negating {self.negate}" if self.negate else "flipping its momenta"
        return f"reversible by {how}"

    def obligations(self, fn, specs, source):
        if (self.negate is None) == (self.flip is None):
            raise SpecError("Reversible needs exactly one of `negate=` and `flip=`")
        of = _names(self.of) or (self._check_arg(None, specs),)
        _check_names(self.key, of, specs)
        if self.negate is not None:
            _check_names(self.key, (self.negate,), specs)
            if specs[self.negate].shape:
                raise SpecError(f"Reversible: negate={self.negate!r} must be a rank-0 parameter")

        def step(kw, state, **extra):
            out = _fields(_call(fn, specs, kw, **dict(zip(of, state)), **extra))
            if len(out) != len(of):
                raise SpecError(
                    f"Reversible: the kernel returns {len(out)} field(s) but of= names {len(of)}"
                )
            return out

        def flip(state):
            return _fields(self.flip(*state))

        def build(**kw):
            start = tuple(kw[a] for a in of)
            if self.negate is not None:
                back = step(kw, step(kw, start), **{self.negate: -kw[self.negate]})
            else:
                back = flip(step(kw, flip(step(kw, start))))
            return [], _eq_all(back, start, self.key)

        how = f"negate_{self.negate}" if self.negate else "flip"
        return [self._obligation(f"{fn.__name__}_reversible_{how}", build, specs, source)]


@dataclass
class ConsistentFlux(Property):
    """``F(u, u) = f(u)``: a numerical flux given the same state on both sides is the physical one.

    ``left`` and ``right`` name the two states' parameters, in the same order. ``physical``
    takes the left state's fields positionally, then any further parameter by name from the
    kernel's (``gamma``). The theorem quantifies over the left state only.
    """

    physical: Callable[..., Any] | None = None
    left: Sequence[str] = ()
    right: Sequence[str] = ()
    key: str = "consistent_flux"

    def describe(self):
        return "consistent with the physical flux"

    def obligations(self, fn, specs, source):
        if self.physical is None:
            raise SpecError("ConsistentFlux needs `physical=`, the exact flux")
        left, right = _names(self.left), _names(self.right)
        if not left or len(left) != len(right):
            raise SpecError("ConsistentFlux needs `left=` and `right=` of the same length")
        _check_names(self.key, (*left, *right), specs)
        narrow = {k: v for k, v in specs.items() if k not in right}

        def build(**kw):
            same = {r: kw[l] for l, r in zip(left, right)}
            flux = _call(fn, specs, kw, **same)
            exact = _with_params(self.physical, [kw[l] for l in left], kw, self.key)
            return [], _eq_all(flux, exact, self.key)

        aliases = dict(zip(right, left))
        return [
            self._obligation(
                f"{fn.__name__}_consistent", build, narrow, source, aliases=aliases
            )
        ]


@dataclass
class FixedPoint(Property):
    """``f(x) = x`` whenever ``when`` holds: the kernel keeps a steady state.

    ``when`` is a list of conditions on the kernel's arguments, written like ``assume=``, that
    describe the steady state: a uniform patch, a lake at rest, a hydrostatic column. ``of``
    names the state the output must equal, field for field.
    """

    of: str | Sequence[str] | None = None
    when: Sequence[Callable[..., Any]] = ()
    name: str = "steady"
    key: str = "fixed_point"

    def describe(self):
        return f"keeps a {self.name} state"

    def obligations(self, fn, specs, source):
        from .properties import _eval_assumption

        of = _names(self.of) or (self._check_arg(None, specs),)
        _check_names(self.key, of, specs)

        def build(**kw):
            hyps = [_eval_assumption(c, kw, self.key) for c in self.when]
            out = _call(fn, specs, kw)
            return hyps, _eq_all(out, tuple(kw[a] for a in of), self.key)

        return [self._obligation(f"{fn.__name__}_keeps_{self.name}", build, specs, source)]


@dataclass
class KeepsConstraint(Property):
    """The kernel keeps a constraint: ``c(f(x)) = c(x)``, or with ``unchanged=False`` only
    ``c(x) = 0 → c(f(x)) = 0``.

    ``constraint`` takes the state's fields positionally, then any further parameter by name
    from the kernel's (``dx``). ``of`` names the state, which the kernel maps to its output
    field for field. Constrained transport keeps ``div B`` this way, to the last bit.
    """

    constraint: Callable[..., Any] | None = None
    of: str | Sequence[str] | None = None
    unchanged: bool = True
    name: str | None = None
    key: str = "keeps_constraint"

    def describe(self):
        c = self.name or getattr(self.constraint, "__name__", "constraint")
        return f"keeps {c} {'unchanged' if self.unchanged else 'at zero'}"

    def obligations(self, fn, specs, source):
        if self.constraint is None:
            raise SpecError("KeepsConstraint needs `constraint=`")
        of = _names(self.of) or (self._check_arg(None, specs),)
        _check_names(self.key, of, specs)
        cname = self.name or getattr(self.constraint, "__name__", "constraint")

        def build(**kw):
            out = _fields(_call(fn, specs, kw))
            if len(out) != len(of):
                raise SpecError(
                    f"KeepsConstraint: the kernel returns {len(out)} field(s) but of= names "
                    f"{len(of)}"
                )
            after = _with_params(self.constraint, out, kw, self.key)
            before = _with_params(self.constraint, [kw[a] for a in of], kw, self.key)
            if self.unchanged:
                return [], _eq_all(after, before, self.key)
            zero = lambda v: jnp.zeros_like(v)
            return (
                [_eq_all(before, tuple(map(zero, _fields(before))), self.key)],
                _eq_all(after, tuple(map(zero, _fields(after))), self.key),
            )

        tag = "keeps" if self.unchanged else "keeps_zero"
        return [self._obligation(f"{fn.__name__}_{tag}_{cname}", build, specs, source)]


@dataclass
class Annihilates(Property):
    """``f(g(a)) = 0``: the kernel vanishes on everything ``g`` produces.

    ``g`` maps a new argument ``a`` (declared in ``from_`` with its shape) to the kernel
    arguments named by ``into``, and may take any other kernel parameter by name. The discrete
    divergence of a discrete curl, and the curl of a gradient, vanish this way on a mimetic
    grid. The theorem quantifies over ``a`` and the kernel's remaining parameters.
    """

    after: Callable[..., Any] | None = None
    into: str | Sequence[str] | None = None
    from_: Mapping[str, Any] | None = None
    key: str = "annihilates"

    def describe(self):
        return f"vanishes after {getattr(self.after, '__name__', 'g')}"

    def obligations(self, fn, specs, source):
        from ..typing import coerce_spec

        if self.after is None or not self.from_:
            raise SpecError("Annihilates needs `after=` and `from_=`, e.g. from_={'a': ('n', 'm')}")
        into = _names(self.into) or (self._check_arg(None, specs),)
        _check_names(self.key, into, specs)
        new = list(self.from_)
        for n in new:
            _fresh(self.key, {k: v for k, v in specs.items() if k not in into}, n)
        potential = {n: coerce_spec(shape, where=n) for n, shape in self.from_.items()}
        wide = {**{k: v for k, v in specs.items() if k not in into}, **potential}
        names = getattr(self.after, "__name__", "g")

        def build(**kw):
            made = _fields(_with_params(self.after, [kw[n] for n in new], kw, self.key))
            if len(made) != len(into):
                raise SpecError(
                    f"Annihilates: {names} returns {len(made)} field(s) but into= names {len(into)}"
                )
            out = _fields(_call(fn, specs, kw, **dict(zip(into, made))))
            return [], _eq_all(out, tuple(jnp.zeros_like(v) for v in out), self.key)

        return [self._obligation(f"{fn.__name__}_annihilates_{names}", build, wide, source)]


@dataclass
class PartitionOfUnity(Property):
    """``sum(f(x)) = 1``: the kernel's output sums to one.

    Interpolation weights and finite-element shape functions sum to one; that is what makes them
    reproduce a constant exactly. See ``Distribution`` for weights that must also be
    non-negative.
    """

    key: str = "partition_of_unity"

    def describe(self):
        return "sums to one"

    def obligations(self, fn, specs, source):
        def build(**kw):
            return [], P.eq(jnp.sum(_call(fn, specs, kw)), 1.0)

        return [self._obligation(f"{fn.__name__}_sums_to_one", build, specs, source)]


@dataclass
class Distribution(Property):
    """The output is a probability distribution: every entry ``≥ 0`` and the sum ``1``.

    Two theorems. Softmax, attention weights and a Markov chain's step from a state are
    distributions.
    """

    key: str = "distribution"

    def describe(self):
        return "a probability distribution"

    def obligations(self, fn, specs, source):
        def sums(**kw):
            return [], P.eq(jnp.sum(_call(fn, specs, kw)), 1.0)

        def nonneg(**kw):
            return [], P.nonneg(_call(fn, specs, kw))

        return [
            self._obligation(
                f"{fn.__name__}_nonneg", nonneg, specs, source, description="every entry ≥ 0"
            ),
            self._obligation(
                f"{fn.__name__}_sums_to_one", sums, specs, source, description="sums to one"
            ),
        ]

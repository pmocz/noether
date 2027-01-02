"""Turning a property into a proof obligation.

The trick here is that a property is traced *once*.  The builder returns a
:class:`~noether.spec.prop.Prop` whose value positions hold live JAX tracers;
during the same trace those values are collected into a flat tuple and replaced
by :class:`~noether.spec.prop.Slot` markers.  The tuple becomes the traced
function's outputs, so the logical skeleton and the numerical program share one
let-chain -- no re-tracing, no risk of the two drifting apart.
"""

from __future__ import annotations

import functools
import itertools
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import jax

from ..errors import SpecError
from ..ir.core import DEFINITION_PREFIX, KERNEL_PREFIX, Expr, Func, Tup
from ..ir.from_jaxpr import _lean_name, lower_closed_jaxpr
from ..ir.inline import inline
from ..typing import ArraySpec, SpecTree, flat_avals, flatten_specs, unflatten_dynamic
from .prop import (
    Compare,
    Conj,
    Exact,
    Accuracy,
    HasDeriv,
    Disj,
    ForallIdx,
    Implies,
    Indexed,
    IndexVar,
    Not,
    Pointwise,
    Prop,
    Slot,
)

# A builder maps declared arguments (by name) to (hypotheses, conclusion).
Builder = Callable[..., "tuple[Sequence[Prop], Prop]"]


@dataclass(frozen=True)
class Obligation:
    """One theorem Noether will ask Lean to prove."""

    name: str
    property_name: str
    func: Func
    hypotheses: tuple[Prop, ...]
    conclusion: Prop
    specs: Mapping[str, ArraySpec]
    source: str | None = None
    note: str = ""
    #: ``"drift"`` or ``"order"`` for a claim about the kernel's float semantics (see
    #: ``noether.Rounded``); empty for a claim about the real-number program.
    rounding: str = ""
    #: For a ``"mirror"`` claim: each reflected field of the kernel with whether it keeps its
    #: sign, as ``((name, keeps_sign), ...)``. The kernel's results reflect like its fields.
    symmetry: tuple[tuple[str, bool], ...] = ()
    #: State the claim without domain hypotheses. Division and square root are total in Lean, so
    #: an equality proved without them is the stronger theorem.
    total: bool = False

    @property
    def dim_vars(self) -> tuple[str, ...]:
        names: list[str] = []
        for spec in self.specs.values():
            for n in spec.symbolic_names:
                if n not in names:
                    names.append(n)
        return tuple(names)

    @property
    def is_symbolic(self) -> bool:
        return bool(self.dim_vars)


#: True while Noether traces a kernel's obligations; see `kernel_call`.
_TRACING: ContextVar[bool] = ContextVar("noether_tracing", default=False)


@contextmanager
def tracing() -> Iterator[None]:
    """Trace with calls to other ``@prove`` kernels kept as calls."""
    token = _TRACING.set(True)
    try:
        yield
    finally:
        _TRACING.reset(token)


def is_tracing() -> bool:
    return _TRACING.get()


def kernel_call(fn: Callable) -> Callable:
    """``fn`` jitted under a name that marks it as a ``@prove`` kernel.

    A kernel that calls this one while Noether traces it records a call to ``fn``, which the
    lowering keeps as a call to ``fn``'s definition; the caller's proofs then see ``fn``
    through ``fn``'s proved theorems rather than through its body.
    """

    @functools.wraps(fn)
    def call(*args, **kwargs):
        return fn(*args, **kwargs)

    call.__name__ = KERNEL_PREFIX + fn.__name__
    return jax.jit(call)


def definition(fn: Callable) -> Callable:
    """Keep ``fn`` one Lean definition, called by name, wherever a kernel uses it.

    ``jax.jit`` does that for a function that returns one array. A function that returns several
    is otherwise inlined into its caller, and a solver that steps its four fields eight times
    then has a statement too long to read or to check. ``fn`` runs as ``jax.jit(fn)`` does.
    """

    @functools.wraps(fn)
    def call(*args, **kwargs):
        return fn(*args, **kwargs)

    call.__name__ = DEFINITION_PREFIX + fn.__name__
    jitted = jax.jit(call)

    @functools.wraps(fn)
    def named(*args, **kwargs):
        return jitted(*args, **kwargs)

    return named


def opaque(fn: Callable) -> Callable:
    """Call ``fn`` so that it survives tracing as a single sub-jaxpr.

    ``jax.jit`` introduces a ``pjit`` equation, which the lowering turns into a
    :class:`~noether.ir.core.Call`.  The effect is that the emitted Lean says
    ``fv_step u lam`` rather than re-inlining the kernel into every theorem --
    statements stay readable and one ``def`` is shared by all its properties.

    Non-array PyTree leaves (such as activation functions on an ``equinox.Module``)
    are kept static across the ``jit`` boundary, just like ``eqx.filter_jit``.
    """

    def _is_dynamic(x: Any) -> bool:
        return isinstance(x, (jax.Array, jax.core.Tracer))

    @functools.wraps(fn)
    def wrapped(*args):
        leaves, treedef = jax.tree_util.tree_flatten(args)
        dyn_mask = [_is_dynamic(x) for x in leaves]
        if all(dyn_mask):
            return jax.jit(fn)(*args)
        dyn_vals = [x for x, d in zip(leaves, dyn_mask) if d]
        static_vals = [x for x, d in zip(leaves, dyn_mask) if not d]

        def _inner(*dyn):
            it_d, it_s = iter(dyn), iter(static_vals)
            rebuilt = [next(it_d) if d else next(it_s) for d in dyn_mask]
            return fn(*jax.tree_util.tree_unflatten(treedef, rebuilt))

        _inner.__name__ = getattr(fn, "__name__", "kernel")
        return jax.jit(_inner)(*dyn_vals)

    return wrapped


def build_obligation(
    name: str,
    property_name: str,
    builder: Builder,
    specs: Mapping[str, SpecTree],
    *,
    source: str | None = None,
    note: str = "",
) -> Obligation:
    # `Custom(name="4x time doubles SNR")` reads well in a report; Lean needs an identifier.
    name = _lean_name(name)
    specs = dict(specs)
    flat = flatten_specs(specs)
    counter = itertools.count()
    captured: dict[str, Any] = {}

    def wrapper(*flat_args):
        result = builder(**unflatten_dynamic(specs, flat_args))
        if not (isinstance(result, tuple) and len(result) == 2):
            raise SpecError(
                f"property {property_name!r} must return (hypotheses, conclusion)"
            )
        hyps, concl = result
        values: list[Any] = []
        skeleton_hyps = tuple(_collect(h, values, counter) for h in hyps)
        skeleton_concl = _collect(concl, values, counter)
        captured["hyps"] = skeleton_hyps
        captured["concl"] = skeleton_concl
        if not values:
            raise SpecError(
                f"property {property_name!r} produced no traced values; a "
                "proposition must mention at least one program value"
            )
        return tuple(values)

    closed = jax.make_jaxpr(wrapper)(*flat_avals(specs))
    func = lower_closed_jaxpr(closed, name, param_names=list(flat), source=source)

    slots = _result_slots(func)
    resolve = lambda v: _resolve(v, slots)
    return Obligation(
        name=name,
        property_name=property_name,
        func=func,
        hypotheses=tuple(_map_values(h, resolve) for h in captured["hyps"]),
        conclusion=_map_values(captured["concl"], resolve),
        specs=flat,
        source=source,
        note=note,
    )


def _result_slots(func: Func) -> list[Expr]:
    """The traced outputs, one per collected value.

    Inlined, because a proposition has nowhere to put the let-chain: the
    statement has to be a self-contained term.  Calls are *not* expanded, so
    ``fv_step u lam`` survives into the theorem.
    """
    result = inline(func)
    if isinstance(result, Tup):
        return list(result.elts)
    return [result]


def _resolve(v: Any, slots: Sequence[Expr]) -> Expr:
    if isinstance(v, Exact):
        return v
    if isinstance(v, Slot):
        return slots[v.index]
    raise SpecError(f"unresolved value {v!r} in proposition")


# --------------------------------------------------------------------------
# Prop traversal
# --------------------------------------------------------------------------


def _collect(p: Prop, values: list, counter) -> Prop:
    """Replace every traced value in ``p`` with a :class:`Slot`."""

    def take(v):
        if isinstance(v, Exact):
            return v
        if isinstance(v, Indexed):
            return Indexed(take(v.array), v.index)
        values.append(v)
        return Slot(len(values) - 1)

    return _rebuild(p, take, counter, values)


def _rebuild(p: Prop, take, counter, values) -> Prop:
    if isinstance(p, Compare):
        return Compare(p.op, take(p.lhs), take(p.rhs))
    if isinstance(p, Conj):
        return Conj(tuple(_rebuild(q, take, counter, values) for q in p.parts))
    if isinstance(p, Disj):
        return Disj(tuple(_rebuild(q, take, counter, values) for q in p.parts))
    if isinstance(p, Implies):
        return Implies(
            _rebuild(p.hyp, take, counter, values),
            _rebuild(p.concl, take, counter, values),
        )
    if isinstance(p, Not):
        return Not(_rebuild(p.inner, take, counter, values))
    if isinstance(p, Pointwise):
        return Pointwise(p.kind, take(p.over))
    if isinstance(p, HasDeriv):
        return HasDeriv(take(p.value), p.wrt, take(p.deriv))
    if isinstance(p, Accuracy):
        return p.map_leaves(take)
    if isinstance(p, ForallIdx):
        iv = IndexVar(f"i{next(counter)}")
        expanded = _rebuild(p.body(iv), take, counter, values)
        return ForallIdx(take(p.over), p.body, expanded, iv)
    raise SpecError(f"unknown proposition node {type(p).__name__}")


def _map_values(p: Prop, fn) -> Prop:
    """Apply ``fn`` to every value position, keeping the skeleton."""

    def go(v):
        if isinstance(v, Indexed):
            return Indexed(go(v.array), v.index)
        return fn(v)

    if isinstance(p, Compare):
        return Compare(p.op, go(p.lhs), go(p.rhs))
    if isinstance(p, Conj):
        return Conj(tuple(_map_values(q, fn) for q in p.parts))
    if isinstance(p, Disj):
        return Disj(tuple(_map_values(q, fn) for q in p.parts))
    if isinstance(p, Implies):
        return Implies(_map_values(p.hyp, fn), _map_values(p.concl, fn))
    if isinstance(p, Not):
        return Not(_map_values(p.inner, fn))
    if isinstance(p, Pointwise):
        return Pointwise(p.kind, go(p.over))
    if isinstance(p, HasDeriv):
        return HasDeriv(go(p.value), p.wrt, go(p.deriv))
    if isinstance(p, Accuracy):
        return p.map_leaves(go)
    if isinstance(p, ForallIdx):
        return ForallIdx(go(p.over), p.body, _map_values(p._expanded, fn), p.ivar)
    raise SpecError(f"unknown proposition node {type(p).__name__}")

"""Optics / reverse-mode AD verification, graph-rewrite equivalence, and Para/Stage pipelines.

* :class:`AdjointCorrect` — proves the reverse-mode adjoint identity
  ``⟨J(x) v, w⟩ = ⟨v, Jᵀ(x) w⟩`` for any kernel (including hand-written ``@jax.custom_vjp`` rules).
* :class:`RematEquivalent` — proves that a checkpointed (``@jax.checkpoint`` / ``jax.remat``)
  kernel computes the exact same primal and reverse-mode pullback as its un-checkpointed reference.
* :class:`Equivalent` — proves pointwise algebraic equivalence ``f(x) = ref(x)`` between a
  rewritten / fused / tiled kernel and a clean reference, so physics theorems proved on ``ref``
  transfer via ``Noether.transfer_*``.
* :class:`Stage`, :func:`strang`, :func:`strang5` — first-class separation of read-only
  parameters (``Para``) from flowing state, making multi-stage operator-split pipelines
  (like Strang splitting) compose cleanly.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from ..errors import SpecError
from ..ir.from_jaxpr import dtype_of
from ..ir.shapes import from_jax_shape
from ..typing import ArraySpec, SpecTree, flat_avals, unflatten_dynamic
from . import prop as P
from .properties import Property
from .trace import Obligation, definition, opaque


def _eq_values(a: Any, b: Any) -> P.Prop:
    """Pointwise equality across scalars, tensors, tuples, or dict PyTrees."""
    la = jax.tree_util.tree_leaves(a)
    lb = jax.tree_util.tree_leaves(b)
    if len(la) != len(lb):
        raise SpecError(f"output leaf count mismatch: {len(la)} vs {len(lb)}")
    eqs = [P.eq(x, y) for x, y in zip(la, lb)]
    return eqs[0] if len(eqs) == 1 else P.and_(*eqs)


def _inner(a: Any, b: Any) -> Any:
    """Euclidean inner product on scalars, tensors, or PyTrees."""
    la = jax.tree_util.tree_leaves(a)
    lb = jax.tree_util.tree_leaves(b)
    if len(la) != len(lb):
        raise SpecError(f"inner product leaf count mismatch: {len(la)} vs {len(lb)}")
    terms = [jnp.sum(x * y) if getattr(x, "ndim", 0) > 0 else x * y for x, y in zip(la, lb)]
    out = terms[0]
    for t in terms[1:]:
        out = out + t
    return out


def _fresh_name(base: str, taken: Mapping[str, Any]) -> str:
    name = base
    while name in taken:
        name += "_"
    return name


def _output_spec(fn: Callable, specs: Mapping[str, SpecTree]) -> ArraySpec:
    """Infer the output ArraySpec of ``fn`` at its declared symbolic shapes."""
    order = list(specs)

    def _call(*flat_args):
        kw = unflatten_dynamic(specs, flat_args)
        return fn(*[kw[k] for k in order])

    out = jax.eval_shape(_call, *flat_avals(specs))
    leaves = jax.tree_util.tree_leaves(out)
    if len(leaves) != 1:
        raise SpecError(
            f"{fn.__name__}: AdjointCorrect/RematEquivalent currently expects a single array or "
            f"scalar output, got {len(leaves)} outputs"
        )
    leaf = leaves[0]
    return ArraySpec(dtype_of(leaf), from_jax_shape(leaf.shape))


@dataclass
class AdjointCorrect(Property):
    """Reverse-mode optics adjoint identity: ``⟨J(x) v, w⟩ = ⟨v, Jᵀ(x) w⟩``.

    Verifies that a kernel's reverse-mode pullback (``jax.vjp``, including any
    hand-written ``@jax.custom_vjp`` rule) is the exact discrete adjoint of its
    forward-mode directional derivative (``jax.jvp``).

    When ``against`` is supplied, the JVP is taken on ``against`` (e.g. the plain
    primal implementation) while the VJP is taken on the decorated kernel (e.g.
    carrying a custom backward pass).
    """

    wrt: str | None = None
    against: Callable | None = None
    key: str = "adjoint_correct"

    def describe(self) -> str:
        return f"adjoint correct wrt {self.wrt or 'state'}"

    def obligations(
        self, fn: Callable, specs: Mapping[str, SpecTree], source: str | None
    ) -> list[Obligation]:
        arg = self._check_arg(self.wrt, specs)
        in_spec = specs[arg]
        if not isinstance(in_spec, ArraySpec):
            raise SpecError(f"AdjointCorrect: parameter {arg!r} must be a single tensor/scalar")
        out_spec = _output_spec(self.against or fn, specs)
        v_name = _fresh_name(f"{arg}_tan", specs)
        w_name = _fresh_name("cotan", {**specs, v_name: in_spec})
        ext_specs = {**specs, v_name: in_spec, w_name: out_spec}
        primal_fn = self.against or fn
        name = f"{fn.__name__}_adjoint_{arg}"

        def build(**kw):
            def slice_of(target):
                return lambda x: target(*[x if k == arg else kw[k] for k in specs])

            _, jv = jax.jvp(slice_of(primal_fn), (kw[arg],), (kw[v_name],))
            _, pullback = jax.vjp(slice_of(fn), kw[arg])
            (jtw,) = pullback(kw[w_name])
            return [], P.eq(_inner(jv, kw[w_name]), _inner(kw[v_name], jtw))

        return [
            self._obligation(
                name,
                build,
                ext_specs,
                source,
                note="optics adjoint law ⟨Jv, w⟩ = ⟨v, Jᵀw⟩",
            )
        ]


@dataclass
class RematEquivalent(Property):
    """Checkpointing / rematerialization equivalence: primal AND pullback match ``to``.

    Emits two obligations:
    1. ``fn(x) = to(x)`` (primal equivalence), and
    2. ``vjp(fn, x)(w) = vjp(to, x)(w)`` (reverse-mode gradient equivalence).
    """

    to: Callable | None = None
    wrt: str | None = None
    key: str = "remat_equivalent"

    def describe(self) -> str:
        rname = getattr(self.to, "__name__", "ref")
        return f"remat equivalent to {rname} wrt {self.wrt or 'state'}"

    def obligations(
        self, fn: Callable, specs: Mapping[str, SpecTree], source: str | None
    ) -> list[Obligation]:
        if self.to is None or not callable(self.to):
            raise SpecError("RematEquivalent needs `to=` (the un-checkpointed reference callable)")
        arg = self._check_arg(self.wrt, specs)
        out_spec = _output_spec(self.to, specs)
        w_name = _fresh_name("cotan", specs)
        ext_specs = {**specs, w_name: out_spec}
        ref = self.to
        rname = getattr(ref, "__name__", "ref")

        def build_primal(**kw):
            lhs = self._apply(fn, specs, kw)
            rhs = opaque(ref)(*[kw[k] for k in specs])
            return [], _eq_values(lhs, rhs)

        def build_vjp(**kw):
            def slice_of(target):
                return lambda x: target(*[x if k == arg else kw[k] for k in specs])

            _, pb_lhs = jax.vjp(slice_of(fn), kw[arg])
            _, pb_rhs = jax.vjp(slice_of(ref), kw[arg])
            return [], _eq_values(pb_lhs(kw[w_name])[0], pb_rhs(kw[w_name])[0])

        return [
            self._obligation(
                f"{fn.__name__}_remat_primal_{rname}",
                build_primal,
                specs,
                source,
                description=f"primal equivalent to {rname}",
            ),
            self._obligation(
                f"{fn.__name__}_remat_vjp_{rname}",
                build_vjp,
                ext_specs,
                source,
                description=f"pullback equivalent to {rname} wrt {arg}",
                note="rematerialized reverse-mode AD matches tape-stored AD in ℝ",
            ),
        ]


@dataclass
class Equivalent(Property):
    """Compositional graph-rewrite equivalence: ``f(x) = to(x)`` for every input.

    Prove physics theorems (``Conserves``, ``Equivariant``, ``Preserves``, ...) once on a
    clean reference kernel ``to``, then prove a fused, tiled, or rewritten kernel is
    ``Equivalent(to=ref)`` so every theorem transfers via ``Noether.transfer_*``.

    ``total=True`` states it for the whole of a large kernel: both sides stay calls to their
    definitions, and the theorem has no hypothesis per division or square root. Those operations
    are total in Lean, so that is the stronger theorem. It still says nothing about what JAX
    computes at an input where one of them divides by zero.
    """

    to: Callable | None = None
    key: str = "equivalent"
    total: bool = False

    def describe(self) -> str:
        rname = getattr(self.to, "__name__", "ref")
        return f"equivalent to {rname}"

    def obligations(
        self, fn: Callable, specs: Mapping[str, SpecTree], source: str | None
    ) -> list[Obligation]:
        if self.to is None or not callable(self.to):
            raise SpecError("Equivalent needs `to=` (the reference callable)")
        ref = self.to
        # Unwrap @prove so the equivalence proof can inspect the reference kernel's definition
        # rather than treating it as an opaque spec.
        ref_impl = getattr(ref, "__wrapped__", ref)
        rname = getattr(ref, "__name__", "ref")
        name = f"{fn.__name__}_equivalent_{rname}"

        def build(**kw):
            if self.total:
                args = [kw[k] for k in specs]
                return [], _eq_values(definition(fn)(*args), definition(ref_impl)(*args))
            lhs = self._apply(fn, specs, kw)
            rhs = opaque(ref_impl)(*[kw[k] for k in specs])
            return [], _eq_values(lhs, rhs)

        ob = self._obligation(
            name,
            build,
            specs,
            source,
            note="graph-rewrite equivalence (transfers properties via Noether.transfer_*)",
        )
        return [dataclasses.replace(ob, total=True) if self.total else ob]


# ---------------------------------------------------------------------------
# First-class Parameter vs. State separation (`Stage` / `Para`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Stage:
    """A parameterised state transition ``fn(state, *params) -> state'``.

    Separates the flowing simulation state from read-only parameters (``Para``:
    ``dt``, physical constants, geometry, neural weights), making sequential
    composition and symmetric Strang splitting algebraically uniform.
    """

    fn: Callable
    state: str = "u"
    params: tuple[str, ...] = ()
    name: str | None = None

    def __post_init__(self):
        if self.name is None:
            object.__setattr__(self, "name", getattr(self.fn, "__name__", "stage"))

    def __call__(self, state, *params):
        return self.fn(state, *params)

    def then(self, other: "Stage", *, name: str | None = None) -> "Stage":
        """Sequential composition ``other ∘ self`` sharing read-only parameters."""
        f, g = self.fn, other.fn

        def composed(state, *params):
            return g(f(state, *params), *params)

        composed.__name__ = name or f"{self.name}_then_{other.name}"
        return Stage(composed, state=self.state, params=self.params, name=composed.__name__)


def strang(A: Stage | Callable, B: Stage | Callable, *, name: str | None = None) -> Stage:
    """Symmetric 3-stage Strang splitting: ``A(dt/2) ∘ B(dt) ∘ A(dt/2)``.

    Both ``A`` and ``B`` take ``(state, dt, *extra_params) -> state'``.
    """
    fa = A.fn if isinstance(A, Stage) else A
    fb = B.fn if isinstance(B, Stage) else B
    na = A.name if isinstance(A, Stage) else getattr(A, "__name__", "A")
    nb = B.name if isinstance(B, Stage) else getattr(B, "__name__", "B")

    def split(state, dt, *params):
        s = fa(state, 0.5 * dt, *params)
        s = fb(s, dt, *params)
        return fa(s, 0.5 * dt, *params)

    split.__name__ = name or f"strang_{na}_{nb}"
    st_name = A.state if isinstance(A, Stage) else "u"
    p_names = A.params if isinstance(A, Stage) else ("dt",)
    return Stage(split, state=st_name, params=p_names, name=split.__name__)


def strang5(
    R: Stage | Callable,
    K: Stage | Callable,
    D: Stage | Callable,
    *,
    name: str | None = None,
) -> Stage:
    """Symmetric 5-stage multiphysics Strang splitting (as in ``adirondax``):
    ``R(dt/2) ∘ K(dt/2) ∘ D(dt) ∘ K(dt/2) ∘ R(dt/2)``."""
    inner = strang(K, D)
    return strang(R, inner, name=name or "strang5")

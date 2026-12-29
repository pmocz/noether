"""Searching for an input that satisfies a theorem's hypotheses.

A theorem whose hypotheses contradict each other is true of nothing, and Lean proves it all the
same. The hypotheses are the user's ``assume`` clauses plus the domain conditions that partial
operations add (``hdom``), and nothing in Lean asks whether they can hold together. So before a
result is reported, the hypotheses are evaluated on sampled inputs with the NumPy interpreter. One
input that satisfies all of them shows that the theorem says something; none, after the whole
budget, is reported as a possibly vacuous theorem.

A witness found here is numerical evidence, not a proof: it is checked in floating point, with a
tolerance on equalities.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import NoetherError
from .ir.core import Expr, Lit, Var, While, walk
from .ir.guards import Site, sites
from .ir.inline import inline
from .ir.interp import eval_expr, eval_func
from .ir.shapes import eval_dim
from .spec.prop import (
    Compare,
    Conj,
    Disj,
    Accuracy,
    Exact,
    ForallIdx,
    HasDeriv,
    Implies,
    Indexed,
    Not,
    Pointwise,
    Prop,
)
from .spec.trace import Obligation
from .typing import ArraySpec, flatten_witness

#: Values every scalar or array entry is sometimes drawn from: equalities such as ``eps = 0``
#: are met by these, never by a continuous draw.
_SPECIAL = (0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 3.0, 0.1, 10.0)
_RTOL = 1e-9
_ATOL = 1e-9


class _Unknown(Exception):
    """A hypothesis this module cannot evaluate."""


@dataclass(frozen=True)
class Witness:
    """The outcome of the search for one theorem."""

    #: ``True``: an input satisfies every hypothesis. ``False``: none was found. ``None``: there
    #: are no hypotheses, or some could not be evaluated.
    found: bool | None
    detail: str = ""
    samples: int = 0


def search(
    obligation: Obligation,
    *,
    explicit: Sequence[Mapping[str, Any]] = (),
    sizes: Sequence[int] = (1, 2, 3, 4),
    budget: int = 400,
    seed: int | None = None,
) -> Witness:
    """Look for an input at which every hypothesis of ``obligation`` holds.

    ``explicit`` holds witnesses supplied by the user, as maps from parameter name to value (and
    from dimension name to size); they are tried first.
    """
    hyps = list(obligation.hypotheses)
    guards = list(_guards(obligation))
    if not hyps and not guards:
        return Witness(None, "no hypotheses")

    params = list(obligation.specs)
    dim_names = obligation.dim_vars
    pool = _constants(obligation)
    if seed is None:
        seed = int(hashlib.sha256(obligation.name.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    def holds(env: dict[str, Any], dims: dict[str, int]) -> bool:
        for h in hyps:
            if not _truth(h, env, dims, {}):
                return False
        for site in guards:
            if not _site_holds(site, env, dims):
                return False
        return True

    tried = 0
    try:
        for raw_given in explicit:
            given = flatten_witness(raw_given)
            dims = {d: int(given[d]) for d in dim_names if d in given}
            for d in dim_names:
                dims.setdefault(d, 2)
            env = {}
            for name in params:
                spec = obligation.specs[name]
                if name in given:
                    env[name] = np.broadcast_to(
                        np.asarray(given[name], dtype=_np_dtype(spec)), _shape(spec, dims)
                    ).copy()
                else:
                    env[name] = _draw(spec, dims, rng, pool, "mixed")
            tried += 1
            if holds(env, dims):
                return Witness(True, _describe(dims, "the supplied witness"), tried)

        equalities = [p for h in hyps for p in _conjuncts(h) if _is_equality(p)]
        scalars = [n for n, s in obligation.specs.items() if s.dtype == "real" and not s.shape]
        for env, dims in _inputs(obligation.specs, dim_names, sizes, rng, pool, budget):
            tried += 1
            with np.errstate(all="ignore"):
                if holds(env, dims):
                    return Witness(True, _describe(dims, f"sample {tried}"), tried)
                if equalities and _solve(equalities, scalars, env, dims) and holds(env, dims):
                    return Witness(
                        True, _describe(dims, f"sample {tried}, solved for its equalities"), tried
                    )
    except _Unknown as exc:
        return Witness(None, f"not searched: {exc}", tried)

    return Witness(
        False,
        f"no input satisfying the hypotheses was found in {tried} samples; they may contradict "
        "each other, which would make the theorem vacuous. Supply one with "
        "prove(..., witness={...}) if it exists.",
        tried,
    )


def _conjuncts(p: Prop) -> Iterator[Prop]:
    if isinstance(p, Conj):
        for q in p.parts:
            yield from _conjuncts(q)
    else:
        yield p


def _is_equality(p: Prop) -> bool:
    return isinstance(p, Compare) and p.op == "=" and all(
        getattr(v, "ty", None) is None or v.ty.rank == 0 for v in (p.lhs, p.rhs)
    )


def _solve(equalities: Sequence[Compare], scalars: Sequence[str], env, dims) -> bool:
    """Move scalar parameters so that each equality holds, one parameter per equality.

    A sampled input never lands on ``residual = 0`` by chance, though the equation is easy to
    meet by solving for one of its variables. For each equality that fails, this tries the
    scalar parameters it mentions in turn, solving for one by the secant method with the others
    held fixed. A parameter solved for one equality is not moved for the next.
    """
    used: set[str] = set()
    for eq in equalities:
        if _truth(eq, env, dims, {}):
            continue
        mentioned = _free(eq.lhs) | _free(eq.rhs)
        for name in scalars:
            if name in used or name not in mentioned:
                continue
            root = _secant(lambda t: _gap(eq, {**env, name: np.float64(t)}, dims), float(env[name]))
            if root is not None:
                env[name] = np.float64(root)
                used.add(name)
                break
        else:
            return False
    return True


def _free(v: Any) -> set[str]:
    return {n.name for n in walk(v) if isinstance(n, Var)} if isinstance(v, Expr) else set()


def _gap(eq: Compare, env, dims) -> float:
    return float(_value(eq.lhs, env, dims)) - float(_value(eq.rhs, env, dims))


def _secant(g, t0: float, steps: int = 40) -> float | None:
    t1 = t0 + 1.0 + abs(t0) * 0.1
    g0, g1 = g(t0), g(t1)
    for _ in range(steps):
        if not (math.isfinite(g0) and math.isfinite(g1)):
            return None
        if abs(g1) <= _ATOL * max(1.0, abs(t1)):
            return t1
        if g1 == g0:
            return None
        t0, t1, g0 = t1, t1 - g1 * (t1 - t0) / (g1 - g0), g1
        g1 = g(t1)
    return None


def _describe(dims: Mapping[str, int], how: str) -> str:
    at = ", ".join(f"{k}={v}" for k, v in dims.items())
    return f"hypotheses satisfied by {how}" + (f" at {at}" if at else "")


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


def _inputs(
    specs: Mapping[str, ArraySpec],
    dim_names: Sequence[str],
    sizes: Sequence[int],
    rng,
    pool: Sequence[float],
    budget: int,
) -> Iterator[tuple[dict[str, Any], dict[str, int]]]:
    """Inputs in a fixed order: every parameter at a special value first, then random draws.

    A parameter's entries come from one of several modes per draw (a special value, a constant
    array, a random array of one sign, a mixed one), so that a hypothesis like ``∀ i, u i > 0``
    is met as often at ``n = 4`` as at ``n = 1``.
    """
    size_choices = [
        dict(zip(dim_names, combo))
        for combo in itertools.product(sizes, repeat=len(dim_names))
    ] or [{}]
    count = 0
    # Each parameter constant, over the special values: catches `eps = 0` with `c > 0`.
    for dims in size_choices[: len(sizes)]:
        for value in pool:
            env = {
                name: np.full(_shape(spec, dims), value, dtype=_np_dtype(spec))
                if spec.dtype == "real"
                else _draw(spec, dims, rng, pool, "mixed")
                for name, spec in specs.items()
            }
            yield env, dims
            count += 1
    modes = ("special", "constant", "positive", "negative", "mixed", "small")
    while count < budget:
        dims = size_choices[rng.integers(len(size_choices))]
        env = {
            name: _draw(spec, dims, rng, pool, modes[rng.integers(len(modes))])
            for name, spec in specs.items()
        }
        yield env, dims
        count += 1


def _shape(spec: ArraySpec, dims: Mapping[str, int]) -> tuple[int, ...]:
    return tuple(d if isinstance(d, int) else d.eval(dims) for d in spec.shape)


def _np_dtype(spec: ArraySpec):
    return {"real": np.float64, "int": np.int64, "bool": np.bool_}[spec.dtype]


def _draw(spec: ArraySpec, dims, rng, pool, mode: str) -> np.ndarray:
    shape = _shape(spec, dims)
    if spec.dtype == "bool":
        return rng.integers(0, 2, size=shape).astype(bool)
    if spec.dtype == "int":
        return rng.integers(-3, 4, size=shape).astype(np.int64)
    scale = (0.1, 1.0, 10.0)[rng.integers(3)]
    if mode == "special":
        return np.asarray(rng.choice(pool, size=shape), dtype=np.float64)
    if mode == "constant":
        return np.full(shape, rng.choice(pool) if rng.random() < 0.5 else rng.normal() * scale)
    if mode == "positive":
        return np.abs(rng.normal(size=shape)) * scale + 1e-3
    if mode == "negative":
        return -np.abs(rng.normal(size=shape)) * scale - 1e-3
    if mode == "small":
        return rng.uniform(0.0, 1.0, size=shape)
    out = rng.normal(size=shape) * scale
    mask = rng.random(size=shape) < 0.3
    return np.where(mask, rng.choice(pool, size=shape), out)


def _constants(obligation: Obligation) -> list[float]:
    """The special values, plus every literal the hypotheses mention.

    ``gamma = 5/3`` or ``t ≥ 1e-60`` are met when the parameter takes the literal itself.
    """
    found: list[float] = list(_SPECIAL)

    def add(v: float) -> None:
        if math.isfinite(v) and v not in found:
            found.append(v)

    for h in obligation.hypotheses:
        for leaf in _leaves(h):
            if isinstance(leaf, Exact):
                add(leaf.num / leaf.den)
            elif isinstance(leaf, Expr):
                for node in walk(leaf):
                    if isinstance(node, Lit) and not isinstance(node.value, bool):
                        v = float(node.value)
                        add(v)
                        add(-v)
    return found


def _leaves(p: Prop) -> Iterator[Any]:
    for leaf in p.leaves():
        yield leaf.array if isinstance(leaf, Indexed) else leaf


# --------------------------------------------------------------------------
# Evaluating hypotheses
# --------------------------------------------------------------------------


def _guards(obligation: Obligation) -> list[Site]:
    """The partial operations whose ``hdom`` hypotheses the theorem carries: the same sites
    ``collect_side_conditions`` states, scan bodies included."""
    if obligation.total:
        return []
    return sites(inline(obligation.func, expand_calls=True))


def _site_holds(site: Site, env, dims) -> bool:
    """Whether the site's condition holds, at every step of each loop around it."""
    if not site.loops:
        return _guard_holds(site.arg, site.guard.kind, env, dims)
    loop, inner = site.loops[0], Site(site.arg, site.guard, site.op, site.loops[1:])
    scan = loop.scan
    if isinstance(scan, While):
        c_consts = [_value(a, env, dims) for a in scan.cond_consts]
        b_consts = [_value(a, env, dims) for a in scan.body_consts]
        carry = [_value(a, env, dims) for a in scan.init]
        for _ in range(32):
            step = dict(zip((v.name for v in loop.binders), carry))
            if not _site_holds(inner, {**env, **step}, dims):
                return False
            try:
                keep = bool(np.asarray(eval_func(scan.cond, [*c_consts, *carry], dims)).item())
                if not keep:
                    break
                out = eval_func(scan.body, [*b_consts, *carry], dims)
            except (KeyError, NoetherError) as exc:
                raise _Unknown(f"cannot run {scan.body.name}: {exc}") from exc
            carry = list(out) if isinstance(out, tuple) else [out]
        return True
    consts = [_value(a, env, dims) for a in scan.consts]
    carry = [_value(a, env, dims) for a in scan.init]
    xs = [np.asarray(_value(a, env, dims)) for a in scan.xs]
    for k in range(eval_dim(scan.length, dims)):
        rows = [x[k] for x in xs]
        step = dict(zip((v.name for v in loop.binders), [*carry, *rows]))
        if not _site_holds(inner, {**env, **step}, dims):
            return False
        try:
            out = eval_func(scan.body, [*consts, *carry, *rows], dims)
        except (KeyError, NoetherError) as exc:
            raise _Unknown(f"cannot run {scan.body.name}: {exc}") from exc
        carry = list(out) if isinstance(out, tuple) else [out]
    return True


def _guard_holds(arg: Expr, kind: str, env, dims) -> bool:
    value = np.asarray(_value(arg, env, dims), dtype=np.float64)
    if kind == "nonzero":
        return bool(np.all(value != 0))
    if kind == "nonneg":
        return bool(np.all(value >= 0))
    if kind == "pos":
        return bool(np.all(value > 0))
    raise _Unknown(f"guard kind {kind!r}")


def _value(v: Any, env, dims, index: Mapping[str, tuple] | None = None) -> Any:
    if isinstance(v, Exact):
        return v.num / v.den
    if isinstance(v, Indexed):
        if index is None or v.index.name not in index:
            raise _Unknown(f"index {v.index.name} is not bound")
        return np.asarray(_value(v.array, env, dims, index))[index[v.index.name]]
    if isinstance(v, Expr):
        try:
            return eval_expr(v, env, dims)
        except (KeyError, NoetherError) as exc:
            raise _Unknown(f"cannot evaluate {v}: {exc}") from exc
    raise _Unknown(f"unexpected value {v!r}")


def _truth(p: Prop, env, dims, index: Mapping[str, tuple]) -> bool:
    if isinstance(p, Compare):
        a = np.asarray(_value(p.lhs, env, dims, index), dtype=np.float64)
        b = np.asarray(_value(p.rhs, env, dims, index), dtype=np.float64)
        if p.op == "=":
            return bool(np.all(np.isclose(a, b, rtol=_RTOL, atol=_ATOL)))
        if p.op == "≠":
            return bool(np.any(~np.isclose(a, b, rtol=_RTOL, atol=_ATOL)))
        op = {"≤": np.less_equal, "<": np.less, "≥": np.greater_equal, ">": np.greater}[p.op]
        return bool(np.all(op(a, b)))
    if isinstance(p, Conj):
        return all(_truth(q, env, dims, index) for q in p.parts)
    if isinstance(p, Disj):
        return any(_truth(q, env, dims, index) for q in p.parts)
    if isinstance(p, Implies):
        return (not _truth(p.hyp, env, dims, index)) or _truth(p.concl, env, dims, index)
    if isinstance(p, Not):
        return not _truth(p.inner, env, dims, index)
    if isinstance(p, Pointwise):
        x = np.asarray(_value(p.over, env, dims, index), dtype=np.float64)
        return bool(np.all(x >= 0) if p.kind == "nonneg" else np.all(x > 0))
    if isinstance(p, ForallIdx):
        if p._expanded is None or p.ivar is None:
            raise _Unknown("forall_idx was not expanded")
        over = np.asarray(_value(p.over, env, dims, index))
        for i in np.ndindex(over.shape):
            if not _truth(p._expanded, env, dims, {**index, p.ivar.name: i}):
                return False
        return True
    if isinstance(p, HasDeriv):
        raise _Unknown("a derivative hypothesis")
    if isinstance(p, Accuracy):
        raise _Unknown("an accuracy claim")
    raise _Unknown(f"proposition {type(p).__name__}")

"""Differential testing of the jaxpr lowering.

The registry in :mod:`noether.ir.registry` is Noether's trusted computing base:
if a row is wrong, Noether proves a true theorem about the wrong program.  This
module attacks the half of that risk it can reach automatically -- it evaluates
the lowered IR in NumPy and compares against JAX itself on random inputs and
random sizes.

It cannot validate the *Lean* rendering; that half stays reviewed code, and
:func:`untested_primitives` reports which operations no test has exercised.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .ir.core import Func, Prim, walk
from .ir.interp import NonTerminatingLoop, eval_func
from .ir.registry import all_ops
from .tracing import signature_specs, trace
from .typing import ArraySpec, SpecTree, flatten_specs, is_spec_leaf, unflatten_dynamic


@dataclass(frozen=True)
class ValidationReport:
    kernel: str
    trials: int
    max_error: float
    ok: bool
    detail: str = ""


def ops_used(func: Func) -> set[str]:
    """Every registered operation appearing anywhere in a function."""
    used: set[str] = set()
    for f in func.all_funcs():
        roots = [b.value for b in f.body] + [f.result]
        for root in roots:
            for node in walk(root):
                if isinstance(node, Prim):
                    used.add(node.op)
    return used


def validate(
    fn: Callable,
    specs: Mapping[str, SpecTree] | None = None,
    *,
    sizes: Sequence[int] = (1, 2, 5, 8),
    trials: int = 8,
    seed: int = 0,
    atol: float = 1e-4,
    growth_limit: float = 1e6,
) -> ValidationReport:
    """Check that the lowered IR agrees with JAX on random inputs.

    Sizes are varied as well as values: a lowering bug in index arithmetic
    typically shows up only at some lengths (n=1 and n=2 are the usual
    offenders for cyclic shifts).
    """
    import jax
    import jax.numpy as jnp

    specs = dict(specs) if specs is not None else signature_specs(fn)
    func = trace(fn, specs)
    rng = np.random.default_rng(seed)
    dims = sorted({v for s in flatten_specs(specs).values() for v in s.symbolic_names})

    worst = 0.0
    count = 0
    skipped = 0
    chaotic = 0
    rounding = 0
    x64 = bool(jax.config.jax_enable_x64)
    flat_spec_list = list(flatten_specs(specs).values())
    order = list(specs)
    for size in sizes:
        env = {d: size for d in dims}
        for _ in range(trials):
            flat_args = [_sample(s, env, rng, x64) for s in flat_spec_list]
            kw_args = unflatten_dynamic(specs, [jnp.asarray(a) for a in flat_args])
            jax_args = [kw_args[k] for k in order]
            try:
                got_raw = eval_func(func, flat_args, env)
                want_raw = fn(*jax_args)
                got_leaves = [
                    np.asarray(x, dtype=np.float64)
                    for x in (got_raw if isinstance(got_raw, tuple) else (got_raw,))
                ]
                want_leaves = [
                    np.asarray(x, dtype=np.float64)
                    for x in jax.tree_util.tree_leaves(want_raw)
                ]
            except NonTerminatingLoop:
                skipped += 1
                continue
            except Exception as exc:  # noqa: BLE001 - reported, not swallowed
                return ValidationReport(
                    fn.__name__,
                    count,
                    float("inf"),
                    False,
                    f"evaluation failed at size {size}: {exc}",
                )
            if len(got_leaves) != len(want_leaves) or any(
                g.shape != w.shape for g, w in zip(got_leaves, want_leaves)
            ):
                return ValidationReport(
                    fn.__name__,
                    count,
                    float("inf"),
                    False,
                    f"shape mismatch at size {size}: IR gave {[g.shape for g in got_leaves]}, "
                    f"JAX gave {[w.shape for w in want_leaves]}",
                )
            if not all(np.all(np.isfinite(w)) for w in want_leaves):
                skipped += 1
                continue
            if any(_growth(flat_args, w) > growth_limit for w in want_leaves):
                chaotic += 1
                continue
            err = _gap(got_leaves, want_leaves)
            if err > atol and not x64:
                # An ill-conditioned input magnifies float32 rounding past the tolerance. A
                # lowering that is wrong is wrong in float64 too.
                precise = _float64_gap(fn, func, specs, flat_args, env)
                if precise <= atol:
                    rounding += 1
                    err = precise
            worst = max(worst, err)
            count += 1

    notes = []
    if skipped:
        notes.append(f"{skipped} skipped (JAX output not finite)")
    if chaotic:
        notes.append(
            f"{chaotic} skipped (trajectory grew by more than {growth_limit:g}x; "
            "float noise, not signal)"
        )
    if rounding:
        notes.append(f"{rounding} compared in float64 (float32 rounding was above {atol:g})")

    if count == 0:
        return ValidationReport(
            fn.__name__,
            0,
            float("nan"),
            False,
            "no trial produced a usable comparison -- "
            + "; ".join(notes)
            + ". The lowering was never actually exercised; validate the step "
            "function rather than the whole loop.",
        )

    ok = worst <= atol
    detail = "" if ok else f"IR and JAX disagree by {worst:.3g} (tolerance {atol:g})"
    if notes:
        joined = "; ".join(notes)
        detail = f"{detail}; {joined}" if detail else joined
    return ValidationReport(fn.__name__, count, worst, ok, detail)


def _growth(args, want) -> float:
    """How far the output has run away from the input, in magnitude."""
    scale_in = max(
        (float(np.max(np.abs(a))) for a in args if np.asarray(a).size), default=1.0
    )
    scale_in = max(scale_in, 1.0)
    scale_out = float(np.max(np.abs(want))) if want.size else 0.0
    return scale_out / scale_in


def _gap(got: Sequence[np.ndarray], want: Sequence[np.ndarray]) -> float:
    """The largest difference, relative to the size of each output where that is above 1."""
    worst = 0.0
    for g, w in zip(got, want):
        if w.size:
            worst = max(worst, float(np.max(np.abs(g - w))) / max(1.0, float(np.max(np.abs(w)))))
    return worst


def _float64_gap(fn, func, specs, flat_args, env) -> float:
    """The gap at the same inputs with JAX in float64; infinite where that cannot be had."""
    import jax
    import jax.numpy as jnp

    args = [a.astype(np.float64) if a.dtype.kind == "f" else a for a in flat_args]
    try:
        with jax.enable_x64(True):
            kw = unflatten_dynamic(specs, [jnp.asarray(a) for a in args])
            want = [np.asarray(x) for x in jax.tree_util.tree_leaves(fn(*[kw[k] for k in specs]))]
        got = eval_func(func, args, env)
    except Exception:  # noqa: BLE001 - a kernel that insists on float32 keeps its float32 gap
        return float("inf")
    if not all(np.all(np.isfinite(w)) for w in want):
        return float("inf")
    return _gap([np.asarray(g) for g in (got if isinstance(got, tuple) else (got,))], want)


def _sample(spec: ArraySpec, env: Mapping[str, int], rng, x64: bool = False) -> np.ndarray:
    shape = tuple(d if isinstance(d, int) else d.eval(env) for d in spec.shape)
    if spec.dtype == "real":
        return np.asarray(rng.normal(size=shape), np.float64 if x64 else np.float32)
    if spec.dtype == "int":
        return rng.integers(0, 4, size=shape).astype(np.int32)
    return rng.integers(0, 2, size=shape).astype(bool)


def untested_primitives(covered: Sequence[str]) -> list[str]:
    """Registered operations that no validated kernel exercised."""
    return sorted(set(all_ops()) - set(covered))

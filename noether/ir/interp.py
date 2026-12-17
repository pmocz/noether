"""A NumPy interpreter for the Noether IR.

Its purpose is not execution -- JAX already does that -- but *validation*.  If
``interp(lower(f)) == f`` on random inputs then the jaxpr lowering preserved
semantics.  That check (see :mod:`noether.validate`) is what keeps the most
error-prone half of the trusted computing base honest.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..errors import NoetherError
from .core import Call, Const, Expr, Func, Lit, Prim, Proj, Root, Scan, Tup, Var, While
from .registry import lookup
from .shapes import eval_dim


def eval_func(func: Func, args: Sequence[Any], dims: Mapping[str, int]) -> Any:
    if len(args) != len(func.params):
        raise NoetherError(
            f"{func.name} expects {len(func.params)} arguments, got {len(args)}"
        )
    env = {
        p.name: np.asarray(a, dtype=np.float64)
        if p.ty.dtype == "real"
        else np.asarray(a)
        for p, a in zip(func.params, args)
    }
    for b in func.body:
        env[b.var.name] = eval_expr(b.value, env, dims)
    return eval_expr(func.result, env, dims)


def eval_expr(e: Expr, env: dict[str, Any], dims: Mapping[str, int]) -> Any:
    if isinstance(e, Var):
        return env[e.name]
    if isinstance(e, Lit):
        return np.asarray(e.value, dtype=np.float64 if e.ty.dtype == "real" else None)
    if isinstance(e, Const):
        return e.value
    if isinstance(e, Tup):
        return tuple(eval_expr(x, env, dims) for x in e.elts)
    if isinstance(e, Proj):
        return eval_expr(e.src, env, dims)[e.index]
    if isinstance(e, Call):
        return eval_func(e.func, [eval_expr(a, env, dims) for a in e.args], dims)
    if isinstance(e, Prim):
        opdef = lookup(e.op)
        vals = [eval_expr(a, env, dims) for a in e.args]
        params = _concretise(e.params, dims)
        return opdef.impl(*vals, **params)
    if isinstance(e, Scan):
        return _eval_scan(e, env, dims)
    if isinstance(e, While):
        return _eval_while(e, env, dims)
    if isinstance(e, Root):
        return _eval_root(e, env, dims)
    raise NoetherError(f"cannot interpret {type(e).__name__}")


class NonTerminatingLoop(NoetherError):
    """Raised when a ``while_loop`` exceeds the validation step cap on random inputs."""


def _eval_while(e: While, env, dims, max_steps: int = 10000):
    cond_consts = [eval_expr(a, env, dims) for a in e.cond_consts]
    body_consts = [eval_expr(a, env, dims) for a in e.body_consts]
    carry = [eval_expr(a, env, dims) for a in e.init]
    for _ in range(max_steps):
        keep = bool(np.asarray(eval_func(e.cond, [*cond_consts, *carry], dims)).item())
        if not keep:
            return carry[0] if len(carry) == 1 else tuple(carry)
        out = eval_func(e.body, [*body_consts, *carry], dims)
        carry = list(out) if isinstance(out, tuple) else [out]
    raise NonTerminatingLoop(
        f"while_loop did not terminate within {max_steps} steps during validation"
    )


def _eval_root(e: Root, env, dims):
    if e.solve_jaxpr is None:
        raise NoetherError("cannot interpret opaque custom_root without solve_jaxpr")
    import jax
    import jax.numpy as jnp

    raw_vals = [eval_expr(a, env, dims) for a in e.solve_args]
    jaxpr = e.solve_jaxpr.jaxpr if hasattr(e.solve_jaxpr, "jaxpr") else e.solve_jaxpr
    consts = e.solve_jaxpr.consts if hasattr(e.solve_jaxpr, "consts") else []
    try:
        vals = [jnp.asarray(v) for v in raw_vals]
        outs = [np.asarray(x, dtype=np.float64) for x in jax.core.eval_jaxpr(jaxpr, consts, *vals)]
        return outs[0] if len(outs) == 1 else tuple(outs)
    except Exception:
        # Symbolic-shape solve_jaxpr (e.g. containing jnp.roll at symbolic n): fall back to
        # lowering solve_jaxpr through Noether's own IR interpreter.
        from .from_jaxpr import lower_closed_jaxpr

        sub = lower_closed_jaxpr(e.solve_jaxpr, "_custom_root_solve")
        return eval_func(sub, raw_vals, dims)


def _eval_scan(e: Scan, env, dims):
    consts = [eval_expr(a, env, dims) for a in e.consts]
    carry = [eval_expr(a, env, dims) for a in e.init]
    xs = [eval_expr(a, env, dims) for a in e.xs]
    length = eval_dim(e.length, dims)
    for i in range(length):
        slices = [x[i] for x in xs]
        out = eval_func(e.body, [*consts, *carry, *slices], dims)
        carry = list(out) if isinstance(out, tuple) else [out]
    return carry[0] if len(carry) == 1 else tuple(carry)


def _concretise(params: Mapping[str, Any], dims: Mapping[str, int]) -> dict:
    """Replace symbolic dimensions inside op parameters with concrete sizes."""
    out = {}
    for k, v in params.items():
        if isinstance(v, tuple):
            out[k] = tuple(
                eval_dim(x, dims) if not isinstance(x, (int, str)) else x for x in v
            )
        elif not isinstance(v, (int, float, str, bool, type(None))):
            out[k] = eval_dim(v, dims)
        else:
            out[k] = v
    return out

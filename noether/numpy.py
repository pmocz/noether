"""Structure-preserving replacements for a handful of ``jax.numpy`` functions.

Why this module exists
----------------------

``jnp.roll(F, 1)`` on an array of symbolic length ``n`` lowers to::

    slice[start=(mod(-1,n),), limit=(n,)] F
    slice[start=(0,), limit=(mod(-1,n),)] F
    concatenate[dimension=0] ...

The resulting jaxpr is a faithful description of a cyclic shift and a *useless*
one for proving anything: the telescoping argument behind finite-volume
conservation is buried under symbolic modular index arithmetic, and no tactic
will dig it out.

The functions here are real JAX primitives whose implementation, JVP, transpose
and batching rules all defer to ``jax.numpy``.  Your code runs, jits, vmaps and
differentiates exactly as before -- but the jaxpr keeps a single
``noether_roll`` node, which lowers to Lean's ``Tensor.roll`` and meets
``Tensor.sum_roll`` head on.

Usage::

    from noether import numpy as nnp
    F = nnp.roll(F, 1)          # instead of jnp.roll

:mod:`noether.ir.idiom` can recover some of these patterns from unmodified
``jnp`` code, but it is best-effort; this module is exact.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend.core import Primitive
from jax.interpreters import ad, batching, mlir

__all__ = ["diff", "mean", "pad", "primitives", "roll", "sum"]

_PRIMITIVES: dict[str, Primitive] = {}


def _shaped_array(shape, dtype):
    """``ShapedArray`` has moved around between JAX releases; isolate the import
    here so a future move is a one-line fix."""
    try:
        from jax.core import ShapedArray
    except (ImportError, AttributeError):  # pragma: no cover - version shim
        from jax._src.core import ShapedArray
    return ShapedArray(tuple(shape), dtype)


def _define(name: str, impl, *, jvp_of_impl=True):
    """Create a primitive that behaves exactly like ``impl`` under every
    JAX transform, but survives tracing as a single node."""
    prim = Primitive(name)
    prim.def_impl(functools.partial(_eval_via, impl))

    @prim.def_abstract_eval
    def _abstract(*avals, **params):
        out = jax.eval_shape(
            functools.partial(impl, **params),
            *[jax.ShapeDtypeStruct(a.shape, a.dtype) for a in avals],
        )
        return _shaped_array(out.shape, out.dtype)

    # Differentiation, batching and compilation all route back to ``impl``,
    # so the primitive is semantically invisible outside of tracing.
    mlir.register_lowering(prim, mlir.lower_fun(impl, multiple_results=False))
    ad.primitive_jvps[prim] = functools.partial(_jvp_via, impl, prim)
    batching.primitive_batchers[prim] = functools.partial(_batch_via, impl, prim)

    _PRIMITIVES[name] = prim
    return prim


def _eval_via(impl, *args, **params):
    return jax.jit(functools.partial(impl, **params))(*args)


def _jvp_via(impl, prim, primals, tangents, **params):
    fn = functools.partial(impl, **params)
    return jax.jvp(fn, primals, tangents)


def _batch_via(impl, prim, batched_args, batch_dims, **params):
    fn = functools.partial(impl, **params)
    out = jax.vmap(fn, in_axes=batch_dims, out_axes=0)(*batched_args)
    return out, 0


# --------------------------------------------------------------------------
# roll
# --------------------------------------------------------------------------

roll_p = _define(
    "noether_roll", lambda x, *, shift, axis: jnp.roll(x, shift, axis=axis)
)
ad.deflinear(roll_p, lambda ct, *, shift, axis: (roll(ct, -shift, axis=axis),))


def roll(x, shift: int, axis: int = 0):
    """Cyclic shift, kept atomic in the jaxpr.

    Equivalent to ``jnp.roll(x, shift, axis)``.  ``shift`` must be a Python
    integer -- a traced shift would make the Lean statement quantify over it,
    which ``Tensor.sum_roll`` supports but which no current property needs.
    """
    if not isinstance(shift, (int, np.integer)):
        raise TypeError(
            f"noether.numpy.roll needs a static integer shift, got {type(shift)}. "
            "A traced shift cannot be reflected into the Lean statement."
        )
    return roll_p.bind(x, shift=int(shift), axis=int(axis))


# --------------------------------------------------------------------------
# diff / mean -- same idea, different idiom
# --------------------------------------------------------------------------

diff_p = _define("noether_diff", lambda x, *, axis: jnp.diff(x, axis=axis))


def diff(x, axis: int = 0):
    """First difference ``x[1:] - x[:-1]``, kept atomic."""
    return diff_p.bind(x, axis=int(axis))


mean_p = _define("noether_mean", lambda x: jnp.mean(x))


def mean(x):
    """Arithmetic mean over all elements, kept atomic (avoids a ``div`` by a
    shape-derived constant, which would drag ``n ≠ 0`` into every theorem)."""
    return mean_p.bind(x)


# --------------------------------------------------------------------------
# pad -- ghost cells, periodic ones included
# --------------------------------------------------------------------------


def _pad_impl(x, *, pad_width, mode, constant_values):
    if mode == "wrap":
        return jnp.pad(x, pad_width, mode="wrap")
    return jnp.pad(x, pad_width, constant_values=constant_values)


pad_p = Primitive("noether_pad")
pad_p.def_impl(functools.partial(_eval_via, _pad_impl))


@pad_p.def_abstract_eval
def _pad_abstract(x, *, pad_width, mode, constant_values):
    # Computed here rather than through `jax.eval_shape(jnp.pad)`: at a symbolic size JAX's own
    # `mode="wrap"` compares `mod(1, n) > 0`, which it cannot decide, and stops.
    shape = tuple(d + lo + hi for d, (lo, hi) in zip(x.shape, pad_width))
    return _shaped_array(shape, x.dtype)


mlir.register_lowering(pad_p, mlir.lower_fun(_pad_impl, multiple_results=False))
ad.primitive_jvps[pad_p] = functools.partial(_jvp_via, _pad_impl, pad_p)
batching.primitive_batchers[pad_p] = functools.partial(_batch_via, _pad_impl, pad_p)
_PRIMITIVES["noether_pad"] = pad_p


def pad(x, pad_width, mode: str = "constant", constant_values: float = 0.0):
    """``jnp.pad`` with ``mode="constant"`` or ``mode="wrap"``, kept atomic.

    ``mode="wrap"`` is what periodic ghost cells are: ``pad(u, 1, mode="wrap")`` is
    ``u[-1], u[0], ..., u[n-1], u[0]``. JAX's own ``jnp.pad`` cannot trace that at a symbolic
    length; this one can, and lowers to Lean's ``Tensor.padWrap0``. ``pad_width`` is an int, a
    ``(before, after)`` pair, or one pair per axis, as for ``jnp.pad``; widths must be static.
    """
    if mode not in ("constant", "wrap"):
        raise ValueError(f"noether.numpy.pad supports mode='constant' and 'wrap', not {mode!r}")
    rank = np.ndim(x)
    width = np.broadcast_to(np.asarray(pad_width, dtype=int), (rank, 2)) if rank else ()
    widths = tuple((int(lo), int(hi)) for lo, hi in width)
    if any(lo < 0 or hi < 0 for lo, hi in widths):
        raise ValueError("noether.numpy.pad needs non-negative widths")
    return pad_p.bind(
        x, pad_width=widths, mode=mode, constant_values=float(constant_values)
    )


def sum(x):
    """Full reduction.  ``jnp.sum`` already lowers cleanly, so this is a plain
    alias kept for symmetry of the import."""
    return jnp.sum(x)


def primitives() -> dict[str, Primitive]:
    """The primitives this module defines, keyed by jaxpr name."""
    return dict(_PRIMITIVES)

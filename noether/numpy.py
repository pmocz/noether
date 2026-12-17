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

__all__ = ["diff", "mean", "primitives", "roll", "sum"]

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


def sum(x):
    """Full reduction.  ``jnp.sum`` already lowers cleanly, so this is a plain
    alias kept for symmetry of the import."""
    return jnp.sum(x)


def primitives() -> dict[str, Primitive]:
    """The primitives this module defines, keyed by jaxpr name."""
    return dict(_PRIMITIVES)

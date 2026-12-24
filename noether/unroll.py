"""Unroll fixed-shape array code into scalar operations.

A kernel that builds a small patch of cells (a 3x3 stencil, the four corners of a cell) is
written with `stack`, 2-D slices, reshapes and reductions over a fixed shape. Noether proves
pointwise and rank-1 code; `unrolled` makes the rest of it pointwise. It traces the kernel once
at its inputs' shapes, then replays the jaxpr with every array held as a numpy object array of
scalar JAX values, so each structural primitive becomes an index shuffle and each arithmetic
one a scalar operation. What Noether traces is then a program over scalars alone.

    @noether.prove(..., shapes={"a": (), "b": ()})
    @noether.unrolled
    def kernel(a, b):
        return jnp.stack([a, b]).sum()

Outputs of shape () come back as scalars and larger ones as a tuple of their elements in C
order, since rebuilding an array would need the primitives this avoids.
"""

from __future__ import annotations

import functools
import operator
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import core as jcore

from .errors import UnsupportedPrimitive

_ELEMENTWISE = frozenset(
    """
    abs add and acos asin atan atan2 cbrt ceil clamp convert_element_type cos cosh div eq exp
    exp2 expm1 floor ge gt integer_pow is_finite le log log1p logistic lt max min mul ne neg not
    or pow rem round rsqrt select_n sign sin sinh sqrt square sub tan tanh xor copy copy_p
    stop_gradient
    """.split()
)

_CALLS = {"pjit": "jaxpr", "jit": "jaxpr", "closed_call": "call_jaxpr", "remat": "jaxpr",
          "checkpoint": "jaxpr", "custom_jvp_call": "call_jaxpr", "custom_vjp_call": "call_jaxpr",
          "custom_vjp_call_jaxpr": "fun_jaxpr"}


def _cells(value: Any) -> np.ndarray:
    """A literal or traced value as an object array of scalars."""
    if isinstance(value, np.ndarray) and value.dtype == object:
        return value
    if isinstance(value, (jax.core.Tracer, jax.Array)):
        out = np.empty(value.shape, dtype=object)
        for idx in np.ndindex(value.shape):
            out[idx] = value[idx] if idx else value
        return out
    arr = np.asarray(value)
    out = np.empty(arr.shape, dtype=object)
    with jax.ensure_compile_time_eval():
        for idx in np.ndindex(arr.shape):
            out[idx] = jnp.asarray(arr[idx], dtype=arr.dtype)
    return out


def _elementwise(prim, args: list[np.ndarray], params: dict) -> np.ndarray:
    shape = np.broadcast_shapes(*(a.shape for a in args))
    args = [np.broadcast_to(a, shape) for a in args]
    out = np.empty(shape, dtype=object)
    for idx in np.ndindex(shape):
        operands = [a[idx] for a in args]
        if any(isinstance(v, jax.core.Tracer) for v in operands):
            out[idx] = prim.bind(*operands, **params)
        else:
            # constants fold now, so index arithmetic stays concrete
            with jax.ensure_compile_time_eval():
                out[idx] = prim.bind(*operands, **params)
    return out


def _broadcast_in_dim(x: np.ndarray, shape, broadcast_dimensions, **_) -> np.ndarray:
    expanded = [1] * len(shape)
    for src, dst in enumerate(broadcast_dimensions):
        expanded[dst] = x.shape[src]
    return np.broadcast_to(x.reshape(expanded), tuple(shape)).copy()


def _slice(x, start_indices, limit_indices, strides=None, **_):
    strides = strides or (1,) * x.ndim
    return x[tuple(slice(a, b, s) for a, b, s in zip(start_indices, limit_indices, strides))]


def _reduce(fn):
    def reduce(x, axes, **_):
        axes = tuple(sorted(axes))
        if not axes:
            return x.copy()
        moved = np.moveaxis(x, axes, range(-len(axes), 0))
        flat = moved.reshape(moved.shape[: moved.ndim - len(axes)] + (-1,))
        out = np.empty(flat.shape[:-1], dtype=object)
        for idx in np.ndindex(out.shape):
            out[idx] = functools.reduce(fn, list(flat[idx]))
        return out

    return reduce


def _dot_general(x, y, dimension_numbers, **_):
    (cx, cy), (bx, by) = dimension_numbers
    if bx or by:
        raise UnsupportedPrimitive("dot_general with batch dimensions", source="noether.unrolled")
    free_x = [d for d in range(x.ndim) if d not in cx]
    free_y = [d for d in range(y.ndim) if d not in cy]
    xs = np.transpose(x, free_x + list(cx)).reshape([x.shape[d] for d in free_x] + [-1])
    ys = np.transpose(y, free_y + list(cy)).reshape([y.shape[d] for d in free_y] + [-1])
    out = np.empty(xs.shape[:-1] + ys.shape[:-1], dtype=object)
    for i in np.ndindex(xs.shape[:-1]):
        for j in np.ndindex(ys.shape[:-1]):
            terms = [a * b for a, b in zip(xs[i], ys[j])]
            out[i + j] = functools.reduce(operator.add, terms)
    return out


def _iota(dtype, shape, dimension, **_):
    grid = np.indices(shape)[dimension]
    return _cells(grid.astype(dtype))


def _pad(x, padding_value, padding_config):
    if any(interior for _, _, interior in padding_config):
        raise UnsupportedPrimitive("pad with interior padding", source="noether.unrolled")
    out = x
    for axis, (lo, hi, _) in enumerate(padding_config):
        if lo < 0:
            out = np.take(out, range(-lo, out.shape[axis]), axis=axis)
            lo = 0
        if hi < 0:
            out = np.take(out, range(0, out.shape[axis] + hi), axis=axis)
            hi = 0
        fill = np.empty(out.shape[:axis] + (lo,) + out.shape[axis + 1 :], dtype=object)
        fill.fill(padding_value[()])
        after = np.empty(out.shape[:axis] + (hi,) + out.shape[axis + 1 :], dtype=object)
        after.fill(padding_value[()])
        out = np.concatenate([fill, out, after], axis=axis)
    return out


def _concrete(a: np.ndarray) -> np.ndarray:
    """An index operand's values, which must not depend on the kernel's inputs."""
    try:
        return np.vectorize(lambda v: np.asarray(v).item(), otypes=[object])(a).astype(np.int64)
    except (jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError) as e:
        raise UnsupportedPrimitive(
            "indexing at a traced position", source="noether.unrolled"
        ) from e


def _labels(shape) -> jax.Array:
    """Each element's flat position, as a float array a primitive can move about."""
    return jnp.arange(int(np.prod(shape, dtype=np.int64)), dtype=jnp.float64).reshape(shape)


def _gathered(prim, operand: np.ndarray, indices: list[np.ndarray], params: dict) -> np.ndarray:
    """A gather or dynamic slice at concrete indices: where each output element comes from."""
    with jax.ensure_compile_time_eval():
        found = np.asarray(
            prim.bind(_labels(operand.shape), *map(jnp.asarray, indices), **params)
        )
    flat = operand.reshape(-1)
    out = np.empty(found.shape, dtype=object)
    for idx in np.ndindex(found.shape):
        out[idx] = flat[int(found[idx])]
    return out


def _scattered(prim, operand, indices, updates, params, mode: str) -> np.ndarray:
    """A scatter at concrete indices: each update lands where a one-hot update of it lands.

    mode "set" overwrites, "add" adds and "mul" multiplies (`x.at[i].set`, `.add`, `.multiply`). The
    landing places are found by binding the scatter itself to numbers: a 1 into zeros for set and add,
    a 2 into ones for mul, whose other updates are the neutral 1.
    """
    out = operand.copy()
    for j in np.ndindex(updates.shape):
        with jax.ensure_compile_time_eval():
            if mode == "mul":
                base = jnp.ones(operand.shape, jnp.float64)
                hot = jnp.ones(updates.shape, jnp.float64).at[j].set(2.0)
                landed = np.asarray(prim.bind(base, jnp.asarray(indices), hot, **params)) != 1.0
            else:
                zero = jnp.zeros(operand.shape, jnp.float64)
                hot = jnp.zeros(updates.shape, jnp.float64).at[j].set(1.0)
                landed = np.asarray(prim.bind(zero, jnp.asarray(indices), hot, **params))
        for pos in zip(*np.nonzero(landed)):
            if mode == "add":
                out[pos] = out[pos] + updates[j]
            elif mode == "mul":
                out[pos] = out[pos] * updates[j]
            else:
                out[pos] = updates[j]
    return out


_SCATTER_MODES = {
    "scatter": "set",
    "scatter-add": "add",
    "scatter_add": "add",
    "scatter-mul": "mul",
    "scatter_mul": "mul",
}


def _updated(prim, operand, update, starts, params) -> np.ndarray:
    """dynamic_update_slice at concrete starts."""
    with jax.ensure_compile_time_eval():
        found = np.asarray(
            prim.bind(
                _labels(operand.shape), -1.0 - _labels(update.shape), *map(jnp.asarray, starts)
            )
        )
    out = operand.copy()
    flat = update.reshape(-1)
    for idx in np.ndindex(found.shape):
        if found[idx] < 0:
            out[idx] = flat[int(-1.0 - found[idx])]
    return out


_STRUCTURAL = {
    "broadcast_in_dim": _broadcast_in_dim,
    "reshape": lambda x, new_sizes, dimensions=None, **_: x.reshape(tuple(new_sizes)),
    "squeeze": lambda x, dimensions, **_: x.reshape(
        tuple(n for d, n in enumerate(x.shape) if d not in dimensions)
    ),
    "expand_dims": lambda x, dimensions, **_: np.expand_dims(x, dimensions),
    "transpose": lambda x, permutation, **_: np.transpose(x, permutation),
    "slice": _slice,
    "rev": lambda x, dimensions, **_: np.flip(x, dimensions),
    "reduce_sum": _reduce(operator.add),
    "reduce_max": _reduce(lambda a, b: jnp.maximum(a, b)),
    "reduce_min": _reduce(lambda a, b: jnp.minimum(a, b)),
    "reduce_prod": _reduce(operator.mul),
    "dot_general": _dot_general,
}


def _eval(jaxpr: jcore.Jaxpr, consts, args) -> list[np.ndarray]:
    env: dict = {}

    def read(v):
        if isinstance(v, jcore.Literal):
            return _cells(v.val)
        return env[v]

    for v, c in zip(jaxpr.constvars, consts):
        env[v] = _cells(c)
    for v, a in zip(jaxpr.invars, args):
        env[v] = a
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        ins = [read(v) for v in eqn.invars]
        params = dict(eqn.params)
        if name in _CALLS:
            inner = params[_CALLS[name]]
            closed = inner if hasattr(inner, "jaxpr") else jcore.ClosedJaxpr(inner, ())
            if name.startswith("custom"):
                ins = ins[: len(closed.jaxpr.invars)]
            outs = _eval(closed.jaxpr, closed.consts, ins)
        elif name in _ELEMENTWISE:
            outs = [_elementwise(eqn.primitive, ins, params)]
        elif name == "stack":
            outs = [np.stack(ins, axis=params["axis"])]
        elif name == "concatenate":
            outs = [np.concatenate(ins, axis=params["dimension"])]
        elif name == "iota":
            outs = [_iota(params["dtype"], params["shape"], params["dimension"])]
        elif name == "pad":
            outs = [_pad(ins[0], ins[1], params["padding_config"])]
        elif name == "gather":
            outs = [_gathered(eqn.primitive, ins[0], [_concrete(ins[1])], params)]
        elif name == "dynamic_slice":
            outs = [_gathered(eqn.primitive, ins[0], [_concrete(i) for i in ins[1:]], params)]
        elif name == "dynamic_update_slice":
            starts = [_concrete(i) for i in ins[2:]]
            outs = [_updated(eqn.primitive, ins[0], ins[1], starts, params)]
        elif name in _SCATTER_MODES:
            mode = _SCATTER_MODES[name]
            outs = [_scattered(eqn.primitive, ins[0], _concrete(ins[1]), ins[2], params, mode)]
        elif name in _STRUCTURAL:
            outs = [_STRUCTURAL[name](*ins, **params)]
        else:
            raise UnsupportedPrimitive(name, source="noether.unrolled")
        for v, o in zip(eqn.outvars, outs):
            env[v] = o
    return [read(v) for v in jaxpr.outvars]


def unrolled(fn):
    """`fn` as a program over scalars: see the module docstring."""

    @functools.wraps(fn)
    def scalar(*args):
        specs = [jax.ShapeDtypeStruct(jnp.shape(a), jnp.result_type(a)) for a in args]
        flat_fn = lambda *xs: jax.tree.leaves(fn(*xs))  # noqa: E731
        closed = jax.make_jaxpr(flat_fn)(*specs)
        cells = [_cells(a) for a in args]
        outs = _eval(closed.jaxpr, closed.consts, cells)
        found = [o[()] if o.shape == () else tuple(o.reshape(-1)) for o in outs]
        tree = jax.tree.structure(jax.eval_shape(fn, *specs))
        return jax.tree.unflatten(tree, found)

    return scalar

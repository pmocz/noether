"""Lowering: ``jaxpr`` -> Noether IR.

This is the only module that knows JAX's primitive surface.  Everything it
cannot translate exactly becomes an :class:`~noether.errors.UnsupportedPrimitive`
with a hint -- never an approximation.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import hashlib
import itertools
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from ..errors import ShapeError, UnsupportedPrimitive, UnsupportedShape
from . import idiom
from .core import (
    BOOL,
    INT,
    DEFINITION_PREFIX,
    KERNEL_PREFIX,
    REAL,
    Binding,
    Call,
    Const,
    Expr,
    Func,
    Lit,
    Prim,
    Proj,
    Root,
    Scan,
    Tup,
    Type,
    Var,
    While,
    tuple_type,
)
from .idiom import match_roll
from .registry import _index_in_range, lookup
from .shapes import dim_add, dim_le_always, dim_sub, dim_to_lean, dim_vars, dims_equal, from_jax_dim, from_jax_shape
from .solver import solver_id

# Handlers take (ctx, eqn, lowered_args) and return an Expr (or a tuple of them
# for multi-output primitives).
Handler = Callable[["LoweringCtx", Any, Sequence[Expr]], Any]
_HANDLERS: dict[str, Handler] = {}


def handler(*names: str):
    def deco(fn: Handler):
        for n in names:
            _HANDLERS[n] = fn
        return fn

    return deco


def supported_primitives() -> list[str]:
    return sorted(_HANDLERS)


# --------------------------------------------------------------------------


def dtype_of(aval) -> str:
    kind = np.dtype(aval.dtype).kind
    if kind == "f":
        return REAL
    if kind in "iu":
        return INT
    if kind == "b":
        return BOOL
    raise UnsupportedPrimitive(
        f"dtype {aval.dtype}",
        hint="Noether models real, integer and boolean values only "
        "(complex arithmetic has no Lean model here yet)",
    )


def type_of(aval) -> Type:
    return Type(dtype_of(aval), from_jax_shape(aval.shape))


class LoweringCtx:
    """Per-function lowering state: name generation and sub-function accretion."""

    def __init__(self, name: str, source: str | None = None):
        self.name = name
        self.source = source
        self.bindings: list[Binding] = []
        self.subfuncs: list[Func] = []
        self.idioms: list[str] = []
        self._counter = itertools.count()
        self._const_counter = itertools.count()
        # Names a fresh binding must not take: the function's parameters. A kernel parameter
        # named `t0` would otherwise be shadowed by the first let-binding.
        self.taken: set[str] = set()

    def note_idiom(self, message: str) -> None:
        """Record that a lowered idiom was rebuilt.

        Recovery must never be invisible: the report prints these so a user can
        see that Noether reinterpreted their code, and check it did so
        correctly."""
        if message not in self.idioms:
            self.idioms.append(message)

    def fresh(self, ty: Type, stem: str = "t") -> Var:
        name = f"{stem}{next(self._counter)}"
        while name in self.taken:
            name = f"{stem}{next(self._counter)}"
        return Var(name, ty)

    def bind(self, value: Expr, stem: str = "t") -> Expr:
        """Let-bind an expression, so shared subterms are shared in Lean too."""
        if isinstance(value, (Var, Lit, Const)):
            return value
        v = self.fresh(value.ty, stem)
        self.bindings.append(Binding(v, value))
        return v

    def prim(self, op: str, args: Sequence[Expr], **params) -> Expr:
        opdef = lookup(op)
        ty = opdef.shape_rule([a.ty for a in args], params)
        return Prim(op, tuple(args), dict(params), ty)


def _is_unit_shape(shape) -> bool:
    """A shape with exactly one element, ``(1,)`` or ``(1, 1)``.

    Statistics kept with ``keepdims`` (a layer norm's mean and variance) have such shapes. A
    value of one is lowered as the scalar it holds: the two carry the same number, and
    broadcasting it against a full tensor is then `Tensor.replicate`. Only *computed* values
    get this treatment; a parameter declared with shape ``(1,)`` stays a ``Tensor [1]``.
    """
    return len(shape) > 0 and all(isinstance(d, int) and d == 1 for d in shape)


def _erase_units(shape) -> tuple:
    """A computed value's shape, size-1 axes dropped.

    A size-1 axis holds no information: ``(1, 1, L)`` and ``(L,)`` carry the same ``L`` numbers
    in the same order. Attention for one query and one head computes on ``(1, 1, L)`` scores;
    lowered with the unit axes gone, its einsums are matrix-vector products and its softmax is
    the rank-1 one. This generalises lowering a one-element value as the scalar it holds (every
    axis is a unit axis). Kernel parameters keep their declared shapes.
    """
    return tuple(d for d in shape if not (isinstance(d, int) and d == 1))


def _has_kept_units(x: Expr) -> bool:
    """A parameter or constant that still carries size-1 axes."""
    return isinstance(x, (Var, Const)) and any(isinstance(d, int) and d == 1 for d in x.ty.shape)


def _drop_kept_units(ctx, x: Expr) -> Expr:
    """`x` with its size-1 axes dropped, as every computed value already has them.

    A kernel parameter keeps its declared shape, so a ``(1,)`` bias or an ``(n, 1)`` weight (a
    layer with one output) would meet computed values whose unit axes are gone, and a broadcast
    or elementwise op between the two would have no consistent shape. Its uses read it unit-free
    instead: ``x[0]`` for a ``(1,)`` vector, ``Tensor.row x 0`` for a leading unit axis and
    ``Tensor.face1 x 0`` for a second one. The parameter itself keeps its declared type.

    Applied only where the declared shape would otherwise fail to lower (a refused broadcast,
    elementwise operands of different shapes), so kernels that already lowered are unchanged.
    """
    while x.ty.rank > 0:
        units = [i for i, d in enumerate(x.ty.shape) if isinstance(d, int) and d == 1]
        if not units:
            break
        if x.ty.rank == 1:
            x = ctx.bind(ctx.prim("get", (x,), index=0))
        elif units[0] in (0, 1):
            x = ctx.bind(ctx.prim("drop_unit", (x,), axis=units[0]))
        else:
            break  # a unit axis past the second: left to the handlers, which refuse it clearly
    return x


def erased_type_of(aval) -> Type:
    t = type_of(aval)
    return Type(t.dtype, _erase_units(t.shape))


def _axis_map(aval, arg: Expr) -> list[int | None]:
    """Where each axis of the jaxpr value `aval` sits in its lowered expression `arg`: ``None``
    for a dropped unit axis. A value that kept all of its axes (a parameter) maps one to one."""
    shape = from_jax_shape(aval.shape)
    if arg.ty.rank == len(shape):
        return list(range(len(shape)))
    out: list[int | None] = []
    j = 0
    for d in shape:
        if isinstance(d, int) and d == 1:
            out.append(None)
        else:
            out.append(j)
            j += 1
    if j != arg.ty.rank:
        raise ShapeError(f"lowered {arg.ty} does not match jaxpr shape {shape} -- a Noether bug")
    return out


def _require_all_axes(eqn, args, what: str) -> None:
    for iv, a in zip(eqn.invars, args):
        if hasattr(iv, "aval") and a.ty.rank != len(iv.aval.shape) and a.ty.rank != 0:
            raise UnsupportedPrimitive(
                f"{what} of an array lowered without its size-1 axes",
                hint="only elementwise ops, reductions, contractions, transposes and reshapes "
                "see through dropped unit axes",
            )


def _bound_value(ctx: LoweringCtx, e: Expr) -> Expr:
    """What a let-bound variable stands for, looking through identity casts."""
    while True:
        if isinstance(e, Var):
            for b in ctx.bindings:
                if b.var is e:
                    e = b.value
                    break
            else:
                return e
        elif isinstance(e, Prim) and e.op == "of_int":
            e = e.args[0]
        else:
            return e


def _shows_shape(ctx: LoweringCtx, e: Expr) -> bool:
    """Whether Lean can read the whole shape of `e` off its text. ``Tensor.rows v`` does not say
    how many rows, nor ``Tensor.replicate c`` anything, so an elementwise expression of only
    these leaves it open; an operand that is a parameter, say, settles it for the rest."""
    e = _bound_value(ctx, e)
    if not isinstance(e, Prim):
        return not isinstance(e, Lit)
    if e.op in ("rows", "cols", "replicate"):
        return False
    if e.op in _DIRECT.values():
        return any(_shows_shape(ctx, a) for a in e.args)
    return True


def _vector_against_matrix(ctx, a: Expr, aval, out_full) -> Expr | None:
    """An elementwise operand of shape ``(1, n)`` or ``(m, 1)`` against an ``(m, n)`` result:
    ``lax`` broadcasts its size-1 axis implicitly (``k + b``). Lowered without its unit axes the
    operand is a vector; this makes it the matrix whose rows (or columns) it is."""
    if aval is None or a.ty.rank != 1:
        return None
    out = _erase_units(out_full)
    a_full = from_jax_shape(aval.shape)
    if len(out) != 2 or len(a_full) != len(out_full):
        return None
    out_pos: list[int | None] = []
    for d in out_full:
        out_pos.append(None if isinstance(d, int) and d == 1 else
                       len([p for p in out_pos if p is not None]))
    kept = [out_pos[i] for i, d in enumerate(a_full)
            if not (isinstance(d, int) and d == 1)]
    if len(kept) != 1 or kept[0] is None or a.ty.shape[0] != out[kept[0]]:
        return None
    op = "rows" if kept[0] == 1 else "cols"
    return ctx.prim(op, (a,), shape=out, along=op)


def _expand_units(ctx, a: Expr, aval, out_full) -> Expr | None:
    """An elementwise operand whose size-1 axes ``lax`` stretches to the result's, as in
    ``x[None, :, :] - x[:, None, :]``: a new axis for each one stretched."""
    if aval is None or len(aval.shape) != len(out_full):
        return None
    where = _axis_map(aval, a)
    if [w for w in where if w is not None] != list(range(a.ty.rank)):
        return None
    axis = 0
    stretched = []
    for w, d in zip(where, out_full):
        if isinstance(d, int) and d == 1:
            if w is not None:
                return None  # a parameter that kept a unit axis the result does not have
            continue
        if w is None:
            stretched.append((axis, d))
        elif a.ty.shape[w] != d:
            return None
        axis += 1
    for ax, size in stretched:  # in ascending order, so each lands at its final position
        a = ctx.bind(ctx.prim("broadcast_axis", (a,), axis=ax, size=size))
    return a


def _broadcast(ctx: LoweringCtx, args: Sequence[Expr], out_shape, eqn=None) -> list[Expr]:
    """jaxpr allows scalar operands to stand in for full-shape ones.

    Lean's ``Tensor`` has no implicit broadcasting -- ``Tensor.replicate`` is
    explicit -- so we materialise it here rather than leaving the emitter to
    guess.
    """
    # Every operand a scalar and the result one element (`x.mean(keepdims=True) + eps`): a
    # scalar result, by the convention that a unit-shaped value is lowered as a scalar.
    if all(a.ty.rank == 0 for a in args) and _is_unit_shape(out_shape):
        return list(args)
    out = []
    for i, a in enumerate(args):
        if eqn is not None and a.ty.rank == 1 and len(out_shape) == 2:
            aval = getattr(eqn.invars[i], "aval", None)
            full = from_jax_shape(eqn.outvars[0].aval.shape)
            b = _vector_against_matrix(ctx, a, aval, full)
            if b is not None:
                a = b
        if eqn is not None and a.ty.rank >= 1 and a.ty.shape != tuple(out_shape):
            aval = getattr(eqn.invars[i], "aval", None)
            b = _expand_units(ctx, a, aval, from_jax_shape(eqn.outvars[0].aval.shape))
            if b is not None:
                a = b
        if a.ty.shape != out_shape and a.ty.rank == 0 and len(out_shape) > 0:
            a = Prim(
                "replicate",
                (a,),
                {"shape": tuple(out_shape)},
                Type(a.ty.dtype, tuple(out_shape)),
            )
        out.append(a)
    return out


# --------------------------------------------------------------------------
# Elementwise, comparison, selection
# --------------------------------------------------------------------------

_DIRECT = {
    "add": "add",
    "sub": "sub",
    "mul": "mul",
    "div": "div",
    "neg": "neg",
    "abs": "abs",
    "exp": "exp",
    "expm1": "expm1",
    "log": "log",
    "sqrt": "sqrt",
    "sin": "sin",
    "cos": "cos",
    "tanh": "tanh",
    "logistic": "logistic",
    "sign": "sign",
    "max": "max",
    "min": "min",
    "pow": "pow",
    "lt": "lt",
    "le": "le",
    "gt": "gt",
    "ge": "ge",
    "eq": "eq",
    "ne": "ne",
    "and": "and",
    "or": "or",
    "is_finite": "is_finite",
    "add_any": "add",
    # `lax.rem` is C's fmod; `jnp.mod` adds the correction to the divisor's sign around it.
    "rem": "rem",
    "floor": "floor",
    "ceil": "ceil",
}


@handler("one_minus_square")
def _lower_one_minus_square(ctx, eqn, args):
    """Derivative helper emitted by JAX's VJP of ``tanh``: ``1 - x^2``."""
    (x,) = args
    out_shape = x.ty.shape
    sq = ctx.bind(ctx.prim("mul", (x, x)))
    one = Lit(1.0, Type(REAL, ()))
    if out_shape:
        one = ctx.bind(Prim("replicate", (one,), {"shape": out_shape}, Type(REAL, out_shape)))
    return ctx.prim("sub", (one, sq))


@handler(*_DIRECT)
def _lower_direct(ctx, eqn, args):
    op = _DIRECT[eqn.primitive.name]
    if op == "div" and dtype_of(eqn.outvars[0].aval) == INT:
        # Integers are modelled as reals, which is exact for `+ - *` and `rem`, but `lax.div`
        # of integers rounds toward zero: 7 // 2 would become 3.5.
        raise UnsupportedPrimitive(
            "integer division",
            hint="lax.div of integers rounds toward zero, which the real model does not; "
            "divide floats, or compute the index arithmetic outside the kernel",
        )
    out_shape = _erase_units(from_jax_shape(eqn.outvars[0].aval.shape))
    if len({a.ty.shape for a in args}) > 1:
        # A parameter with declared unit axes meeting a value without them (a computed value,
        # or a scalar the result's shape would replicate to the wrong rank).
        args = [_drop_kept_units(ctx, a) if _has_kept_units(a) else a for a in args]
    if op == "div":
        mean = _recover_mean(ctx, args)
        if mean is not None:
            return mean
    if op in ("max", "min"):
        kept = _drop_infinite_identity(ctx, op, args)
        if kept is not None:
            return _broadcast(ctx, [kept], out_shape)[0]
    return ctx.prim(op, _broadcast(ctx, args, out_shape, eqn))


def _drop_infinite_identity(ctx, op, args) -> Expr | None:
    """``max(-inf, y)`` is ``y``, and ``min(inf, y)`` is ``y``: the infinity is the operation's
    identity, so the result is ``y`` exactly, in floats as well as over the reals (a NaN ``y``
    still comes out NaN). ``jax.nn.softmax`` starts its running max this way, and the real
    model has no ``-inf`` to write, so the literal is dropped rather than refused."""
    identity = float("-inf") if op == "max" else float("inf")
    for i, a in enumerate(args):
        if isinstance(a, Lit) and float(a.value) == identity:
            ctx.note_idiom(f"{op}({identity}, y) is y")
            return args[1 - i]
    return None


def _recover_mean(ctx, args) -> Expr | None:
    """``jnp.mean(x)`` at a symbolic size lowers to ``sum(x) / n`` with ``n`` read off the shape.

    Rebuilt as ``Tensor.mean x``: the same number (`mean` is the sum over the element count),
    without a division whose side condition ``n ≠ 0`` would otherwise reach every theorem.
    """
    num, den = (_bound_value(ctx, a) for a in args)
    if not (isinstance(num, Prim) and num.op == "sum" and isinstance(den, Prim)):
        return None
    if den.op != "dim_value":
        return None
    (x,) = num.args
    if x.ty.rank != 1 or den.params["dim"] != x.ty.shape[0]:
        return None
    ctx.note_idiom("sum(x) / size(x) recovered as mean(x)")
    return ctx.prim("mean", (x,))


@handler("dim_as_value")
def _lower_dim_as_value(ctx, eqn, args):
    """A symbolic size used as a number, e.g. the ``n`` that ``jnp.mean`` divides by."""
    return ctx.prim("dim_value", (), dim=from_jax_dim(eqn.params["dim"]))


_SCATTER_OPS = {"scatter": None, "scatter-add": "add", "scatter_add": "add",
                "scatter-mul": "mul", "scatter_mul": "mul", "scatter-min": "min",
                "scatter_min": "min", "scatter-max": "max", "scatter_max": "max"}


@handler(*_SCATTER_OPS)
def _lower_scatter(ctx, eqn, args):
    """Two scatters are modelled.

    The overwrite of a whole rank-0 value: ``state[...] = v`` (and ``+=``, whose sum JAX computes
    before the scatter) on a scalar, which is how ``nnx.Variable`` updates its value. The result is
    the update.

    An update of a window of the leading axis at a constant start, ``x.at[lo:hi].set(v)``,
    ``.add``, ``.multiply``, ``.min`` and ``.max``: inside the window the entry combined with the
    update, outside it the entry. A scalar update (what ``.at[1:].multiply(2.0)`` broadcasts) is
    ``select(window, x op c, x)``; an array one is padded to the operand's size first.
    """
    operand, indices, updates = args
    dn = eqn.params["dimension_numbers"]
    op = _SCATTER_OPS[eqn.primitive.name]
    plain = op is None and eqn.params.get("update_jaxpr") is None
    no_dims = not any(
        getattr(dn, f, ()) for f in (
            "update_window_dims", "inserted_window_dims", "scatter_dims_to_operand_dims",
            "operand_batching_dims", "scatter_indices_batching_dims",
        )
    )
    if plain and no_dims and operand.ty.rank == 0 and updates.ty.rank == 0:
        return updates
    return _scatter_window(ctx, eqn, op, operand, indices, updates, dn)


def _scatter_window(ctx, eqn, op, x, indices, updates, dn) -> Expr:
    refuse = UnsupportedPrimitive(
        eqn.primitive.name,
        hint="modelled: a whole rank-0 value overwritten (`x[...] = v`), and a window of the "
        "leading axis at a constant start (`x.at[1:].set(v)`, `.add`, `.multiply`, `.min`, "
        "`.max`)",
    )
    rank = x.ty.rank
    if (
        rank == 0
        or tuple(dn.scatter_dims_to_operand_dims) != (0,)
        or tuple(dn.inserted_window_dims)
        or tuple(getattr(dn, "operand_batching_dims", ()))
        or tuple(dn.update_window_dims) != tuple(range(rank))
        or len(eqn.invars[0].aval.shape) != rank
    ):
        raise refuse
    held = _bound_value(ctx, indices)
    if isinstance(held, Prim) and held.op == "replicate" and isinstance(held.args[0], Lit):
        lo = int(held.args[0].value)
    elif isinstance(held, Lit):
        lo = int(held.value)
    else:
        raise UnsupportedPrimitive(
            f"{eqn.primitive.name} at a dynamic index", hint="only constant starts are modelled"
        )
    window = from_jax_shape(eqn.invars[2].aval.shape)
    k = window[0]
    if lo < 0 or window[1:] != x.ty.shape[1:] or dim_le_always(dim_add(lo, k), x.ty.shape[0]) is None:
        raise refuse
    mask = ctx.bind(ctx.prim("window", (), shape=x.ty.shape, lo=lo, k=k))
    held_update = _bound_value(ctx, updates)
    if updates.ty.rank == 0:
        value = updates
    elif isinstance(held_update, Prim) and held_update.op == "replicate" and held_update.args[0].ty.rank == 0:
        value = held_update.args[0]
    else:
        value = None
    if value is not None:
        # Every entry of the window gets the same value: no sizes to line up.
        full = ctx.bind(ctx.prim("replicate", (value,), shape=x.ty.shape))
    else:
        hi = dim_sub(dim_sub(x.ty.shape[0], lo), k)
        if dim_le_always(dim_add(lo, k), x.ty.shape[0]) is not True:
            raise UnsupportedShape(
                f"{eqn.primitive.name} writes {k} entries from {lo} into a leading axis of size "
                f"{x.ty.shape[0]}, which fits only when every size is at least 1, as JAX assumes; "
                "declare the size as 'n + 1' so that it fits at every size"
            )
        fill = Lit(1.0 if op == "mul" else 0.0, Type(REAL, ()))
        full = ctx.bind(
            ctx.prim("pad", (updates, fill), axis=0, lo=lo, hi=hi, size=x.ty.shape[0])
        )
    if op is None:
        combined = full
    else:
        combined = ctx.bind(ctx.prim(op, (x, full)))
    # JAX's operand order: the predicate, then the value where it is false, then where true.
    return ctx.prim("select", (mask, x, combined))


@handler("reshape")
def _lower_reshape(ctx, eqn, args):
    """Only the reshapes that keep a value's elements in place: to or from a one-element shape
    (a statistic kept with ``keepdims``), and the identity."""
    (x,) = args
    new = from_jax_shape(eqn.params["new_sizes"])
    if new == x.ty.shape or _erase_units(new) == x.ty.shape:
        return x  # the identity, or only unit axes added or removed: the same elements in order
    if x.ty.rank == 0 and _is_unit_shape(new):
        return x
    if _is_unit_shape(x.ty.shape) and _erase_units(new) == ():
        return _drop_axes(ctx, x, range(x.ty.rank))
    from .shapes import dim_mul

    if eqn.params.get("dimensions") is None:
        # A vector into a matrix, row-major (`u.reshape(n, 2)`: pairs of cells, as a multigrid
        # restriction averages them), and back.
        if x.ty.rank == 1 and len(new) == 2 and dims_equal(dim_mul(new[0], new[1]), x.ty.shape[0]) in (
            "same",
            "always",
        ):
            return ctx.prim("unflatten", (x,), shape=new)
        if x.ty.rank == 2 and len(new) == 1 and dims_equal(
            dim_mul(x.ty.shape[0], x.ty.shape[1]), new[0]
        ) in ("same", "always"):
            return ctx.prim("flatten", (x,), shape=new)
    raise UnsupportedPrimitive(
        f"reshape {x.ty} -> {new}",
        hint="modelled: reshapes to and from one-element shapes, and a vector of a*b entries "
        "to an [a, b] matrix and back",
    )


@handler("integer_pow")
def _lower_integer_pow(ctx, eqn, args):
    return ctx.prim("integer_pow", args, y=int(eqn.params["y"]))


@handler("square")
def _lower_square(ctx, eqn, args):
    """``lax.square`` (what ``x**2`` and ``jnp.square`` lower to) is ``x ^ 2``."""
    return ctx.prim("integer_pow", args, y=2)


@handler("rsqrt")
def _lower_rsqrt(ctx, eqn, args):
    """``lax.rsqrt x`` is ``1 / sqrt x``: the division and the root each bring their own side
    condition, ``x ≥ 0`` and ``sqrt x ≠ 0``, so the ledger shows both."""
    (x,) = args
    one = _broadcast(ctx, [Lit(1.0, Type(x.ty.dtype, ()))], x.ty.shape)[0]
    return ctx.prim("div", (one, ctx.bind(ctx.prim("sqrt", (x,)))))


@handler("select_n")
def _lower_select(ctx, eqn, args):
    if len(args) != 3:
        raise UnsupportedPrimitive(
            "select_n with more than two branches",
            hint="rewrite as nested jnp.where; Lean's Tensor.select is binary",
        )
    out_shape = _erase_units(from_jax_shape(eqn.outvars[0].aval.shape))
    pred, on_false, on_true = _broadcast(ctx, args, out_shape)
    return ctx.prim("select", (pred, on_false, on_true))


@handler("stop_gradient", "copy", "convert_element_type", "reduce_precision")
def _lower_identity(ctx, eqn, args):
    src, dst = eqn.invars[0].aval, eqn.outvars[0].aval
    if dtype_of(src) != dtype_of(dst):
        if dtype_of(src) == BOOL and dtype_of(dst) == REAL:
            return ctx.prim("of_bool", args)
        if dtype_of(src) == INT and dtype_of(dst) == REAL:
            return ctx.prim("of_int", args)
        raise UnsupportedPrimitive(
            f"{eqn.primitive.name} ({src.dtype} -> {dst.dtype})",
            hint="Noether models float->float conversion as the identity; "
            "narrowing or real->int casts change semantics and are refused",
        )
    return args[0]


@handler("optimization_barrier")
def _lower_optimization_barrier(ctx, eqn, args):
    """``lax.optimization_barrier`` returns its operands. It only tells XLA to compute them once
    and not to fuse them into, and so recompute them in, each of their uses."""
    return args[0] if len(eqn.outvars) == 1 else list(args)


# --------------------------------------------------------------------------
# Structural
# --------------------------------------------------------------------------


@handler("broadcast_in_dim")
def _lower_broadcast(ctx, eqn, args):
    shape = _erase_units(from_jax_shape(eqn.params["shape"]))
    if args[0].ty.rank == 0 and shape == ():
        return args[0]  # a one-element value is lowered as the scalar it holds
    if args[0].ty.rank == 0:
        return ctx.prim("replicate", args, shape=shape)
    if args[0].ty.shape == shape:
        return args[0]  # only unit axes inserted (`q[None, None, :]`)
    x = args[0]
    if x.ty.rank == 1 and len(shape) == 2:
        # Where the vector's axis lands among the result's non-unit axes: 1 is `b[None, :]`,
        # every row the vector; 0 is `b[:, None]`, every column.
        full = from_jax_shape(eqn.params["shape"])
        out_pos: list[int | None] = []
        for d in full:
            unit = isinstance(d, int) and d == 1
            out_pos.append(None if unit else len([p for p in out_pos if p is not None]))
        src = [a for a, w in zip(eqn.params["broadcast_dimensions"],
                                 _axis_map(eqn.invars[0].aval, x)) if w is not None]
        if len(src) == 1 and out_pos[src[0]] is not None:
            op = "rows" if out_pos[src[0]] == 1 else "cols"
            if x.ty.shape[0] == shape[out_pos[src[0]]]:
                return ctx.prim(op, args, shape=shape, along=op)
    # General axis-polymorphic broadcast_in_dim: insert each target axis not covered by
    # broadcast_dimensions in ascending order via `broadcast_axis`.
    bdims = tuple(int(d) for d in eqn.params["broadcast_dimensions"])
    full = from_jax_shape(eqn.outvars[0].aval.shape)
    out_pos_map: list[int | None] = []
    for d in full:
        unit = isinstance(d, int) and d == 1
        out_pos_map.append(None if unit else len([p for p in out_pos_map if p is not None]))
    kept_src = [
        (w, out_pos_map[b])
        for b, w in zip(bdims, _axis_map(eqn.invars[0].aval, x))
        if w is not None and out_pos_map[b] is not None
    ]
    if (
        len(kept_src) == x.ty.rank
        and [s for s, _ in kept_src] == list(range(x.ty.rank))
        and [t for _, t in kept_src] == sorted(t for _, t in kept_src)
        and all(x.ty.shape[s] == shape[t] for s, t in kept_src)
    ):
        covered = {t for _, t in kept_src}
        cur = x
        for ax, dim_size in enumerate(shape):
            if ax not in covered:
                cur = ctx.bind(ctx.prim("broadcast_axis", (cur,), axis=ax, size=dim_size))
        return cur
    if _has_kept_units(x):
        return _lower_broadcast(ctx, eqn, [_drop_kept_units(ctx, x)])
    raise UnsupportedPrimitive(
        "broadcast_in_dim (non-scalar)",
        hint=f"broadcasting {args[0].ty} to {Type(REAL, shape)} is not modelled; "
        "reshape the operands explicitly, or reduce to a rank-1 kernel",
    )


def _roll_params(shift: int, axis: int, rank: int) -> dict | None:
    """The `roll` op's parameters, or None if axis is out of bounds."""
    if rank == 1 and axis == 0:
        return {"shift": shift, "axis": 0}
    if rank >= 2 and 0 <= axis < rank:
        return {"shift": shift, "axis": axis, "rank": rank}
    return None


@handler("noether_roll")
def _lower_roll(ctx, eqn, args):
    params = _roll_params(int(eqn.params["shift"]), int(eqn.params["axis"]), args[0].ty.rank)
    if params is None:
        raise UnsupportedPrimitive(
            f"noether_roll on axis {eqn.params['axis']} of a rank-{args[0].ty.rank} array",
            hint="Tensor.roll0..roll3 shift along the first four axes",
        )
    return ctx.prim("roll", args, **params)


@handler("rev")
def _lower_rev(ctx, eqn, args):
    dims = tuple(eqn.params["dimensions"])
    rank = args[0].ty.rank
    if not dims:
        return args[0]
    if dims != (0,):
        raise UnsupportedPrimitive(
            f"jnp.flip along axes {dims} of a rank-{rank} array",
            hint="Tensor.rev and Tensor.rev0 reflect the first axis; flip one axis at a time, "
            "the first",
        )
    return ctx.prim("rev", args, axis=0, rank=rank)


@handler("noether_diff")
def _lower_diff(ctx, eqn, args):
    return ctx.prim("diff", args)


@handler("noether_mean")
def _lower_mean(ctx, eqn, args):
    return ctx.prim("mean", args)


@handler("transpose")
def _lower_transpose(ctx, eqn, args):
    (x,) = args
    where = _axis_map(eqn.invars[0].aval, x)
    perm = tuple(where[p] for p in eqn.params["permutation"] if where[p] is not None)
    if perm == tuple(range(x.ty.rank)):
        return x  # it only moved unit axes
    return ctx.prim("transpose", args, permutation=perm)


@handler("squeeze")
def _lower_squeeze(ctx, eqn, args):
    if args[0].ty.shape == _erase_units(from_jax_shape(eqn.outvars[0].aval.shape)):
        return args[0]  # the squeezed axes were already dropped
    _require_all_axes(eqn, args, "squeeze")
    return _drop_axes(ctx, args[0], [int(d) for d in eqn.params["dimensions"]])


def _drop_axes(ctx, x: Expr, axes) -> Expr:
    """``x`` without its size-1 ``axes``. At a fixed shape JAX traces ``u[k]`` as a slice of
    length one and a squeeze: that is row ``k`` of ``u``, however many slices led there."""
    sizes, starts = x.ty.shape, [0] * x.ty.rank
    while isinstance(held := _bound_value(ctx, x), Prim) and held.op == "slice":
        if not all(isinstance(lo, int) for lo in held.params["start"]):
            break
        starts = [a + b for a, b in zip(starts, held.params["start"])]
        x = held.args[0]
    axes = set(axes)
    kept = [(starts[i], sizes[i]) for i in range(len(sizes)) if i not in axes]
    for dropped, axis in enumerate(sorted(axes)):
        x = _entry(ctx, x, axis - dropped, starts[axis])
    limits = tuple(dim_add(lo, size) for lo, size in kept)
    return _cut(ctx, x, tuple(lo for lo, _ in kept), limits) if kept else x


def _entry(ctx, x: Expr, axis: int, k: int) -> Expr:
    """``x`` at index ``k`` of ``axis``."""
    if x.ty.rank == 1:
        return ctx.prim("get", (x,), index=k)
    if axis > 1:
        raise UnsupportedPrimitive(
            f"indexing axis {axis} of a rank-{x.ty.rank} array",
            hint="a constant index is modelled on the first two axes (U[k] and U[:, k])",
        )
    return ctx.prim("take", (x,), axis=axis, index=k)


def _cut(ctx, x: Expr, start, limit) -> Expr:
    """``x[start:limit]``, one axis at a time: `Tensor.slice0` and `slice1` cut one axis each, so
    a corner of a grid is two cuts."""
    dims = x.ty.shape
    for axis in reversed(range(len(dims))):
        if start[axis] != 0 or limit[axis] != dims[axis]:
            now = x.ty.shape
            x = ctx.prim(
                "slice",
                (x,),
                start=tuple(start[i] if i == axis else 0 for i in range(len(dims))),
                limit=tuple(limit[i] if i == axis else d for i, d in enumerate(now)),
                stride=(1,) * len(dims),
                axis=axis,
            )
    return x


@handler("concatenate")
def _lower_concat(ctx, eqn, args):
    if any(a.ty.rank == 0 for a in args) and all(a.ty.rank <= 1 for a in args):
        # One-element pieces were lowered as scalars; stacking them builds a vector.
        args = [ctx.bind(ctx.prim("replicate", (a,), shape=(1,), explicit=True))
                if a.ty.rank == 0 else a for a in args]
        return ctx.prim("concatenate", args, dimension=0)
    # A computed piece with a size-1 axis, `u[:1]` of a grid, was lowered without it: put the
    # axis back, as a broadcast of size 1, so the pieces have one rank again.
    restored = []
    for iv, a in zip(eqn.invars, args):
        aval = getattr(iv, "aval", None)
        if aval is not None and 0 < a.ty.rank < len(aval.shape):
            for pos, w in enumerate(_axis_map(aval, a)):
                if w is None:
                    a = ctx.bind(ctx.prim("broadcast_axis", (a,), axis=pos, size=1))
        restored.append(a)
    args = restored
    _require_all_axes(eqn, args, "concatenate")
    return ctx.prim("concatenate", args, dimension=int(eqn.params["dimension"]))


@handler("stack")
def _lower_stack(ctx, eqn, args):
    """JAX 0.12's ``stack`` primitive (``jnp.stack``). Scalars stacked along axis 0 build a vector,
    lowered as the ``concatenate`` of one-element pieces that older JAX emitted itself."""
    if int(eqn.params["axis"]) != 0 or any(a.ty.rank != 0 for a in args):
        raise UnsupportedPrimitive(
            f"stack along axis {eqn.params['axis']} of rank-{max(a.ty.rank for a in args)} arrays",
            hint="only stacking scalars into a vector (`jnp.stack([a, b, ...])`) is modelled",
        )
    pieces = [ctx.bind(ctx.prim("replicate", (a,), shape=(1,), explicit=True)) for a in args]
    return ctx.prim("concatenate", pieces, dimension=0)


@handler("unstack")
def _lower_unstack(ctx, eqn, args):
    """JAX 0.12's ``unstack`` primitive (iterating over an array, ``list(z)``). A vector unstacked
    along axis 0 is its entries, one ``get`` each."""
    (x,) = args
    axis = int(eqn.params["axis"])
    if axis == 0 and x.ty.rank == 1:
        return [ctx.bind(ctx.prim("get", (x,), index=i)) for i in range(len(eqn.outvars))]
    if axis in (0, 1) and x.ty.rank >= 2 and len(eqn.invars[0].aval.shape) == x.ty.rank:
        # `rho, m = U`: each row of a state stored with its variables on the leading axis.
        return [
            ctx.bind(ctx.prim("take", (x,), axis=axis, index=i))
            for i in range(len(eqn.outvars))
        ]
    raise UnsupportedPrimitive(
        f"unstack along axis {axis} of a rank-{x.ty.rank} array",
        hint="modelled: a vector into its entries (`a, b = z`), and an array into its rows "
        "or columns along one of its first two axes (`rho, m = U`)",
    )


@handler("slice")
def _lower_slice(ctx, eqn, args):
    _require_all_axes(eqn, args, "slice")
    strides = eqn.params["strides"] or (1,) * args[0].ty.rank
    start = from_jax_shape(eqn.params["start_indices"])
    limit = from_jax_shape(eqn.params["limit_indices"])
    shape = args[0].ty.shape
    changed = [i for i, (lo, hi, d) in enumerate(zip(start, limit, shape)) if lo != 0 or hi != d]
    if len(shape) > 1 and len(changed) != 1 and all(int(s) == 1 for s in strides):
        return _cut(ctx, args[0], start, limit)
    axis = changed[0] if len(changed) == 1 else (0 if len(shape) == 1 else None)
    return ctx.prim(
        "slice",
        args,
        start=start,
        limit=limit,
        stride=tuple(int(s) for s in strides),
        axis=axis,
    )


@handler("gather")
def _lower_gather(ctx, eqn, args):
    """JAX lowers symbolic-shape slices like ``F[1:]``, ``F[:-1]``, ``Fx[1:, :]`` to a
    ``gather`` with a constant start index along one axis. Lower that back to ``slice``."""
    x, idx = args
    dnums = eqn.params["dimension_numbers"]
    collapsed = tuple(dnums.collapsed_slice_dims)
    smap = tuple(dnums.start_index_map)
    sizes = from_jax_shape(eqn.params["slice_sizes"])
    batched = getattr(dnums, "operand_batching_dims", ())
    if len(smap) != 1 or batched or (collapsed and collapsed != smap):
        raise UnsupportedPrimitive(
            "gather (general indexing)",
            hint="modelled: constant-start single-axis slices (such as F[1:] or Fx[1:, :]) and "
            "one row or column at a constant index (U[0], U[:, 1])",
        )
    held = _bound_value(ctx, idx)
    if isinstance(held, Prim) and held.op == "replicate" and isinstance(held.args[0], Lit):
        start_val = int(held.args[0].value)
    elif isinstance(held, Lit):
        start_val = int(held.value)
    else:
        raise UnsupportedPrimitive(
            "gather at a dynamic index",
            hint="only constant-start slices are modelled",
        )
    axis = int(smap[0])
    if collapsed:
        return _take(ctx, eqn, x, axis, start_val, sizes)
    shape = x.ty.shape
    if start_val < 0:
        raise UnsupportedPrimitive("gather with negative start index")
    from .shapes import dim_add

    starts = tuple(start_val if i == axis else 0 for i in range(len(shape)))
    limits = tuple(
        dim_add(start_val, sizes[i]) if i == axis else sizes[i]
        for i in range(len(shape))
    )
    return Prim(
        "slice",
        (x,),
        {
            "start": starts,
            "limit": limits,
            "stride": (1,) * len(shape),
            "axis": axis,
            "size": sizes[axis],
        },
        type_of(eqn.outvars[0].aval),
    )


def _take(ctx, eqn, x: Expr, axis: int, k: int, sizes) -> Expr:
    """``U[k]`` or ``U[:, k]`` at a constant ``k``: the gather that collapses the indexed axis.

    A state stored with its variables on the leading axis, ``U = (rho, m, E)`` of shape
    ``(3, n)``, selects a variable this way. JAX traces ``U[0]`` at a symbolic ``n`` as a gather
    rather than as the ``slice`` and ``squeeze`` it uses at a fixed shape."""
    _require_all_axes(eqn, [x], "indexing")
    shape = x.ty.shape
    whole = all(sizes[i] == shape[i] for i in range(len(shape)) if i != axis)
    if sizes[axis] != 1 or not whole:
        raise UnsupportedPrimitive(
            "gather (general indexing)",
            hint="only one whole row or column at a constant index (U[0], U[:, 1]) is modelled",
        )
    if k < 0:
        raise UnsupportedPrimitive("gather with negative start index")
    if x.ty.rank == 1:
        return ctx.prim("get", (x,), index=k)
    if axis > 1:
        raise UnsupportedPrimitive(
            f"indexing axis {axis} of a rank-{x.ty.rank} array",
            hint="a constant index is modelled on the first two axes (U[k] and U[:, k])",
        )
    if not _index_in_range(k, shape[axis]):
        raise UnsupportedPrimitive(
            f"index {k} on an axis of size {shape[axis]}",
            hint="the index must be below the axis' size for every size: give the axis a fixed "
            "size (shapes={'U': (3, 'n')}), or one written as 'm + 1' when indexing at 0",
        )
    return ctx.prim("take", (x,), axis=axis, index=k)


@handler("dynamic_slice")
def _lower_dynamic_slice(ctx, eqn, args):
    """``lax.dynamic_slice`` at starts known when tracing: a static slice. JAX clamps each start
    into ``[0, dim - size]``, so a window past the end shifts back to overlap the one before."""
    x, *starts = args
    sizes = eqn.params["slice_sizes"]
    # Symbolic 1D indexing `F[0]` or `F[-1]` lowers to `select(k < 0, k, k + dim)` as start.
    if len(starts) == 1 and x.ty.rank == 1 and sizes == (1,):
        s_val = _bound_value(ctx, starts[0])
        if isinstance(s_val, Prim) and s_val.op == "select":
            pred, on_false, _on_true = (_bound_value(ctx, a) for a in s_val.args)
            if (
                isinstance(pred, Prim)
                and pred.op == "lt"
                and isinstance(on_false, Lit)
                and isinstance(pred.args[0], Lit)
                and isinstance(pred.args[1], Lit)
                and pred.args[1].value == 0
            ):
                k = int(pred.args[0].value)
                if k >= 0:
                    return ctx.prim("get", [x], index=k)
                if k == -1:
                    return ctx.prim("last", [x])
    if not all(isinstance(s, Lit) for s in starts):
        raise UnsupportedPrimitive(
            "dynamic_slice at a start computed while the kernel runs",
            hint="only starts that are constants when tracing are modelled; under "
            "jax.disable_jit() a lax.scan unrolls and its counter becomes one",
        )
    dims = eqn.invars[0].aval.shape
    lo = [min(max(int(s.value), 0), int(d) - int(z)) for s, d, z in zip(starts, dims, sizes)]
    where = _axis_map(eqn.invars[0].aval, x)
    start = tuple(a for a, w in zip(lo, where) if w is not None)
    limit = tuple(a + int(z) for a, z, w in zip(lo, sizes, where) if w is not None)
    if start == (0,) * len(start) and limit == x.ty.shape:
        return x
    held = _bound_value(ctx, x)
    if isinstance(held, Prim) and held.op == "replicate" and held.ty.dtype == x.ty.dtype:
        # Every window of a constant array is that constant (an all-true key mask).
        shape = tuple(b - a for a, b in zip(start, limit))
        return held.args[0] if _is_unit_shape(shape) else ctx.prim("replicate", held.args, shape=shape)
    if len(start) == 1 and limit[0] - start[0] == 1:
        # A one-element window holds no axis: lowered, it is the entry inside.
        return ctx.prim("get", [x], index=start[0])
    return ctx.prim("slice", [x], start=start, limit=limit, stride=(1,) * len(start))


@handler("split")
def _lower_split(ctx, eqn, args):
    """``jnp.split`` of a vector into consecutive pieces: one slice per piece."""
    (x,) = args
    if x.ty.rank != 1 or int(eqn.params["axis"]) != 0:
        raise UnsupportedPrimitive(
            f"split along axis {eqn.params['axis']} of a rank-{x.ty.rank} array",
            hint="Tensor.slice is rank-1; split a vector",
        )
    out, start = [], 0
    for size, var in zip(eqn.params["sizes"], eqn.outvars):
        stop = start + size
        # The piece's type and size are the jaxpr's: the slice rule's `limit - start` would read `2*n - n`
        # where JAX has already simplified it to `n`.
        piece = Prim(
            "slice",
            (x,),
            {
                "start": from_jax_shape((start,)),
                "limit": from_jax_shape((stop,)),
                "stride": (1,),
                "size": from_jax_shape((size,))[0],
            },
            type_of(var.aval),
        )
        out.append(ctx.bind(piece))
        start = stop
    return out


@handler("pad")
def _lower_pad(ctx, eqn, args):
    """``jnp.pad`` with a constant: ghost cells held at a value. One ``pad`` per padded axis,
    the first two axes, each to the size JAX computed."""
    x, value = args
    config = [tuple(int(v) for v in c) for c in eqn.params["padding_config"]]
    return _pad_axes(ctx, eqn, x, config, value)


def _pad_axes(ctx, eqn, x: Expr, config, value: Expr | None) -> Expr:
    _require_all_axes(eqn, [x], "pad")
    out = from_jax_shape(eqn.outvars[0].aval.shape)
    for axis, (lo, hi, interior) in enumerate(config):
        if (lo, hi, interior) == (0, 0, 0):
            continue
        if interior or lo < 0 or hi < 0:
            raise UnsupportedPrimitive(
                "pad with interior or negative padding",
                hint="only padding with non-negative widths before and after is modelled",
            )
        if axis > 1:
            raise UnsupportedPrimitive(
                f"pad along axis {axis}", hint="padding along the first two axes is modelled"
            )
        size = out[axis]
        if dims_equal(dim_add(dim_add(lo, x.ty.shape[axis]), hi), size) not in ("same", "always"):
            raise ShapeError(f"pad: {lo} + {x.ty.shape[axis]} + {hi} is not {size} -- a Noether bug")
        if value is None:
            x = ctx.bind(ctx.prim("pad", (x,), axis=axis, lo=lo, hi=hi, size=size, wrap=True))
        else:
            x = ctx.bind(ctx.prim("pad", (x, value), axis=axis, lo=lo, hi=hi, size=size))
    return x


@handler("noether_pad")
def _lower_noether_pad(ctx, eqn, args):
    """``noether.numpy.pad``: what ``jnp.pad`` does, kept atomic, so that ``mode="wrap"`` (the
    ghost cells of a periodic grid) traces at a symbolic size, where JAX's own cannot."""
    widths = eqn.params["pad_width"]
    if eqn.params["mode"] == "wrap":
        return _pad_axes(ctx, eqn, args[0], [(lo, hi, 0) for lo, hi in widths], None)
    value = Lit(float(eqn.params["constant_values"]), Type(REAL, ()))
    return _pad_axes(ctx, eqn, args[0], [(lo, hi, 0) for lo, hi in widths], value)


@handler("iota")
def _lower_iota(ctx, eqn, args):
    """``jnp.arange(n)``: each entry its index along the leading axis. Integers are modelled
    as reals, which ``+``, ``-``, ``*`` and comparisons keep exact."""
    if int(eqn.params["dimension"]) != 0:
        raise UnsupportedPrimitive(
            f"iota along axis {eqn.params['dimension']}",
            hint="an index along the leading axis (jnp.arange) is modelled",
        )
    shape = _erase_units(from_jax_shape(eqn.outvars[0].aval.shape))
    if not shape:
        return Lit(0.0, Type(REAL, ()))
    return ctx.prim("iota", (), shape=shape)


@handler("not")
def _lower_not(ctx, eqn, args):
    if dtype_of(eqn.invars[0].aval) != BOOL:
        raise UnsupportedPrimitive(
            "bitwise not of integers", hint="`~` of a boolean mask is modelled"
        )
    return ctx.prim("not", args)


@handler("reduce_and", "reduce_or")
def _lower_reduce_logical(ctx, eqn, args):
    (x,) = args
    where = _axis_map(eqn.invars[0].aval, x)
    axes = sorted(where[a] for a in eqn.params["axes"] if where[a] is not None)
    if not axes:
        return x
    if axes != list(range(x.ty.rank)):
        raise UnsupportedPrimitive(
            f"{eqn.primitive.name} over axes {tuple(axes)} of a rank-{x.ty.rank} array",
            hint="jnp.all and jnp.any over the whole array are modelled",
        )
    return ctx.prim("all" if eqn.primitive.name == "reduce_and" else "any", args)


# --------------------------------------------------------------------------
# Reductions
# --------------------------------------------------------------------------

_REDUCE = {
    "reduce_sum": "sum",
    "reduce_prod": "prod",
    "reduce_max": "maximum",
    "reduce_min": "minimum",
}


@handler(*_REDUCE)
def _lower_reduce(ctx, eqn, args):
    where = _axis_map(eqn.invars[0].aval, args[0])
    axes = tuple(sorted(where[a] for a in eqn.params["axes"] if where[a] is not None))
    rank = args[0].ty.rank
    if not axes:
        return args[0]  # a reduction over unit axes only: each output is its single input
    if sorted(axes) == list(range(rank)):
        return ctx.prim(_REDUCE[eqn.primitive.name], args, axes=axes)
    # Leading-axis prefix sum: `jnp.sum(E, axis=0)` on `(g, nx, ny)` or
    # `jnp.sum(I, axis=(0, 1))` on `(g, d, nx, ny)` chains `Tensor.sum0`.
    if eqn.primitive.name == "reduce_sum" and list(axes) == list(range(len(axes))):
        cur = args[0]
        for _ in axes:
            cur = ctx.bind(ctx.prim("sum0", (cur,)))
        return cur
    # Arbitrary-axis partial sum via `Tensor.sumAxis`, reducing highest axis first so
    # earlier axis indices remain unchanged.
    if eqn.primitive.name == "reduce_sum":
        cur = args[0]
        for ax in reversed(axes):
            shape = {} if _shows_shape(ctx, cur) else {"shape": cur.ty.shape}
            cur = ctx.bind(ctx.prim("sum_axis", (cur,), axis=ax, **shape))
        return cur
    raise UnsupportedPrimitive(
        f"{eqn.primitive.name} over axes {axes} of a rank-{rank} array",
        hint="only full reductions to a scalar and partial sums are modelled",
    )


@handler("dot_general")
def _lower_dot(ctx, eqn, args):
    (lc, rc), (lb, rb) = eqn.params["dimension_numbers"]
    a, b = args
    wa, wb = _axis_map(eqn.invars[0].aval, a), _axis_map(eqn.invars[1].aval, b)

    def keep(ls, rs):
        # Paired axes have equal sizes, so a unit axis is dropped on both sides: contracting
        # or batching over a single index is the plain product.
        pairs = [(wa[i], wb[j]) for i, j in zip(ls, rs)]
        pairs = [(i, j) for i, j in pairs if i is not None and j is not None]
        return tuple(i for i, _ in pairs), tuple(j for _, j in pairs)

    lc, rc = keep(lc, rc)
    lb, rb = keep(lb, rb)
    if lb or rb:
        if lb == (0,) and rb == (0,):
            if a.ty.rank == 3 and b.ty.rank == 3 and lc == (2,) and rc == (1,):
                return ctx.prim("batched_matmul", args)
            if a.ty.rank == 3 and b.ty.rank == 2 and lc == (2,) and rc == (1,):
                return ctx.prim("batched_matvec", args)
            if a.ty.rank == 2 and b.ty.rank == 2 and lc == (1,) and rc == (1,):
                return ctx.prim("batched_dot", args)
        raise UnsupportedPrimitive(
            f"batched dot_general with batch {lb}x{rb} and contraction {lc}x{rc} on ranks ({a.ty.rank}, {b.ty.rank})",
            hint="leading-axis batched dot, matvec, and matmul are modelled",
        )
    if a.ty.rank == 1 and b.ty.rank == 1 and lc == (0,) and rc == (0,):
        return ctx.prim("dot", args)
    if a.ty.rank == 2 and b.ty.rank == 1 and lc == (1,) and rc == (0,):
        return ctx.prim("matvec", args)
    if a.ty.rank == 1 and b.ty.rank == 2 and lc == (0,) and rc == (0,):
        # `x @ W`, a dense layer's `inputs @ kernel`: the matrix-vector product with Wᵀ.
        return ctx.prim("matvec", (ctx.bind(ctx.prim("transpose", (b,), permutation=(1, 0))), a))
    if a.ty.rank == 2 and b.ty.rank == 2 and lc == (1,) and rc == (0,):
        return ctx.prim("matmul", args)
    if a.ty.rank == 1 and b.ty.rank == 2 and lc == (0,) and rc == (1,):
        # `k @ q` written as `q · kᵀ`: each row of the matrix against the vector.
        return ctx.prim("matvec", (b, a))
    if a.ty.rank == 2 and b.ty.rank == 1 and lc == (0,) and rc == (0,):
        # `vᵀ w`: the matrix's columns weighted by the vector, an attention read-out.
        return ctx.prim("matvec", (ctx.bind(ctx.prim("transpose", (a,), permutation=(1, 0))), b))
    if (a.ty.rank == 0 or b.ty.rank == 0) and lc == () and rc == ():
        # A scalar against an array with nothing contracted: scaling.
        shape = b.ty.shape if a.ty.rank == 0 else a.ty.shape
        return ctx.prim("mul", tuple(_broadcast(ctx, [a, b], shape)))
    if a.ty.rank == 1 and b.ty.rank == 1 and lc == () and rc == ():
        # The outer product, `a[:, None] * b[None, :]`: attention scores at head dim 1.
        shape = (a.ty.shape[0], b.ty.shape[0])
        cols = ctx.bind(ctx.prim("cols", (a,), shape=shape, along="cols"))
        rows = ctx.bind(ctx.prim("rows", (b,), shape=shape, along="rows"))
        return ctx.prim("mul", (cols, rows))
    raise UnsupportedPrimitive(
        f"dot_general with contraction {lc}x{rc} on ranks ({a.ty.rank}, {b.ty.rank})",
        hint="modelled contractions: vector·vector, matrix·vector, matrix·matrix, "
        "a scalar times an array, and the outer product of two vectors",
    )


# --------------------------------------------------------------------------
# Control flow and calls
# --------------------------------------------------------------------------


@handler(
    "pjit",
    # JAX 0.7 renamed `pjit` to `jit`; `jnp.where`, `jnp.sign` and friends lower through it.
    "jit",
    "closed_call",
    "core_call",
    "eval_jaxpr",
    "custom_jvp_call",
    "custom_vjp_call",
    "custom_vjp_call_jaxpr",
    "remat",
    "remat2",
    "checkpoint",
)
def _lower_call(ctx, eqn, args):
    """Sub-jaxprs become their own Lean definitions.

    Inlining would work, but one Lean ``def`` per Python helper keeps generated
    code readable and lets a lemma proved about a helper be reused by every
    caller.
    """
    inner = _closed_jaxpr_param(eqn)

    # Before descending, check whether this call *is* a lowered idiom.  Plain
    # `jnp.roll` arrives here as a slice/slice/concatenate sub-jaxpr whose shapes
    # contain `mod(-k, n)`; lowering it literally yields a true but unprovable
    # theorem, so we rebuild the shift instead.  See noether/ir/idiom.py.
    rolled = match_roll(eqn, inner)
    if rolled and args[0].ty.rank == 0:
        return args[0]  # one number, lowered without its size-1 axes: every shift is the identity
    params = rolled and _roll_params(rolled.shift, rolled.axis, args[0].ty.rank)
    if params is not None:
        ctx.note_idiom(idiom.describe("jnp.roll"))
        return ctx.prim("roll", args, **params)

    # `jnp.flip` is a jitted `_flip` around one `rev`: a definition of its own would only
    # hide the reflection from the lemmas about it.
    eqns = inner.jaxpr.eqns
    if (
        len(eqns) == 1
        and eqns[0].primitive.name == "rev"
        and list(eqns[0].invars) == list(inner.jaxpr.invars)
        and list(eqns[0].outvars) == list(inner.jaxpr.outvars)
    ):
        return _lower_rev(ctx, eqns[0], args)

    # `pjit` carries the Python function's name; using it directly means every
    # property of `fv_step` refers to the *same* Lean `def fv_step`, which is
    # what makes generated statements readable and lemmas reusable.
    # A call with several results is inlined, since `jax.jvp` makes them of ordinary helpers
    # (`jnp.where`'s returns value and tangent), unless the user asked for a definition.
    if len(eqn.outvars) == 0:
        return []
    defined = (eqn.params.get("name") or "").startswith(DEFINITION_PREFIX)
    if len(eqn.outvars) != 1 and not defined:
        env: dict[Any, Expr] = {}
        for i, (cv, cval) in enumerate(zip(inner.jaxpr.constvars, inner.consts)):
            env[cv] = Const(f"{ctx.name}_k{len(ctx.bindings)}_{i}", np.asarray(cval), type_of(cv.aval))
        for iv, a in zip(inner.jaxpr.invars, args):
            env[iv] = a
        read = _lower_eqns(ctx, inner.jaxpr, env, ctx.name, ctx.source)
        return [read(o) for o in inner.jaxpr.outvars]

    name = eqn.params.get("name")
    if defined:
        name = name[len(DEFINITION_PREFIX) :]
    kernel = None
    if name and name.startswith(KERNEL_PREFIX):
        kernel = name = name[len(KERNEL_PREFIX) :]
    base = _lean_name(name) if name else _lean_name(f"{ctx.name}_{eqn.primitive.name}")
    sub = lower_closed_jaxpr(
        inner, base, param_names=_arg_names(inner), param_types=[a.ty for a in args]
    )
    sub = _uniquely_named(dataclasses.replace(sub, name=_unique_def_name(base, sub)))
    if kernel is not None:
        sub = dataclasses.replace(sub, kernel=kernel)
    ctx.subfuncs.append(sub)
    ctx.subfuncs.extend(sub.subfuncs)
    if len(eqn.outvars) == 1:
        return Call(sub, tuple(args), sub.result.ty)
    v = ctx.bind(Call(sub, tuple(args), sub.result.ty), "call")
    arity = len(eqn.outvars)
    return [Proj(v, i, erased_type_of(ov.aval), arity) for i, ov in enumerate(eqn.outvars)]


#: name -> {signature: name used}. One Python helper called at two shapes (`jnp.var` of an
#: `n`-vector and of an `n + m`-vector) lowers to two definitions; they must not share a name.
_DEF_NAMES: dict[str, dict[str, str]] = {}


def _unique_def_name(base: str, func: Func) -> str:
    sig = " ".join(str(p.ty) for p in func.params) + " -> " + str(func.result.ty)
    seen = _DEF_NAMES.setdefault(base, {})
    if sig not in seen:
        seen[sig] = base if not seen else f"{base}_{len(seen) + 1}"
    return seen[sig]


#: Definition name -> digest of the definition it stands for, within one kernel's module.
_DEFINITIONS: contextvars.ContextVar[dict[str, bytes] | None] = contextvars.ContextVar(
    "noether_definitions", default=None
)


@contextlib.contextmanager
def one_module():
    """Everything lowered inside goes to one Lean module, where a name has one meaning."""
    token = _DEFINITIONS.set({})
    try:
        yield
    finally:
        _DEFINITIONS.reset(token)


def _uniquely_named(func: Func) -> Func:
    """``func``, renamed if its name already stands for a different definition.

    Definitions are merged by name, so two that differ must never share one: Lean would be shown
    the first in place of the second, and could prove a claim that is false of the code. JAX
    gives one name to ``jnp.gradient(u, axis=0)`` and ``jnp.gradient(u, axis=1)``, and the
    bodies of two loops in one kernel are both ``<kernel>_body``.
    """
    known = _DEFINITIONS.get()
    assert known is not None, "lower_closed_jaxpr opens a module when there is none"
    digest = _digest(func)
    name, n = func.name, 1
    while known.setdefault(name, digest) != digest:
        n += 1
        name = f"{func.name}_alt{n}"
    return func if name == func.name else dataclasses.replace(func, name=name)


def _digest(func: Func) -> bytes:
    """A hash of all that a definition says: every field of every node, array contents included."""
    h = hashlib.sha256()

    def add(x) -> None:
        if isinstance(x, Func) and x is not func:
            h.update(f"<{x.name}>".encode())  # already unique, so the name is the definition
        elif isinstance(x, Func):
            add((x.params, x.body, x.result))
        elif isinstance(x, (np.ndarray, np.generic)):
            h.update(f"{x.dtype}{x.shape}".encode())
            h.update(np.ascontiguousarray(x).tobytes())
        elif isinstance(x, Mapping):
            add(sorted(x.items()))
        elif isinstance(x, (tuple, list)):
            h.update(f"({len(x)}".encode())
            for y in x:
                add(y)
        elif dataclasses.is_dataclass(x):
            h.update(type(x).__name__.encode())
            for f in dataclasses.fields(x):
                if f.name != "solve_jaxpr":  # for the interpreter only; `solver` stands for it
                    add(getattr(x, f.name))
        else:
            h.update(f"{type(x).__name__}:{x!r};".encode())

    add(func)
    return h.digest()


def _arg_names(closed) -> Sequence[str] | None:
    """Recover the callee's Python parameter names.

    Without this the generated Lean reads ``fv_step (x0 : ℝ) (x1 : Tensor [n])``,
    which is correct and unreadable; the whole point of emitting definitions is
    that a human can check the statement against what they wrote.
    """
    info = getattr(getattr(closed, "jaxpr", None), "debug_info", None)
    names = getattr(info, "arg_names", None)
    if not names:
        return None
    if len(names) != len(closed.jaxpr.invars):
        return None
    return [str(n) for n in names]


def _closed_jaxpr_param(eqn):
    for key in ("jaxpr", "call_jaxpr", "fun_jaxpr"):
        if key in eqn.params:
            return eqn.params[key]
    raise UnsupportedPrimitive(
        eqn.primitive.name, hint="no sub-jaxpr parameter found on this equation"
    )


def _scan_arity(p) -> tuple[int, int]:
    """``(num_consts, num_carry)`` of a scan equation.

    JAX up to 0.11 recorded the counts as ``num_consts`` / ``num_carry``. Later versions record
    the operand tree instead: ``ft_in``, a flat tree of ``(consts, carry, xs)`` whose ``unpack``
    gives the three groups, each holding one leaf per operand.
    """
    if "num_consts" in p:
        return int(p["num_consts"]), int(p["num_carry"])
    consts, carry, _xs = p["ft_in"].unpack()
    return len(list(consts.vals)), len(list(carry.vals))


@handler("scan")
def _lower_scan(ctx, eqn, args):
    p = eqn.params
    if p.get("reverse"):
        raise UnsupportedPrimitive(
            "reverse scan", hint="Noether.Scan models a left fold only"
        )
    num_consts, num_carry = _scan_arity(p)
    length = from_jax_dim(p["length"])
    body = _uniquely_named(lower_closed_jaxpr(p["jaxpr"], _lean_name(f"{ctx.name}_body")))
    ctx.subfuncs.append(body)
    ctx.subfuncs.extend(body.subfuncs)

    consts = tuple(args[:num_consts])
    init = tuple(args[num_consts : num_consts + num_carry])
    xs = tuple(args[num_consts + num_carry :])
    if len(eqn.outvars) != num_carry:
        raise UnsupportedPrimitive(
            "scan with per-step outputs (ys)",
            hint="Noether models carry-only scans; return the accumulated "
            "state instead of stacking per-step outputs",
        )
    ty = type_of(eqn.outvars[0].aval) if num_carry == 1 else Type("tuple", (), tuple(type_of(ov.aval) for ov in eqn.outvars))
    scan = Scan(body, consts, init, xs, length, num_carry, ty)
    if num_carry == 1:
        return scan
    v = ctx.bind(scan, "carry")
    return [Proj(v, i, type_of(ov.aval), num_carry) for i, ov in enumerate(eqn.outvars)]


@handler("while")
def _lower_while(ctx, eqn, args):
    p = eqn.params
    cond_nconsts = int(p["cond_nconsts"])
    body_nconsts = int(p["body_nconsts"])
    cond = _uniquely_named(lower_closed_jaxpr(p["cond_jaxpr"], _lean_name(f"{ctx.name}_cond")))
    body = _uniquely_named(lower_closed_jaxpr(p["body_jaxpr"], _lean_name(f"{ctx.name}_body")))
    ctx.subfuncs.extend([cond, *cond.subfuncs, body, *body.subfuncs])

    cond_consts = tuple(args[:cond_nconsts])
    body_consts = tuple(args[cond_nconsts : cond_nconsts + body_nconsts])
    init = tuple(args[cond_nconsts + body_nconsts :])
    num_carry = len(init)
    ty = (
        type_of(eqn.outvars[0].aval)
        if num_carry == 1
        else Type("tuple", (), tuple(type_of(ov.aval) for ov in eqn.outvars))
    )
    wl = While(cond, body, cond_consts, body_consts, init, num_carry, ty)
    if num_carry == 1:
        return wl
    v = ctx.bind(wl, "carry")
    return [Proj(v, i, type_of(ov.aval), num_carry) for i, ov in enumerate(eqn.outvars)]


@handler("call_hi_primitive")
def _lower_hi_primitive(ctx, eqn, args):
    prim = eqn.params.get("_prim")
    if prim is not None and type(prim).__name__ == "CustomRoot":
        import jax

        solve_consts, x0, _f_consts, _tangent_consts = jax.tree_util.tree_unflatten(
            prim.in_tree, args
        )
        params = tuple(jax.tree_util.tree_leaves(solve_consts))
        init = tuple(jax.tree_util.tree_leaves(x0))
        solve_args = params + init
        n_out = len(eqn.outvars)
        ty = (
            erased_type_of(eqn.outvars[0].aval)
            if n_out == 1
            else Type("tuple", (), tuple(erased_type_of(ov.aval) for ov in eqn.outvars))
        )
        root = Root(
            params=params,
            init=init,
            ty=ty,
            solver=solver_id(prim.solve_jaxpr),
            solve_jaxpr=prim.solve_jaxpr,
            solve_args=solve_args,
        )
        if n_out == 1:
            return root
        v = ctx.bind(root, "root")
        return [Proj(v, i, erased_type_of(ov.aval), n_out) for i, ov in enumerate(eqn.outvars)]
    raise UnsupportedPrimitive(
        f"call_hi_primitive ({type(prim).__name__})",
        source=ctx.source or ctx.name,
    )


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


#: Names a generated definition must not bind: a parameter called `min` (as `jnp.clip`'s is)
#: would capture the `min` the emitter writes for `lax.min`, and keywords do not parse.
_RESERVED = frozenset(
    "min max abs exp log sqrt sin cos tanh sign sum prod mean map select replicate "
    "fun let in if then else do by at with match have show from Type Prop "
    "Tensor Mask Idx".split()
)


def _lean_name(s: str) -> str:
    out = "".join(c if c.isalnum() or c == "_" else "_" for c in s)
    out = out if out and not out[0].isdigit() else f"f_{out}"
    return f"{out}_" if out in _RESERVED else out


def _lower_eqns(ctx, jaxpr, env: dict, name: str, source: str | None):
    """Lower `jaxpr`'s equations into `ctx`, binding each output in `env`; returns the reader
    that maps a jaxpr atom to its expression."""

    def read(atom) -> Expr:
        if hasattr(atom, "val"):  # jax Literal
            aval = atom.aval
            ty = type_of(aval)
            return Lit(np.asarray(atom.val).item(), Type(ty.dtype, ()))
        if atom in env:
            return env[atom]
        # DropVar or an unbound var: only legal as an output we ignore
        raise ShapeError(f"unbound jaxpr atom {atom!r} in {name}")

    for eqn in jaxpr.eqns:
        pname = eqn.primitive.name
        h = _HANDLERS.get(pname)
        if h is None:
            raise UnsupportedPrimitive(pname, source=source or name)
        args = [read(a) for a in eqn.invars]
        out = h(ctx, eqn, args)
        outs = out if isinstance(out, list) else [out]
        if len(outs) != len(eqn.outvars):
            raise ShapeError(
                f"{pname} produced {len(outs)} results, jaxpr expects "
                f"{len(eqn.outvars)}"
            )
        for ov, val in zip(eqn.outvars, outs):
            if type(ov).__name__ == "DropVar":
                continue
            declared = type_of(ov.aval)
            if val.ty.shape not in (declared.shape, _erase_units(declared.shape)):
                val = _resize(ctx, val, declared, pname, name)
            env[ov] = ctx.bind(val)
    return read


def _resize(ctx, val: Expr, declared: Type, pname: str, name: str) -> Expr:
    """A value whose lowered size is the jaxpr's written another way: ``1 + n`` built by a
    concatenate or a pad where JAX wrote ``n + 1``. Cast to JAX's size, which Lean's ``omega``
    shows equal, when the two agree at every natural number. When they agree only with every
    size at least 1 (``1 + (n - 1)`` and ``n``), JAX's assumption is not one a theorem for every
    ``n`` can make: refuse, and say how to declare the size so that it holds."""
    want = declared.shape
    have = val.ty.shape
    if len(want) == len(have):
        verdicts = [dims_equal(h, w) for h, w in zip(have, want)]
        differ = [i for i, v in enumerate(verdicts) if v != "same"]
        if differ and all(verdicts[i] == "always" for i in differ) and max(differ) <= 1:
            for i in differ:
                val = ctx.bind(ctx.prim("cast", (val,), axis=i, size=want[i]))
            return val
        jax_only = [i for i in differ if verdicts[i] == "jax"]
        if jax_only and all(verdicts[i] in ("always", "jax") for i in differ):
            i = jax_only[0]
            names = sorted(dim_vars(want[i]) | dim_vars(have[i]))
            raise UnsupportedShape(
                f"{pname} in {name} builds a size {dim_to_lean(have[i])} that equals JAX's "
                f"{dim_to_lean(want[i])} only when {' and '.join(n + ' ≥ 1' for n in names)}. "
                "JAX assumes every symbolic size is at least 1; a theorem for every size cannot. "
                f"Declare the size as '{names[0]} + 1' instead of '{names[0]}' (for example "
                f"shapes={{'u': '{names[0]} + 1'}}), so that u[:1] and u[0] exist at every size"
            )
    raise ShapeError(
        f"{pname} in {name}: lowered shape {val.ty} disagrees with "
        f"jaxpr shape {declared} -- this is a Noether bug"
    )


def lower_closed_jaxpr(
    closed,
    name: str,
    *,
    param_names: Sequence[str] | None = None,
    source: str | None = None,
    param_types: Sequence[Type] | None = None,
) -> Func:
    """Lower a ``ClosedJaxpr`` into a :class:`Func`."""
    if _DEFINITIONS.get() is None:
        with one_module():
            return lower_closed_jaxpr(
                closed, name, param_names=param_names, source=source, param_types=param_types
            )
    jaxpr = closed.jaxpr
    ctx = LoweringCtx(name, source)
    env: dict[Any, Expr] = {}

    for i, (cv, cval) in enumerate(zip(jaxpr.constvars, closed.consts)):
        arr = np.asarray(cval)
        env[cv] = Const(f"{name}_c{i}", arr, type_of(cv.aval))

    params: list[Var] = []
    for i, iv in enumerate(jaxpr.invars):
        raw = (
            param_names[i]
            if param_names is not None and i < len(param_names) and param_names[i]
            else f"x{i}"
        )
        pname = _lean_name(raw)
        while pname in ctx.taken:
            pname = f"{pname}_{i}"
        # A sub-function's parameters take the types its caller's arguments were lowered at,
        # unit axes dropped or not; a kernel's take the declared shapes.
        ty = param_types[i] if param_types is not None else type_of(iv.aval)
        v = Var(pname, ty)
        params.append(v)
        env[iv] = v
        ctx.taken.add(v.name)

    read = _lower_eqns(ctx, jaxpr, env, name, source)

    results = [read(o) for o in jaxpr.outvars]
    result: Expr = (
        results[0] if len(results) == 1 else Tup(tuple(results), tuple_type(results))
    )
    dim_vars = sorted(set().union(*[p.ty.vars() for p in params]) if params else set())
    idioms = list(ctx.idioms)
    for f in ctx.subfuncs:
        for note in f.idioms:
            if note not in idioms:
                idioms.append(note)
    # Deduplicate sub-functions while keeping callee-first order.
    seen, subs = set(), []
    for f in ctx.subfuncs:
        if f.name not in seen:
            seen.add(f.name)
            subs.append(f)
    return Func(
        name=_lean_name(name),
        params=tuple(params),
        body=tuple(ctx.bindings),
        result=result,
        dim_vars=tuple(dim_vars),
        source=source,
        subfuncs=tuple(subs),
        idioms=tuple(idioms),
    )

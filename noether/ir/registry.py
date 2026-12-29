"""The primitive registry: one row per operation, three semantics per row.

Each :class:`OpDef` gives an operation's

* **shape rule** -- used to type the IR,
* **NumPy implementation** -- the reference interpreter, differentially tested
  against JAX (:mod:`noether.validate`),
* **Lean rendering** -- the term emitted into the proof obligation.

Keeping all three adjacent is deliberate: this table *is* Noether's trusted
computing base.  If a row is wrong, Noether proves a true theorem about the
wrong program.  Nothing else in the library gets to define semantics.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import math

import numpy as np

from ..errors import ShapeError, UnsupportedPrimitive
from .core import BOOL, REAL, Type
from .shapes import Dim, dim_add, dim_sub, dim_to_lean as _dim_lean, eval_dim

ShapeRule = Callable[[Sequence[Type], Mapping[str, Any]], Type]
Impl = Callable[..., Any]
LeanRule = Callable[[Sequence[str], Mapping[str, Any]], str]


@dataclass(frozen=True)
class Guard:
    """A side condition that makes an operation total.

    Lean's ``ℝ`` is total (``x / 0 = 0``, ``Real.sqrt (-1) = 0``), which does
    not model JAX.  Rather than silently adopting Lean's junk values we surface
    the condition; :mod:`noether.lean.theorem` turns it into a hypothesis on the
    generated theorem and records it in the trust ledger.
    """

    kind: str  # "nonzero" | "nonneg" | "pos"
    argno: int

    def lean_pred(self, term: str, rank: int) -> str:
        pred = {"nonzero": "≠ 0", "nonneg": "≥ 0", "pos": "> 0"}[self.kind]
        if rank == 0:
            return f"{term} {pred}"
        return f"∀ i, {term} i {pred}"

    def describe(self, opname: str) -> str:
        what = {
            "nonzero": "denominator is nonzero",
            "nonneg": "argument is non-negative",
            "pos": "argument is positive",
        }[self.kind]
        return f"{opname}: {what}"


@dataclass(frozen=True)
class OpDef:
    name: str
    kind: str  # "elementwise" | "reduce" | "structural" | "logical" | "contract"
    shape_rule: ShapeRule
    impl: Impl
    lean: LeanRule
    guards: tuple[Guard, ...] = ()
    note: str = ""


_REGISTRY: dict[str, OpDef] = {}


def register(op: OpDef) -> OpDef:
    if op.name in _REGISTRY:
        raise ValueError(f"operation {op.name!r} already registered")
    _REGISTRY[op.name] = op
    return op


def lookup(name: str) -> OpDef:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise UnsupportedPrimitive(name) from None


def is_registered(name: str) -> bool:
    return name in _REGISTRY


def all_ops() -> dict[str, OpDef]:
    return dict(_REGISTRY)


# --------------------------------------------------------------------------
# Shape rules
# --------------------------------------------------------------------------


def _same_shape(tys: Sequence[Type], params) -> Type:
    shapes = {t.shape for t in tys}
    if len(shapes) != 1:
        raise ShapeError(
            f"elementwise operation needs matching shapes, got {[str(t) for t in tys]}"
        )
    return Type(REAL, tys[0].shape)


def _same_shape_bool(tys: Sequence[Type], params) -> Type:
    return Type(BOOL, _same_shape(tys, params).shape)


def _unary(tys, params) -> Type:
    return Type(tys[0].dtype, tys[0].shape)


def _to_scalar(tys, params) -> Type:
    return Type(tys[0].dtype, ())


def _same_as_first(tys, params) -> Type:
    return tys[0]


# --------------------------------------------------------------------------
# Elementwise
# --------------------------------------------------------------------------


def _elementwise_binary(
    name: str,
    np_fn: Impl,
    lean_infix: str | None = None,
    lean_fn: str | None = None,
    guards=(),
) -> OpDef:
    if lean_infix is not None:

        def lean(args, params, _op=lean_infix):
            return f"({args[0]} {_op} {args[1]})"
    else:

        def lean(args, params, _fn=lean_fn):
            if params.get("_scalar"):
                return f"({_fn} {args[0]} {args[1]})"
            return f"(Tensor.map₂ {_fn} {args[0]} {args[1]})"

    return register(OpDef(name, "elementwise", _same_shape, np_fn, lean, tuple(guards)))


def _elementwise_unary(name: str, np_fn: Impl, lean_body: str) -> OpDef:
    """``lean_body`` is a Lean function ``ℝ → ℝ`` applied pointwise."""

    def lean(args, params, _b=lean_body):
        if params.get("_scalar"):
            return f"({_b} {args[0]})"
        return f"(Tensor.map {_b} {args[0]})"

    return register(OpDef(name, "elementwise", _unary, np_fn, lean))


_elementwise_binary("add", np.add, "+")
_elementwise_binary("sub", np.subtract, "-")
_elementwise_binary("mul", np.multiply, "*")
_elementwise_binary("div", np.divide, "/", guards=[Guard("nonzero", 1)])
_elementwise_binary("max", np.maximum, lean_fn="max")
_elementwise_binary("min", np.minimum, lean_fn="min")
# Mathlib's `Real.rpow` is finite where JAX's `pow` is not: a negative base with a fractional
# exponent (JAX: NaN) and a zero base with a negative one (JAX: inf). Over a positive base the
# two agree, so that is the side condition. Integer exponents lower to `integer_pow` instead.
_elementwise_binary("pow", np.power, lean_fn="(· ^ ·)", guards=[Guard("pos", 0)])

_elementwise_unary("neg", np.negative, "(fun x => -x)")
_elementwise_unary("abs", np.abs, "abs")
_elementwise_unary("exp", np.exp, "Real.exp")
# exp(x) - 1 without the cancellation; over the reals the two are the same function.
_elementwise_unary("expm1", np.expm1, "(fun x => Real.exp x - 1)")
_elementwise_unary("log", np.log, "Real.log")
_elementwise_unary("sqrt", np.sqrt, "Real.sqrt")
_elementwise_unary("sin", np.sin, "Real.sin")
_elementwise_unary("cos", np.cos, "Real.cos")
_elementwise_unary("tanh", np.tanh, "Real.tanh")
# `jax.nn.sigmoid`; a named function so its bounds (`sigmoid_pos`, `sigmoid_lt_one`) apply.
_elementwise_unary("logistic", lambda x: 1.0 / (1.0 + np.exp(-x)), "Noether.sigmoid")
_elementwise_unary("sign", np.sign, "Real.sign")

# ``log``/``sqrt`` are total in Lean with junk values off-domain; record the
# domain condition so the ledger can report it.
_REGISTRY["log"] = OpDef(
    "log",
    "elementwise",
    _unary,
    np.log,
    _REGISTRY["log"].lean,
    (Guard("pos", 0),),
)
_REGISTRY["sqrt"] = OpDef(
    "sqrt",
    "elementwise",
    _unary,
    np.sqrt,
    _REGISTRY["sqrt"].lean,
    (Guard("nonneg", 0),),
)


def _integer_pow_impl(x, *, y):
    return np.power(x, y)


def _integer_pow_lean(args, params) -> str:
    # `ring` and `positivity` handle ℕ exponents far better than ℤ ones, and a
    # non-negative literal exponent is overwhelmingly the common case.
    y = int(params["y"])
    exp = f"({y} : ℕ)" if y >= 0 else f"({y} : ℤ)"
    if params.get("_scalar"):
        return f"({args[0]} ^ {exp})"
    return f"(Tensor.map (fun x => x ^ {exp}) {args[0]})"


register(
    OpDef(
        "integer_pow",
        "elementwise",
        _unary,
        _integer_pow_impl,
        _integer_pow_lean,
    )
)


# --------------------------------------------------------------------------
# Comparison and selection
# --------------------------------------------------------------------------

def _comparison(op: str):
    def lean(args, params):
        if params.get("_scalar"):
            return f"(decide ({args[0]} {op} {args[1]}))"
        if BOOL in params.get("_arg_dtypes", ()):
            # Two masks: `Tensor.cmp₂` compares reals. Only `=` and `≠` order booleans here.
            if op not in ("=", "≠"):
                raise UnsupportedPrimitive(
                    f"comparison {op} of boolean masks",
                    hint="masks are compared with == and != only",
                )
            return f"(Tensor.{'meq' if op == '=' else 'mne'} {args[0]} {args[1]})"
        return f"(Tensor.cmp₂ (· {op} ·) {args[0]} {args[1]})"

    return lean


for _cmp, _np, _lean in [
    ("lt", np.less, "<"),
    ("le", np.less_equal, "≤"),
    ("gt", np.greater, ">"),
    ("ge", np.greater_equal, "≥"),
    ("eq", np.equal, "="),
    ("ne", np.not_equal, "≠"),
]:
    register(OpDef(_cmp, "logical", _same_shape_bool, _np, _comparison(_lean)))


def _connective(bool_op: str, tensor_fn: str):
    def lean(args, params):
        if params.get("_scalar"):
            return f"({args[0]} {bool_op} {args[1]})"
        return f"(Tensor.{tensor_fn} {args[0]} {args[1]})"

    return lean


register(OpDef("and", "logical", _same_shape_bool, np.logical_and, _connective("&&", "mand")))
register(OpDef("or", "logical", _same_shape_bool, np.logical_or, _connective("||", "mor")))
register(
    OpDef(
        "is_finite",
        "logical",
        _same_shape_bool,
        np.isfinite,
        lambda args, params: "true" if params.get("_scalar") else f"(Tensor.allTrue {args[0]})",
        note="every real is finite: in the ℝ model `jnp.isfinite` is constantly true",
    )
)


def _select_impl(pred, on_false, on_true):
    return np.where(pred, on_true, on_false)


def _select_shape(tys, params) -> Type:
    return Type(REAL, tys[1].shape)


register(
    OpDef(
        "select",
        "logical",
        _select_shape,
        _select_impl,
        lambda args, params: (
            f"(if {args[0]} then {args[2]} else {args[1]})"
            if params.get("_scalar")
            else f"(Tensor.select {args[0]} {args[2]} {args[1]})"
        ),
        note="JAX's select_n orders branches false-first; Lean's Tensor.select is "
        "true-first, so the emitter swaps them.",
    )
)


# --------------------------------------------------------------------------
# Structural
# --------------------------------------------------------------------------


def _replicate_shape(tys, params) -> Type:
    return Type(tys[0].dtype, tuple(params["shape"]))


def _replicate_impl(x, *, shape, explicit=False):
    return np.broadcast_to(np.asarray(x), shape).copy()


register(
    OpDef(
        "replicate",
        "structural",
        _replicate_shape,
        _replicate_impl,
        lambda args, params: (
            f"(Tensor.replicateMask {args[0]})"
            if params.get("_arg_dtypes", (None,))[0] == BOOL
            else f"(Tensor.replicate {args[0]} : Tensor {list(params['shape'])})"
            if params.get("explicit")
            else f"(Tensor.replicate {args[0]})"
        ),
        note="broadcast of a scalar to a full shape; the shape is recovered from "
        "the Lean expected type",
    )
)


def _vector_broadcast_shape(tys, params) -> Type:
    (t,) = tys
    shape = tuple(params["shape"])
    along = 1 if params["along"] == "rows" else 0
    if t.rank != 1 or len(shape) != 2 or t.shape[0] != shape[along]:
        raise ShapeError(f"cannot broadcast {t} to {shape} as {params['along']}")
    return Type(t.dtype, shape)


for _name, _np_fn in (
    ("rows", lambda x, *, shape, along: np.broadcast_to(x, shape)),
    ("cols", lambda x, *, shape, along: np.broadcast_to(np.asarray(x)[:, None], shape)),
):
    register(
        OpDef(
            _name,
            "structural",
            _vector_broadcast_shape,
            _np_fn,
            (lambda n: lambda args, params: f"(Tensor.{n} {args[0]})")(_name),
            note="a vector broadcast against a matrix: every row (or every column) is the vector",
        )
    )


def _roll_shape(tys, params) -> Type:
    return tys[0]


def _roll_impl(x, *, shift, axis=0, rank=1):
    return np.roll(x, shift, axis=axis)


def _roll_lean(args, params) -> str:
    """`Tensor.roll` on a vector, `Tensor.roll0`..`roll3` on axes 0..3, `Tensor.rollAxis` on any axis."""
    if params.get("rank", 1) == 1:
        return f"(Tensor.roll {args[0]} ({params['shift']} : ℤ))"
    axis = params["axis"]
    if axis < 4:
        return f"(Tensor.roll{axis} {args[0]} ({params['shift']} : ℤ))"
    return f"(Tensor.rollAxis ⟨{axis}, by simp⟩ {args[0]} ({params['shift']} : ℤ))"


register(
    OpDef(
        "roll",
        "structural",
        _roll_shape,
        _roll_impl,
        _roll_lean,
        note="cyclic shift; Tensor.sum_roll is what makes flux telescoping provable",
    )
)


def _rev_impl(x, *, axis=0, rank=1):
    return np.flip(x, axis=axis)


def _rev_lean(args, params) -> str:
    """`Tensor.rev` on a vector, `Tensor.rev0` along the first axis of a grid."""
    return f"(Tensor.rev{'' if params.get('rank', 1) == 1 else '0'} {args[0]})"


register(
    OpDef(
        "rev",
        "structural",
        _roll_shape,
        _rev_impl,
        _rev_lean,
        note="reflection, `jnp.flip`; Tensor.rev_roll turns a shift by k into one by -k",
    )
)


def _transpose_shape(tys, params) -> Type:
    perm = params["permutation"]
    sh = tys[0].shape
    return Type(tys[0].dtype, tuple(sh[p] for p in perm))


register(
    OpDef(
        "transpose",
        "structural",
        _transpose_shape,
        lambda x, *, permutation: np.transpose(x, permutation),
        lambda args, params: f"(Tensor.transpose {args[0]})",
    )
)


def _concat_shape(tys, params) -> Type:
    dim = params["dimension"]
    rank = tys[0].rank
    if any(t.rank != rank for t in tys) or rank == 0:
        raise ShapeError("concatenate needs arrays of one rank")
    if dim not in (0, 1) or dim >= rank:
        raise ShapeError(
            f"concatenate along axis {dim} of rank-{rank} arrays is not modelled; "
            "axes 0 and 1 are"
        )
    rest = tys[0].shape[:dim] + tys[0].shape[dim + 1 :]
    if any(t.shape[:dim] + t.shape[dim + 1 :] != rest for t in tys):
        raise ShapeError(f"concatenate of {[str(t) for t in tys]}: the other axes differ")
    total: Dim = tys[0].shape[dim]
    for t in tys[1:]:
        total = dim_add(total, t.shape[dim])
    return Type(tys[0].dtype, tys[0].shape[:dim] + (total,) + tys[0].shape[dim + 1 :])


def _concat_lean(args, params) -> str:
    """`a ++ᵗ b` of vectors; `Tensor.append0` / `append1` along an axis of a grid, nested left
    as `++ᵗ` is, so the sizes add up in the order the shape rule adds them."""
    if params.get("_rank", 1) == 1:
        return "(" + " ++ᵗ ".join(args) + ")"
    fn = f"Tensor.append{params['dimension']}"
    out = args[0]
    for a in args[1:]:
        out = f"({fn} {out} {a})"
    return out


register(
    OpDef(
        "concatenate",
        "structural",
        _concat_shape,
        lambda *xs, dimension: np.concatenate(xs, axis=dimension),
        _concat_lean,
        note="vectors end to end; along axis 0 or 1 of a grid (a rank-2 periodic extension)",
    )
)


def _render_slice(args, params) -> str:
    starts, limits = params["start"], params["limit"]
    rank = len(starts)
    if rank == 1:
        lo, hi = starts[0], limits[0]
        m = _dim_lean(params["size"] if "size" in params else dim_sub(hi, lo))
        return f"(Tensor.slice {args[0]} {_dim_lean(lo)} (m := {m}))"
    # Find the single axis that is actually sliced (start != 0 or limit != full dim).
    axis = params.get("axis")
    if axis is None:
        raise ShapeError(f"multi-axis slice on rank-{rank} array is not supported")
    lo, hi = starts[axis], limits[axis]
    size = _dim_lean(params["size"] if "size" in params else dim_sub(hi, lo))
    if axis == 0:
        return f"(Tensor.slice0 {args[0]} {_dim_lean(lo)} (m := {size}))"
    if axis == 1:
        return f"(Tensor.slice1 {args[0]} {_dim_lean(lo)} (p := {size}))"
    raise ShapeError(f"slice along axis {axis} of a rank-{rank} array is not supported")


def _slice_shape(tys, params) -> Type:
    start, limit, stride = params["start"], params["limit"], params["stride"]
    if any(s != 1 for s in stride):
        raise ShapeError("strided slices are not supported")
    dims = tuple(dim_sub(hi, lo) for lo, hi in zip(start, limit))
    return Type(tys[0].dtype, dims)


register(
    OpDef(
        "slice",
        "structural",
        _slice_shape,
        lambda x, *, start, limit, stride, axis=None, size=None: x[
            tuple(slice(a, b, c) for a, b, c in zip(start, limit, stride))
        ],
        lambda args, params: _render_slice(args, params),
    )
)


def _get_shape(tys, params) -> Type:
    if tys[0].rank != 1:
        raise ShapeError("get reads one entry of a rank-1 array")
    return Type(tys[0].dtype, ())


register(
    OpDef(
        "get",
        "structural",
        _get_shape,
        lambda x, *, index: np.asarray(x)[index],
        lambda args, params: f"(Tensor.get {args[0]} {params['index']})",
    )
)

register(
    OpDef(
        "last",
        "structural",
        _get_shape,
        lambda x: np.asarray(x)[-1],
        lambda args, params: f"(Tensor.last {args[0]})",
        note="last entry of a non-empty 1D vector, t[-1]",
    )
)


def _drop_unit_shape(tys, params) -> Type:
    (t,) = tys
    axis = params["axis"]
    if axis not in (0, 1) or t.rank < 2 or t.shape[axis] != 1:
        raise ShapeError(f"drop_unit needs a size-1 axis 0 or 1 of a rank >= 2 tensor, got {t}")
    return Type(t.dtype, t.shape[:axis] + t.shape[axis + 1 :])


register(
    OpDef(
        "drop_unit",
        "structural",
        _drop_unit_shape,
        lambda x, *, axis: np.take(np.asarray(x), 0, axis=axis),
        lambda args, params: (
            f"(Tensor.row {args[0]} 0)" if params["axis"] == 0 else f"(Tensor.face1 {args[0]} 0)"
        ),
        note="drop a size-1 axis 0 or 1 of a parameter: `x[0]` or `x[:, 0]`",
    )
)


def _take_shape(tys, params) -> Type:
    """`x[k]` (axis 0) or `x[:, k]` (axis 1) of a rank >= 2 tensor, for a constant `k`."""
    (t,) = tys
    axis, k = int(params["axis"]), int(params["index"])
    if axis not in (0, 1) or t.rank < 2:
        raise ShapeError(f"take needs axis 0 or 1 of a rank >= 2 tensor, got axis {axis} of {t}")
    if not _index_in_range(k, t.shape[axis]):
        raise ShapeError(f"index {k} is not below the size {t.shape[axis]} of axis {axis} of {t}")
    return Type(t.dtype, t.shape[:axis] + t.shape[axis + 1 :])


def _index_in_range(k: int, dim: Dim) -> bool:
    """Whether `k < dim` at every size: for a fixed size, compared; for a symbolic one, at its
    smallest value, every name 0 (sums and products of names only grow), as Lean's `omega`
    will have to show it for every natural number."""
    if isinstance(dim, int):
        return 0 <= k < dim
    from .shapes import DimOp, DimVar

    def ok(d) -> bool:
        return isinstance(d, (int, DimVar)) or (
            isinstance(d, DimOp) and d.op in ("+", "*") and ok(d.lhs) and ok(d.rhs)
        )

    return ok(dim) and 0 <= k < eval_dim(dim, {v: 0 for v in dim.vars()})


register(
    OpDef(
        "take",
        "structural",
        _take_shape,
        lambda x, *, axis, index: np.take(np.asarray(x), index, axis=axis),
        lambda args, params: (
            f"(Tensor.row {args[0]} ⟨{params['index']}, by omega⟩)"
            if params["axis"] == 0
            else f"(Tensor.face1 {args[0]} ⟨{params['index']}, by omega⟩)"
        ),
        note="one row `x[k]` or column `x[:, k]` at a constant k: the variables of a state "
        "stacked on its leading axis, `U = (rho, m, E)`",
    )
)


def _squeeze_shape(tys, params) -> Type:
    axes = set(params["dimensions"])
    sh = tuple(d for i, d in enumerate(tys[0].shape) if i not in axes)
    return Type(tys[0].dtype, sh)


register(
    OpDef(
        "squeeze",
        "structural",
        _squeeze_shape,
        lambda x, *, dimensions: np.squeeze(x, axis=tuple(dimensions)),
        lambda args, params: f"(Tensor.squeeze {args[0]})",
    )
)


def _sum0_shape(tys, params) -> Type:
    (t,) = tys
    if t.rank < 2:
        raise ShapeError(f"sum0 requires rank >= 2, got {t}")
    return Type(t.dtype, t.shape[1:])


register(
    OpDef(
        "sum0",
        "reduce",
        _sum0_shape,
        lambda x: np.sum(x, axis=0),
        lambda args, params: f"(Tensor.sum0 {args[0]})",
        note="leading-axis sum: reduces (n, ...) to (...), with (t.sum0).sum = t.sum",
    )
)


def _sum_axis_shape(tys, params) -> Type:
    (t,) = tys
    ax = int(params["axis"])
    if not (0 <= ax < t.rank) or t.rank < 2:
        raise ShapeError(f"sum_axis[{ax}] invalid for {t}")
    return Type(t.dtype, t.shape[:ax] + t.shape[ax + 1 :])


def _sum_axis_lean(args, params) -> str:
    """`shape`, the operand's, is there when Lean could not tell it from the operand."""
    s = ""
    if params.get("shape") is not None:
        s = f"(s := [{', '.join(_dim_lean(d) for d in params['shape'])}]) "
    return f"(Tensor.sumAxis {s}⟨{params['axis']}, by simp⟩ {args[0]})"


register(
    OpDef(
        "sum_axis",
        "reduce",
        _sum_axis_shape,
        lambda x, *, axis, shape=None: np.sum(x, axis=axis),
        _sum_axis_lean,
        note="axis-polymorphic sum along any axis a, with (t.sumAxis a).sum = t.sum",
    )
)


def _broadcast_axis_shape(tys, params) -> Type:
    (t,) = tys
    ax = int(params["axis"])
    size = params["size"]
    sh = list(t.shape)
    sh.insert(ax, size)
    return Type(t.dtype, tuple(sh))


def _broadcast_axis_impl(x, *, axis, size):
    arr = np.expand_dims(np.asarray(x), axis=axis)
    sh = list(arr.shape)
    sh[axis] = int(size)
    return np.broadcast_to(arr, sh).copy()


register(
    OpDef(
        "broadcast_axis",
        "structural",
        _broadcast_axis_shape,
        _broadcast_axis_impl,
        lambda args, params: f"(Tensor.broadcastAxis {params['axis']} {_dim_lean(params['size'])} {args[0]})",
        note="insert a broadcast axis of length size at position axis",
    )
)


def _batched_matmul_shape(tys, params) -> Type:
    a, b = tys
    if a.rank != 3 or b.rank != 3 or a.shape[0] != b.shape[0] or a.shape[2] != b.shape[1]:
        raise ShapeError(f"batched_matmul shape mismatch: {a} @ {b}")
    return Type(REAL, (a.shape[0], a.shape[1], b.shape[2]))


def _batched_matvec_shape(tys, params) -> Type:
    a, v = tys
    if a.rank != 3 or v.rank != 2 or a.shape[0] != v.shape[0] or a.shape[2] != v.shape[1]:
        raise ShapeError(f"batched_matvec shape mismatch: {a} @ {v}")
    return Type(REAL, (a.shape[0], a.shape[1]))


def _batched_dot_shape(tys, params) -> Type:
    a, b = tys
    if a.rank != 2 or b.rank != 2 or a.shape != b.shape:
        raise ShapeError(f"batched_dot shape mismatch: {a} · {b}")
    return Type(REAL, (a.shape[0],))


register(
    OpDef(
        "batched_matmul",
        "contract",
        _batched_matmul_shape,
        lambda a, b: np.matmul(a, b),
        lambda args, params: f"(Tensor.batchedMatmul {args[0]} {args[1]})",
        note="leading-axis batched matrix-matrix product via Tensor.vmap0₂",
    )
)
register(
    OpDef(
        "batched_matvec",
        "contract",
        _batched_matvec_shape,
        lambda a, v: np.einsum("bij,bj->bi", a, v),
        lambda args, params: f"(Tensor.batchedMatvec {args[0]} {args[1]})",
        note="leading-axis batched matrix-vector product via Tensor.vmap0₂",
    )
)
register(
    OpDef(
        "batched_dot",
        "contract",
        _batched_dot_shape,
        lambda a, b: np.sum(a * b, axis=-1),
        lambda args, params: f"(Tensor.batchedDot {args[0]} {args[1]})",
        note="leading-axis batched inner product",
    )
)


register(
    OpDef(
        "identity",
        "structural",
        _same_as_first,
        lambda x: x,
        lambda args, params: args[0],
    )
)


def _of_int_shape(tys, params) -> Type:
    return Type(REAL, tys[0].shape)


register(
    OpDef(
        "of_int",
        "structural",
        _of_int_shape,
        lambda x: np.asarray(x, np.float64),
        # Integers are modelled as reals, so a scalar cast is the identity; a tensor's goes through
        # `Tensor.ofInt`, which is the identity too but keeps the cast visible.
        lambda args, params: args[0] if params.get("_scalar") else f"(Tensor.ofInt {args[0]})",
    )
)


register(
    OpDef(
        "of_bool",
        "structural",
        _of_int_shape,
        lambda x: np.asarray(x, np.float64),
        lambda args, params: (
            f"(if {args[0]} then (1 : ℝ) else 0)"
            if params.get("_scalar")
            else f"(Tensor.ofMask {args[0]})"
        ),
    )
)


def _diff_shape(tys, params) -> Type:
    if tys[0].rank != 1:
        raise ShapeError("diff is supported for rank-1 arrays only")
    return Type(tys[0].dtype, (dim_sub(tys[0].shape[0], 1),))


register(
    OpDef(
        "diff",
        "structural",
        _diff_shape,
        lambda x: np.diff(x),
        lambda args, params: f"(Tensor.diff {args[0]})",
    )
)


# --------------------------------------------------------------------------
# Reductions
# --------------------------------------------------------------------------


def _reduce_impl(np_fn):
    def impl(x, *, axes):
        return np_fn(x, axis=tuple(axes))

    return impl


for _name, _np_fn, _lean_fn in [
    ("sum", np.sum, "Tensor.sum"),
    ("prod", np.prod, "Tensor.prod"),
    ("maximum", np.max, "Tensor.maximum"),
    ("minimum", np.min, "Tensor.minimum"),
]:
    register(
        OpDef(
            _name,
            "reduce",
            _to_scalar,
            _reduce_impl(_np_fn),
            (lambda fn: lambda args, params: f"({fn} {args[0]})")(_lean_fn),
            note="full reduction to a scalar; partial reductions are rejected at "
            "lowering time",
        )
    )


# --------------------------------------------------------------------------
# Contraction
# --------------------------------------------------------------------------


register(
    OpDef(
        "mean",
        "reduce",
        _to_scalar,
        lambda x: np.mean(x),
        lambda args, params: f"(Tensor.mean {args[0]})",
        note="mean is kept primitive so that `n ≠ 0` does not leak into every "
        "theorem as a division side condition",
    )
)


def _matvec_shape(tys, params) -> Type:
    (m, n), (n2,) = tys[0].shape, tys[1].shape
    if n != n2:
        raise ShapeError(f"matvec dimension mismatch: {tys[0]} @ {tys[1]}")
    return Type(REAL, (m,))


register(
    OpDef(
        "matvec",
        "contract",
        _matvec_shape,
        lambda a, v: a @ v,
        lambda args, params: f"(Tensor.matvec {args[0]} {args[1]})",
    )
)


def _matmul_shape(tys, params) -> Type:
    (m, k), (k2, n) = tys[0].shape, tys[1].shape
    if k != k2:
        raise ShapeError(f"matmul dimension mismatch: {tys[0]} @ {tys[1]}")
    return Type(REAL, (m, n))


register(
    OpDef(
        "matmul",
        "contract",
        _matmul_shape,
        lambda a, b: a @ b,
        lambda args, params: f"(Tensor.matmul {args[0]} {args[1]})",
    )
)


def _dot_shape(tys, params) -> Type:
    return Type(REAL, ())


register(
    OpDef(
        "dot",
        "contract",
        _dot_shape,
        lambda a, b: np.dot(a, b),
        lambda args, params: f"(Tensor.dot {args[0]} {args[1]})",
    )
)


register(
    OpDef(
        "dim_value",
        "structural",
        lambda tys, params: Type(REAL, ()),
        lambda *, dim: np.float64(dim),
        # A size is a natural number; as a value in the program it is that number as a real.
        lambda args, params: f"(({_dim_lean(params['dim'])} : ℕ) : ℝ)",
        note="a symbolic size used as a number (`x.shape[0]`, the n `jnp.mean` divides by)",
    )
)


# --------------------------------------------------------------------------
# Finite-volume and particle-mesh idioms: ghost cells, reshapes, indices, masks
# --------------------------------------------------------------------------


def _cast_shape(tys, params) -> Type:
    (t,) = tys
    axis, size = int(params["axis"]), params["size"]
    if axis not in (0, 1) or t.rank <= axis:
        raise ShapeError(f"cast needs axis 0 or 1 of {t}")
    return Type(t.dtype, t.shape[:axis] + (size,) + t.shape[axis + 1 :])


register(
    OpDef(
        "cast",
        "structural",
        _cast_shape,
        lambda x, *, axis, size: np.asarray(x),
        lambda args, params: (
            f"(Tensor.cast0 {args[0]} (m := {_dim_lean(params['size'])}))"
            if params["axis"] == 0
            else f"(Tensor.cast1 {args[0]} (p := {_dim_lean(params['size'])}))"
        ),
        note="the same entries, one size written another way (`1 + n` as `n + 1`), the "
        "equality proved by omega",
    )
)


def _pad_shape(tys, params) -> Type:
    t = tys[0]
    axis = int(params["axis"])
    if axis not in (0, 1) or t.rank <= axis:
        raise ShapeError(f"pad along axis {axis} of {t} is not modelled")
    if len(tys) > 1 and tys[1].rank != 0:
        raise ShapeError("the padding value must be a scalar")
    return Type(t.dtype, t.shape[:axis] + (params["size"],) + t.shape[axis + 1 :])


def _pad_impl(x, *rest, axis, lo, hi, size, wrap=False):
    width = [(0, 0)] * np.ndim(x)
    width[axis] = (lo, hi)
    if wrap:
        return np.pad(np.asarray(x), width, mode="wrap")
    return np.pad(np.asarray(x), width, constant_values=np.asarray(rest[0]).item())


def _pad_lean(args, params) -> str:
    axis, lo, hi = params["axis"], params["lo"], params["hi"]
    size = _dim_lean(params["size"])
    named = "m" if axis == 0 else "p"
    if params.get("wrap"):
        return f"(Tensor.padWrap{axis} {args[0]} {lo} {hi} ({named} := {size}))"
    return f"(Tensor.pad{axis} {args[0]} {lo} {hi} {args[1]} ({named} := {size}))"


register(
    OpDef(
        "pad",
        "structural",
        _pad_shape,
        _pad_impl,
        _pad_lean,
        note="`jnp.pad` along axis 0 or 1: `lo` entries before and `hi` after, a constant or "
        "(`wrap`) the entries from the other end -- the ghost cells of a grid",
    )
)


def _reshape2_shape(tys, params) -> Type:
    return Type(tys[0].dtype, tuple(params["shape"]))


register(
    OpDef(
        "unflatten",
        "structural",
        _reshape2_shape,
        lambda x, *, shape: np.reshape(np.asarray(x), shape),
        lambda args, params: (
            f"(Tensor.unflatten {args[0]} (a := {_dim_lean(params['shape'][0])}) "
            f"(b := {_dim_lean(params['shape'][1])}))"
        ),
        note="a vector of a*b entries as an [a, b] matrix, row-major",
    )
)
register(
    OpDef(
        "flatten",
        "structural",
        _reshape2_shape,
        lambda x, *, shape: np.reshape(np.asarray(x), shape),
        lambda args, params: f"(Tensor.flatten {args[0]} (m := {_dim_lean(params['shape'][0])}))",
        note="an [a, b] matrix as a vector of a*b entries, row by row",
    )
)

register(
    OpDef(
        "iota",
        "structural",
        lambda tys, params: Type(REAL, tuple(params["shape"])),
        lambda *, shape: np.broadcast_to(
            np.arange(int(shape[0])).reshape((-1,) + (1,) * (len(shape) - 1)), shape
        ).astype(np.float64),
        lambda args, params: (
            f"(Tensor.iota : Tensor [{', '.join(_dim_lean(d) for d in params['shape'])}])"
        ),
        note="`jnp.arange(n)`: each entry its index along the leading axis, an integer "
        "modelled as a real",
    )
)

register(
    OpDef(
        "window",
        "logical",
        lambda tys, params: Type(BOOL, tuple(params["shape"])),
        lambda *, shape, lo, k: np.broadcast_to(
            ((np.arange(int(shape[0])) >= lo) & (np.arange(int(shape[0])) < lo + int(k))).reshape(
                (-1,) + (1,) * (len(shape) - 1)
            ),
            shape,
        ),
        lambda args, params: (
            f"(Tensor.window {params['lo']} {_dim_lean(params['k'])} : "
            f"Mask [{', '.join(_dim_lean(d) for d in params['shape'])}])"
        ),
        note="the entries lo <= i < lo + k of the leading axis: where `x.at[lo:lo + k]` writes",
    )
)


def _fmod(x, y):
    """C's `fmod`, `x - y·trunc(x / y)`: on floats NumPy's own, and on the exact rationals
    `noether validate` checks the Lean definitions with, the same formula term by term."""
    x, y = np.asarray(x), np.asarray(y)
    if x.dtype != object and y.dtype != object:
        return np.fmod(x, y)
    q = np.vectorize(lambda a, b: math.trunc(a / b), otypes=[object])(x, y)
    return x - y * q


_elementwise_binary(
    "rem",
    _fmod,
    lean_fn="Noether.fmod",
    guards=[Guard("nonzero", 1)],
)
_elementwise_unary("floor", np.floor, "Noether.floorR")
_elementwise_unary("ceil", np.ceil, "Noether.ceilR")

register(
    OpDef(
        "not",
        "logical",
        lambda tys, params: Type(BOOL, tys[0].shape),
        np.logical_not,
        lambda args, params: f"(!{args[0]})" if params.get("_scalar") else f"(Tensor.mnot {args[0]})",
    )
)

for _name, _np_fn, _lean_fn in [
    ("all", np.all, "Tensor.allOf"),
    ("any", np.any, "Tensor.anyOf"),
]:
    register(
        OpDef(
            _name,
            "reduce",
            lambda tys, params: Type(BOOL, ()),
            (lambda f: lambda x: bool(f(x)))(_np_fn),
            (lambda fn: lambda args, params: f"({fn} {args[0]})")(_lean_fn),
            note="`jnp.all` / `jnp.any` of a mask, to one Bool",
        )
    )

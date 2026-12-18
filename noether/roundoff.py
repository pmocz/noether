"""Evaluate a kernel's proved error bound at actual inputs.

``ErrorBound()`` proves ``|k_fl(x)[i] - k(x)[i]| <= k_fl_err(x)[i]`` for every format and every
input. ``error_bound(k)`` computes both sides you can know at run time: the float result
``k_fl(x)``, rounding every operation to the format as the theorem does, and the radius
``k_fl_err(x)``, by the same rules as the Lean definition (``Noether/Float/Error.lean``)::

    value, radius = noether.error_bound(kernel, fmt="float32")(u, c)

The exact result ``k(x)`` then lies within ``radius`` of ``value``, entry by entry.

The radius is computed in float64, so it carries a relative error of about ``1e-16`` of its own;
the theorem is about its exact value. The float run rounds each operation's float64 result to
the format, which is the correctly rounded result for ``+``, ``-``, ``*``, ``/`` and ``sqrt`` in
binary32, binary16 and bfloat16 (float64 has more than twice their precision, so rounding twice
gives the same float), and is float64 arithmetic itself for binary64.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np

from .errors import NoetherError
from .ir.core import Expr, Func, Lit, Prim, Tup, Var
from .ir.interp import _concretise
from .ir.registry import lookup
from .lean.emit import _rounds
from .lean.error_bound import ErrorBoundUnsupported, _Gen, flatten

#: Unit roundoff ``u`` and half the least subnormal ``eta`` of each format, as in
#: ``NoetherFloat``.
FORMATS: dict[str, tuple[float, float]] = {
    "float64": (2.0**-53, 2.0**-1075),
    "float32": (2.0**-24, 2.0**-150),
    "float16": (2.0**-11, 2.0**-25),
    "bfloat16": (2.0**-8, 2.0**-134),
}


def _dtype(fmt: str):
    if fmt == "bfloat16":
        import ml_dtypes

        return np.dtype(ml_dtypes.bfloat16)
    return np.dtype(fmt)


_CMP_OPS = frozenset({"gt", "ge", "lt", "le", "eq", "ne"})


class _Eval:
    def __init__(self, func: Func, fmt: str, dims):
        if fmt not in FORMATS:
            raise NoetherError(f"unknown format {fmt!r}; use one of {sorted(FORMATS)}")
        self.u, self.eta = FORMATS[fmt]
        self.dtype = _dtype(fmt)
        self.fmt = fmt
        self.func = func
        self.dims = dims
        self.bound = {b.var.name: b.value for b in func.body}
        self.val: dict[str, np.ndarray] = {}
        self.rad: dict[str, np.ndarray | None] = {}
        self.unsafe = False

    def rnd(self, y):
        y = np.asarray(y, dtype=np.float64)
        if self.fmt == "float64":
            return y
        return y.astype(self.dtype).astype(np.float64)

    def radrnd(self, y):
        return self.u * np.abs(y) + self.eta

    def value(self, e: Expr):
        if isinstance(e, Var):
            return self.val[e.name]
        if isinstance(e, Lit):
            if isinstance(e.value, bool):
                return np.asarray(e.value)
            return self.rnd(e.value) if float(e.value) != 0.0 else np.float64(0.0)
        assert isinstance(e, Prim)
        args = [self.value(a) for a in e.args]
        with np.errstate(all="ignore"):
            if e.op == "sqrt":
                out = np.sqrt(np.maximum(args[0], 0.0))
            else:
                out = lookup(e.op).impl(*args, **_concretise(e.params, self.dims))
        return self.rnd(out) if _rounds(e) else out

    def radius(self, e: Expr):
        """``None`` for a value both runs compute alike."""
        if isinstance(e, Var):
            return self.rad.get(e.name)
        if isinstance(e, Lit):
            if isinstance(e.value, bool) or float(e.value) == 0.0:
                return None
            return self.radrnd(float(e.value))
        assert isinstance(e, Prim)
        rs = [self.radius(a) for a in e.args]
        if e.op == "identity":
            return rs[0]
        exact = all(r is None for r in rs) and not _rounds(e)
        if exact:
            return None
        if e.ty.dtype == "bool":
            return np.float64(0.0)  # an inexact mask: only its use in `select` matters
        z = lambda r: 0.0 if r is None else r  # noqa: E731
        vs = [self.value(a) for a in e.args]
        with np.errstate(all="ignore"):
            if e.op in ("add", "sub", "mul"):
                a, b = vs
                ra, rb = z(rs[0]), z(rs[1])
                y = {"add": a + b, "sub": a - b, "mul": a * b}[e.op]
                prop = ra + rb if e.op != "mul" else np.abs(a) * rb + ra * np.abs(b) + ra * rb
                return self.radrnd(y) + prop
            if e.op == "div":
                a, b = vs
                ra = z(rs[0])
                q = np.where(b != 0, a / np.where(b != 0, b, 1.0), 0.0)
                if rs[1] is None:
                    second = np.where(b != 0, ra / np.where(b != 0, np.abs(b), 1.0), 0.0)
                    return self.radrnd(q) + second
                rb = rs[1]
                if not np.all(rb < np.abs(b)):
                    self.unsafe = True
                gap = np.abs(b) - rb
                return self.radrnd(q) + (ra + np.abs(q) * rb) / np.where(gap > 0, gap, np.nan)
            if e.op == "sqrt":
                a, ra = vs[0], z(rs[0])
                s = np.sqrt(np.maximum(a, 0.0))
                sra = np.sqrt(ra)
                near = np.where(a > 0, np.minimum(ra / np.where(a > 0, s, 1.0), sra), sra)
                return self.radrnd(s) + near
            if e.op == "integer_pow":
                a, ra = vs[0], z(rs[0])
                return self.radrnd(a * a) + 2 * np.abs(a) * ra + ra * ra
            if e.op in ("neg", "abs"):
                return z(rs[0])
            if e.op in ("max", "min"):
                return np.maximum(z(rs[0]), z(rs[1]))
            if e.op == "sign":
                return np.where(z(rs[0]) < np.abs(vs[0]), 0.0, 2.0)
            if e.op == "select":
                m, no, yes = e.args
                if self.radius(m) is None:
                    return np.where(vs[0], z(rs[2]), z(rs[1]))
                flip = np.maximum(z(rs[2]), z(rs[1])) + np.abs(vs[2] - vs[1])
                cmp = m
                if isinstance(cmp, Var) and cmp.name in self.bound:
                    cmp = self.bound[cmp.name]
                if isinstance(cmp, Prim) and cmp.op in _CMP_OPS and all(
                    a.ty.dtype != "bool" for a in cmp.args
                ):
                    x, y = cmp.args
                    gap = np.abs(self.value(x) - self.value(y))
                    room = z(self.radius(x)) + z(self.radius(y)) < gap
                    return np.where(room, np.where(vs[0], z(rs[2]), z(rs[1])), flip)
                return flip
            if len(e.args) == 1:
                return lookup(e.op).impl(
                    np.broadcast_to(z(rs[0]), np.shape(vs[0])),
                    **_concretise(e.params, self.dims),
                )
        raise ErrorBoundUnsupported(f"no error rule for {e.op}")

    def run(self, args):
        for p, a in zip(self.func.params, args):
            self.val[p.name] = np.asarray(a, dtype=np.float64 if p.ty.dtype == "real" else None)
            self.rad[p.name] = None
        for b in self.func.body:
            self.val[b.var.name] = self.value(b.value)
            self.rad[b.var.name] = self.radius(b.value)
        res = self.func.result
        parts = list(res.elts) if isinstance(res, Tup) else [res]
        out = []
        for p in parts:
            v = np.asarray(self.value(p), dtype=np.float64)
            r = self.radius(p)
            r = np.zeros_like(v) if r is None else np.broadcast_to(r, v.shape).astype(np.float64)
            out.append((v, r))
        if self.unsafe:
            warnings.warn(
                f"{self.func.name}: a computed denominator is within its radius of zero, so "
                "the theorem's hypothesis fails and it bounds nothing: the radius is inf",
                RuntimeWarning,
                stacklevel=3,
            )
            out = [(v, np.full_like(v, np.inf)) for v, _ in out]
        if len(out) == 1:
            return out[0]
        return tuple(v for v, _ in out), tuple(r for _, r in out)


def error_bound(kernel: Callable, fmt: str = "float32") -> Callable:
    """``f(*args) -> (value, radius)``: the kernel run in ``fmt`` and the radius its
    ``ErrorBound`` theorem proves, entry by entry. For a kernel that returns several arrays,
    both are tuples."""
    import jax

    from .tracing import trace

    spec = getattr(kernel, "__noether__", None)
    if spec is None:
        raise NoetherError("error_bound needs a kernel decorated with @noether.prove")
    traced = trace(spec.fn, spec.specs)
    func = flatten(traced)
    _Gen(func, traced.name)  # the theorem exists: every operation has an error rule

    def run(*args):
        leaves = jax.tree_util.tree_leaves(list(args))
        if len(leaves) != len(func.params):
            raise NoetherError(
                f"{func.name} takes {len(func.params)} arrays and scalars, got {len(leaves)}"
            )
        dims: dict[str, int] = {}
        for p, a in zip(func.params, leaves):
            for d, n in zip(p.ty.shape, np.shape(a)):
                name = getattr(d, "name", None)
                if isinstance(name, str):
                    dims[name] = n
        return _Eval(func, fmt, dims).run(leaves)

    return run

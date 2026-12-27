"""IR -> Lean 4 terms.

Two rules govern this module.

1. **Generated Lean must be readable.**  The person who wrote the Python has to
   be able to check that the theorem says what they meant; a proof of the wrong
   statement is the failure mode this whole library exists to avoid.  So
   sub-functions stay sub-functions, ``let`` bindings keep their structure, and
   nothing is inlined that does not have to be.
2. **Anything unrepresentable is an error**, never a guess.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from ..errors import NoetherError, UnsupportedPrimitive
from ..ir.core import (
    BOOL,
    INT,
    REAL,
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
    free_vars,
)
from ..ir.inline import inline  # re-exported; the transform itself is IR-level
from ..ir.registry import lookup
from ..ir.shapes import dim_to_lean

__all__ = [
    "binders",
    "emit_def",
    "emit_defs",
    "emit_expr",
    "emit_float_def",
    "emit_float_defs",
    "float_name",
    "float_semantics",
    "renamed",
    "emit_root",
    "emit_scan",
    "emit_while",
    "scan_parts",
    "while_parts",
    "inline",
    "lean_literal",
    "lean_type",
]

INDENT = "  "

# --------------------------------------------------------------------------
# Float semantics
# --------------------------------------------------------------------------

#: The name of the format variable in a float theorem: `fl fmt (a + b)`.
FORMAT = "fmt"

#: Operations IEEE arithmetic rounds once: the exact result, rounded to the nearest float.
ROUNDED_OPS = frozenset({"add", "sub", "mul", "div", "sqrt"})

#: Operations whose result is exactly a float when their operands are: they pick, move or
#: negate floats, or compare them.
EXACT_OPS = frozenset(
    {
        "neg", "abs", "max", "min", "sign", "roll", "rev", "replicate", "select", "identity",
        "squeeze", "transpose", "rows", "cols", "slice", "concatenate", "get", "of_bool",
        "eq", "ne", "lt", "le", "gt", "ge", "and", "or",
    }
)

#: Set while the float semantics of a kernel's own body is emitted.
_FLOAT_BODY: ContextVar[bool] = ContextVar("noether_float_body", default=False)
#: Set while a float theorem is emitted: a call to a kernel is a call to its float semantics.
_FLOAT_CALLS: ContextVar[bool] = ContextVar("noether_float_calls", default=False)
#: Names to write in place of others: a hypothesis about `u`, restated for `roll u`.
_RENAME: ContextVar[dict[str, str]] = ContextVar("noether_rename", default={})


@contextmanager
def renamed(names: dict[str, str]) -> Iterator[None]:
    """Emit each variable in ``names`` as the name it maps to."""
    token = _RENAME.set({**_RENAME.get(), **names})
    try:
        yield
    finally:
        _RENAME.reset(token)


@contextmanager
def float_semantics(body: bool = False) -> Iterator[None]:
    """Emit kernel calls as their float semantics, ``k_fl fmt ...``; with ``body``, also round
    every rounded operation and literal of the expression being emitted."""
    calls = _FLOAT_CALLS.set(True)
    inner = _FLOAT_BODY.set(body)
    try:
        yield
    finally:
        _FLOAT_BODY.reset(inner)
        _FLOAT_CALLS.reset(calls)


def float_name(name: str) -> str:
    return f"{name}_fl"


def _rounds(e: Prim) -> bool:
    if e.op in ROUNDED_OPS:
        return True
    if e.op == "integer_pow":
        if e.params.get("y") in (1, 2):
            # `x ** 2` is `x * x`, rounded once.
            return e.params.get("y") == 2
        raise UnsupportedPrimitive(
            f"integer_pow y={e.params.get('y')} in float semantics",
            hint="XLA expands x**k into k-1 multiplications, each rounded; write the products "
            "out, so the rounding of each is explicit",
        )
    if e.op in EXACT_OPS:
        return False
    raise UnsupportedPrimitive(
        f"{e.op} in float semantics",
        hint="float semantics covers +, -, *, / and sqrt, which IEEE rounds correctly, and the "
        "operations that only move, pick or negate floats; XLA's exp, log, tanh and its "
        "reductions are not correctly rounded and have no model yet",
    )


def _round(text: str, scalar: bool) -> str:
    return f"({FORMAT}.rnd {text})" if scalar else f"(Noether.Float.fl {FORMAT} {text})"


def lean_type(ty: Type) -> str:
    """Render a Noether type as a Lean type."""
    if ty.dtype == REAL:
        if ty.rank == 0:
            return "ℝ"
        return f"Tensor [{', '.join(dim_to_lean(d) for d in ty.shape)}]"
    if ty.dtype == BOOL:
        if ty.rank == 0:
            return "Bool"
        return f"Mask [{', '.join(dim_to_lean(d) for d in ty.shape)}]"
    if ty.dtype == INT:
        if ty.rank == 0:
            return "ℝ"  # integer scalars are modelled as reals, like every scalar
        raise UnsupportedPrimitive(
            "integer array",
            hint="Tensor is real-valued; integer arrays (index maps, masks) "
            "have no Lean model yet",
        )
    if ty.dtype == "tuple" and ty.elts:
        return "(" + " × ".join(lean_type(e) for e in ty.elts) + ")"
    raise NoetherError(f"cannot render type {ty}")


def lean_literal(value, ty: Type) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    v = float(value)
    if v != v:
        # NaN is no real number. `Noether.nan` is an opaque real, so a theorem proved with it
        # holds whatever value it stands for: no proof can rely on what NaN is.
        return "Noether.nan"
    if v in (float("inf"), float("-inf")):
        raise NoetherError(
            f"the literal {value} has no real-number meaning; Noether models "
            "floats as ℝ, which has no infinities"
        )
    if v.is_integer() and abs(v) < 1e15:
        text = f"{int(v)}"
    else:
        text = repr(v)
    return f"({text} : ℝ)" if not text.startswith("-") else f"(({text}) : ℝ)"


# --------------------------------------------------------------------------
# Expressions
# --------------------------------------------------------------------------


def emit_expr(e: Expr) -> str:
    if isinstance(e, Var):
        return _RENAME.get().get(e.name, e.name)
    if isinstance(e, Lit):
        return _float_literal(lean_literal(e.value, e.ty), e.value)
    if isinstance(e, Const):
        if e.ty.rank == 0:
            return _float_literal(lean_literal(e.value.item(), e.ty), e.value.item())
        raise UnsupportedPrimitive(
            "closed-over constant array",
            hint=f"{e.name} is a captured array of shape {e.ty}. Pass it as an "
            "argument instead -- the resulting theorem quantifies over it "
            "and is strictly stronger.",
        )
    if isinstance(e, Prim):
        opdef = lookup(e.op)
        # A rank-0 elementwise op acts on a real, not a tensor: `(-dt)`, not `Tensor.map`.
        params = {
            **e.params,
            "_scalar": e.ty.rank == 0,
            "_rank": e.ty.rank,
            "_arg_dtypes": tuple(a.ty.dtype for a in e.args),
        }
        text = opdef.lean([emit_expr(a) for a in e.args], params)
        if _FLOAT_BODY.get() and _rounds(e):
            return _round(text, e.ty.rank == 0)
        return text
    if isinstance(e, Call):
        args = " ".join(emit_expr(a) for a in e.args)
        if _FLOAT_CALLS.get():
            return f"({float_name(e.func.name)} {FORMAT}{' ' + args if args else ''})"
        return f"({e.func.name} {args})" if args else e.func.name
    if isinstance(e, Proj):
        return _emit_proj(emit_expr(e.src), e.index, e.arity)
    if isinstance(e, Tup):
        return "(" + ", ".join(emit_expr(x) for x in e.elts) + ")"
    if _FLOAT_BODY.get() and isinstance(e, (Scan, While, Root)):
        raise UnsupportedPrimitive(
            f"{type(e).__name__.lower()} in float semantics",
            hint="a float theorem covers one step for now; loops come next",
        )
    if isinstance(e, Scan):
        return emit_scan(e)
    if isinstance(e, While):
        return emit_while(e)
    if isinstance(e, Root):
        return emit_root(e)
    raise NoetherError(f"cannot emit {type(e).__name__}")


def _float_literal(text: str, value) -> str:
    """A literal in float semantics is the float nearest it: `0.1` is not one."""
    if not _FLOAT_BODY.get() or isinstance(value, bool) or float(value) == 0.0:
        return text
    return f"({FORMAT}.rnd {text})"


def _emit_proj(src: str, index: int, arity: int) -> str:
    """Project element ``index`` out of a right-nested Lean ``Prod`` of ``arity`` elements."""
    if arity <= 1:
        return src
    suffix = ".2" * index + (".1" if index < arity - 1 else "")
    return f"({src}){suffix}"


def _unpack_tuple_var(var: str, arity: int) -> list[str]:
    if arity == 1:
        return [var]
    return [var + ".2" * j + (".1" if j < arity - 1 else "") for j in range(arity)]


def emit_root(e: Root) -> str:
    params = (
        "()"
        if not e.params
        else emit_expr(e.params[0])
        if len(e.params) == 1
        else "(" + ", ".join(emit_expr(p) for p in e.params) + ")"
    )
    init = (
        emit_expr(e.init[0])
        if len(e.init) == 1
        else "(" + ", ".join(emit_expr(x) for x in e.init) + ")"
    )
    return f"(Noether.customRoot {e.solver} {params} {init})"


@dataclass(frozen=True)
class WhileParts:
    """The Lean pieces of a ``while_loop``: its cond, body step, and initial carry."""

    cond: str
    step: str
    init: str
    arity: int

    def state_before(self, k: str) -> str:
        return f"(Noether.iterate {self.step} ({k} : ℕ) {self.init})"

    def carry_at(self, k: str) -> tuple[str, ...]:
        st = self.state_before(k)
        return tuple(_emit_proj(st, i, self.arity) for i in range(self.arity))


def while_parts(e: While) -> WhileParts:
    c_consts = " ".join(emit_expr(c) for c in e.cond_consts)
    b_consts = " ".join(emit_expr(c) for c in e.body_consts)
    init = (
        emit_expr(e.init[0])
        if e.num_carry == 1
        else "(" + ", ".join(emit_expr(x) for x in e.init) + ")"
    )
    taken = set().union(*(free_vars(a) for a in (*e.cond_consts, *e.body_consts)))
    c = "c'" if "c" in taken else "c"
    c_args = " ".join(_unpack_tuple_var(c, e.num_carry))
    cond = f"(fun {c} => {e.cond.name}{' ' + c_consts if c_consts else ''} {c_args})"
    step = f"(fun {c} => {e.body.name}{' ' + b_consts if b_consts else ''} {c_args})"
    return WhileParts(cond, step, init, e.num_carry)


def emit_while(e: While) -> str:
    parts = while_parts(e)
    return f"(Noether.whileLoop {parts.cond} {parts.step} {parts.init})"


def emit_scan(e: Scan) -> str:
    """A carry-only scan is ``Noether.iterate``; with per-step inputs it is
    ``Noether.scan``.  Both come with the induction principle that lifts a
    one-step invariant to the whole loop."""
    parts = scan_parts(e)
    if parts.xs is None:
        return f"(Noether.iterate {parts.step} {parts.length} {parts.init})"
    return f"(Noether.scan {parts.step} {parts.init} {parts.length} {parts.xs})"


@dataclass(frozen=True)
class ScanParts:
    """The Lean pieces of a scan: its step function, initial carry, length, and its per-step
    inputs as a ``Fin L → X`` function (``None`` for a carry-only loop), with the expressions
    rows that make up step ``k``'s input, each a function to apply to ``k``."""

    step: str
    init: str
    length: str
    xs: str | None
    rows: tuple[str, ...]
    #: The bound index in `state_before`, renamed if a program value already has its name.
    index: str = "i"

    def state_before(self, k: str) -> str:
        """The carry before step ``k`` (a ``Fin L``), as a Lean term."""
        if self.xs is None:
            return f"(Noether.iterate {self.step} ({k} : ℕ) {self.init})"
        i = self.index
        prefix = f"(fun {i} => {self.xs} (Fin.castLE {k}.isLt.le {i}))"
        return f"(Noether.scan {self.step} {self.init} ({k} : ℕ) {prefix})"

    def inputs_at(self, k: str) -> tuple[str, ...]:
        """The body's per-step arguments at step ``k``: row ``k`` of each ``xs``."""
        return tuple(f"({r} {k})" for r in self.rows)


def scan_parts(e: Scan) -> ScanParts:
    consts = " ".join(emit_expr(c) for c in e.consts)
    if e.num_carry != 1:
        raise UnsupportedPrimitive(
            "scan with a multi-part carry",
            hint="model the carry as a single tensor for now",
        )
    init = emit_expr(e.init[0])
    length = dim_to_lean(e.length)
    # The binders below must not capture a program value of the same name (a parameter `c`
    # passed to the body); a primed name cannot be a Python one.
    taken = set().union(*(free_vars(a) for a in (*e.consts, *e.xs)))
    c, x, k, i = (n + "'" if n in taken else n for n in ("c", "x", "k", "i"))
    if not e.xs:
        step = f"(fun {c} => {e.body.name}{' ' + consts if consts else ''} {c})"
        return ScanParts(step, init, length, None, (), i)
    # `Noether.scan` takes its inputs as `Fin L → X`: step k reads row k of each `xs`, a real
    # when the `xs` is a vector. Several `xs` travel together as a nested pair.
    rows = []
    for xs_i in e.xs:
        if xs_i.ty.rank == 0:
            raise UnsupportedPrimitive("scan over a rank-0 xs")
        getter = "Tensor.elem" if xs_i.ty.rank == 1 else "Tensor.row"
        rows.append(f"{getter} {emit_expr(xs_i)}")
    n = len(rows)
    xs = (
        f"(fun {k} => {rows[0]} {k})"
        if n == 1
        else f"(fun {k} => ({', '.join(f'{r} {k}' for r in rows)}))"
    )
    args = tuple(
        [x] if n == 1 else [x + ".2" * j + (".1" if j < n - 1 else "") for j in range(n)]
    )
    step = f"(fun {c} {x} => {e.body.name}{' ' + consts if consts else ''} {c} {' '.join(args)})"
    return ScanParts(step, init, length, xs, tuple(rows), i)


# --------------------------------------------------------------------------
# Definitions
# --------------------------------------------------------------------------


def binders(func: Func) -> str:
    """Implicit ``{n : ℕ}`` binders for symbolic dimensions, then the value
    parameters."""
    parts = []
    if func.dim_vars:
        parts.append("{" + " ".join(func.dim_vars) + " : ℕ}")
    for p in func.params:
        parts.append(f"({p.name} : {lean_type(p.ty)})")
    return " ".join(parts)


def emit_def(func: Func) -> str:
    """Emit one Lean definition.

    Tagged ``@[noether_simp]`` so that ``noether_auto`` unfolds the kernel
    without the emitter having to write a proof script.  ``noncomputable``
    because Mathlib's ``ℝ`` is.
    """
    head = f"@[noether_simp] noncomputable def {func.name} {binders(func)} :"
    lines = [f"{head} {lean_type(func.ty)} :="]
    for b in func.body:
        lines.append(
            f"{INDENT}let {b.var.name} : {lean_type(b.var.ty)} := {emit_expr(b.value)}"
        )
    lines.append(f"{INDENT}{emit_expr(func.result)}")
    return "\n".join(lines)


def emit_float_def(func: Func) -> str:
    """The float semantics of ``func``: the same definition, with every rounded operation and
    literal rounded to the format ``fmt``, as ``k_fl fmt ...``."""
    names = {p.name for p in func.params} | {b.var.name for b in func.body}
    if FORMAT in names:
        raise NoetherError(
            f"{func.name}: a value named {FORMAT!r} clashes with the format variable of its "
            "float semantics; rename it"
        )
    with float_semantics(body=True):
        head = (
            f"noncomputable def {float_name(func.name)} ({FORMAT} : Noether.Float.Format) "
            f"{binders(func)} :"
        )
        lines = [f"{head} {lean_type(func.ty)} :="]
        for b in func.body:
            lines.append(
                f"{INDENT}let {b.var.name} : {lean_type(b.var.ty)} := {emit_expr(b.value)}"
            )
        lines.append(f"{INDENT}{emit_expr(func.result)}")
    return "\n".join(lines)


def emit_float_defs(func: Func) -> list[str]:
    """The float semantics of ``func`` and of every kernel it calls, callees first."""
    out, seen = [], set()
    for f in func.all_funcs():
        if f.name in seen:
            continue
        seen.add(f.name)
        out.append(emit_float_def(f))
    return out


def emit_defs(func: Func) -> list[str]:
    """Every definition ``func`` needs, callees first, deduplicated by name."""
    out, seen = [], set()
    for f in func.all_funcs():
        if f.name in seen:
            continue
        seen.add(f.name)
        out.append(emit_def(f))
    return out


# Re-exported for the backend's convenience; the transform itself is IR-level.

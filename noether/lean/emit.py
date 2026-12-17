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
        return e.name
    if isinstance(e, Lit):
        return lean_literal(e.value, e.ty)
    if isinstance(e, Const):
        if e.ty.rank == 0:
            return lean_literal(e.value.item(), e.ty)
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
            "_arg_dtypes": tuple(a.ty.dtype for a in e.args),
        }
        return opdef.lean([emit_expr(a) for a in e.args], params)
    if isinstance(e, Call):
        args = " ".join(emit_expr(a) for a in e.args)
        return f"({e.func.name} {args})" if args else e.func.name
    if isinstance(e, Proj):
        return _emit_proj(emit_expr(e.src), e.index, e.arity)
    if isinstance(e, Tup):
        return "(" + ", ".join(emit_expr(x) for x in e.elts) + ")"
    if isinstance(e, Scan):
        return emit_scan(e)
    if isinstance(e, While):
        return emit_while(e)
    if isinstance(e, Root):
        return emit_root(e)
    raise NoetherError(f"cannot emit {type(e).__name__}")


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
    return f"(Noether.customRoot {params} {init})"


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
    for x in e.xs:
        if x.ty.rank == 0:
            raise UnsupportedPrimitive("scan over a rank-0 xs")
        getter = "Tensor.elem" if x.ty.rank == 1 else "Tensor.row"
        rows.append(f"{getter} {emit_expr(x)}")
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

"""The Noether IR.

A small, total, shape-checked functional language sitting between jaxpr and
Lean.  It exists so that the backend does not have to track JAX's ~200
device-oriented primitives, and so that the transformations which make proofs
*possible* (idiom recovery) have something structured to match on.

Invariants, enforced by :mod:`noether.ir.check`:

* every node carries a fully-resolved :class:`Type`;
* every operation is total (partiality becomes a side condition, see
  :mod:`noether.lean.theorem`);
* variables are uniquely named within a :class:`Func`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .shapes import Dim, Shape, shape_vars

REAL = "real"
INT = "int"
BOOL = "bool"


@dataclass(frozen=True)
class Type:
    """A tensor type: element dtype plus a (possibly symbolic) shape.

    For tuple types (``dtype == "tuple"``), ``elts`` carries the component types so that
    tuple-valued loop bodies can be emitted with explicit Lean ``Prod`` types.
    """

    dtype: str
    shape: Shape = ()
    elts: tuple["Type", ...] = ()

    @property
    def rank(self) -> int:
        return len(self.shape)

    @property
    def is_scalar(self) -> bool:
        return len(self.shape) == 0

    def vars(self) -> frozenset[str]:
        if self.elts:
            return frozenset().union(*(e.vars() for e in self.elts))
        return shape_vars(self.shape)

    def __str__(self) -> str:
        if self.dtype == "tuple" and self.elts:
            return "(" + ", ".join(str(e) for e in self.elts) + ")"
        dims = ",".join(str(d) for d in self.shape)
        return f"{self.dtype}[{dims}]"


# --------------------------------------------------------------------------
# Expressions
# --------------------------------------------------------------------------


class Expr:
    """Base class for IR expressions.  Every subclass carries ``ty``."""

    ty: Type

    def children(self) -> tuple[Expr, ...]:
        return ()


@dataclass(frozen=True)
class Var(Expr):
    name: str
    ty: Type

    def __str__(self):
        return self.name


@dataclass(frozen=True)
class Lit(Expr):
    """A scalar literal.  Arrays of constants become :class:`Const`."""

    value: Any
    ty: Type

    def __str__(self):
        return repr(self.value)


@dataclass(frozen=True)
class Const(Expr):
    """A materialised constant array, carried by value."""

    name: str
    value: Any  # numpy array, kept for the interpreter
    ty: Type

    def __str__(self):
        return f"const<{self.name}>"


@dataclass(frozen=True)
class Prim(Expr):
    """Application of a registered operation."""

    op: str
    args: tuple[Expr, ...]
    params: Mapping[str, Any]
    ty: Type

    def children(self):
        return self.args

    def __str__(self):
        ps = ",".join(f"{k}={v}" for k, v in sorted(self.params.items()))
        inner = ", ".join(str(a) for a in self.args)
        return f"{self.op}[{ps}]({inner})" if ps else f"{self.op}({inner})"


@dataclass(frozen=True)
class Tup(Expr):
    """A tuple of values -- how multi-output functions and scan carries travel."""

    elts: tuple[Expr, ...]
    ty: Type  # dtype == "tuple"; shape unused

    def children(self):
        return self.elts

    def __str__(self):
        return "(" + ", ".join(str(e) for e in self.elts) + ")"


@dataclass(frozen=True)
class Proj(Expr):
    """Projection out of a tuple."""

    src: Expr
    index: int
    ty: Type
    arity: int = 2

    def children(self):
        return (self.src,)

    def __str__(self):
        return f"{self.src}.{self.index}"


@dataclass(frozen=True)
class Call(Expr):
    """Call of another :class:`Func` -- preserved so Lean gets one def per
    sub-jaxpr rather than a single inlined blob."""

    func: Func
    args: tuple[Expr, ...]
    ty: Type

    def children(self):
        return self.args

    def __str__(self):
        return f"{self.func.name}(" + ", ".join(str(a) for a in self.args) + ")"


@dataclass(frozen=True)
class Scan(Expr):
    """``lax.scan``: a left fold of ``body`` over ``length`` steps.

    ``body`` takes ``(*consts, *carry, *xs_slice)`` and returns
    ``(*carry', *ys_slice)``.  Modelled in Lean by ``Noether.Scan.scan``, which
    comes with the induction principle that lifts a one-step invariant to the
    whole loop.
    """

    body: Func
    consts: tuple[Expr, ...]
    init: tuple[Expr, ...]
    xs: tuple[Expr, ...]
    length: Dim
    num_carry: int
    ty: Type

    def children(self):
        return self.consts + self.init + self.xs

    def __str__(self):
        return f"scan[{self.length}]({self.body.name}, init={self.init})"


@dataclass(frozen=True)
class While(Expr):
    """``lax.while_loop``: repeat ``body`` while ``cond`` holds.

    Modelled in Lean by ``Noether.whileLoop`` (``iterate body (whileSteps cond body init) init``),
    so every one-step invariant and conservation law lifts to the whole loop without needing a
    termination proof.
    """

    cond: Func
    body: Func
    cond_consts: tuple[Expr, ...]
    body_consts: tuple[Expr, ...]
    init: tuple[Expr, ...]
    num_carry: int
    ty: Type

    def children(self):
        return self.cond_consts + self.body_consts + self.init

    def __str__(self):
        return f"while({self.cond.name}, {self.body.name}, init={self.init})"


@dataclass(frozen=True)
class Root(Expr):
    """``lax.custom_root``: opaque implicit solve.

    Modelled in Lean by ``Noether.customRoot solver params init``, which is uninterpreted:
    a theorem proved about a kernel containing ``Root`` holds for *every* solver output,
    including an unconverged iterative solve. ``solver`` says which solver runs (see
    ``solver.solver_id``), so that two solves are one value only when their programs are the
    same. ``solve_jaxpr`` is kept only for the NumPy validation interpreter.
    """

    params: tuple[Expr, ...]
    init: tuple[Expr, ...]
    ty: Type
    solver: str
    solve_jaxpr: Any = field(default=None, compare=False, repr=False, hash=False)
    solve_args: tuple[Expr, ...] = field(default=(), compare=False, repr=False, hash=False)

    def children(self):
        return self.params + self.init

    def __str__(self):
        return f"custom_root(init={self.init})"


@dataclass(frozen=True)
class Binding:
    var: Var
    value: Expr


@dataclass(frozen=True)
class Func:
    """A named function: parameters, a let-chain, and a result expression."""

    name: str
    params: tuple[Var, ...]
    body: tuple[Binding, ...]
    result: Expr
    dim_vars: tuple[str, ...] = ()
    source: str | None = None  # "file.py:line" for diagnostics
    subfuncs: tuple[Func, ...] = field(default_factory=tuple)
    #: Idioms that :mod:`noether.ir.idiom` rebuilt while lowering this function.
    #: Reported to the user -- Noether reinterpreting your code is something you
    #: should be told about, not something that happens silently.
    idioms: tuple[str, ...] = field(default_factory=tuple)
    #: The Python name of the ``@prove`` kernel this function is a call to, when it is one.
    #: A caller's proofs may then use that kernel's proved theorems in place of its body.
    kernel: str | None = None

    @property
    def ty(self) -> Type:
        return self.result.ty

    def callees(self) -> list[Func]:
        """The functions this one calls directly, as calls or as loop bodies, in order."""
        out: list[Func] = []
        exprs = [b.value for b in self.body] + [self.result]
        for e in exprs:
            for node in walk(e):
                if isinstance(node, Call):
                    out.append(node.func)
                elif isinstance(node, Scan):
                    out.append(node.body)
                elif isinstance(node, While):
                    out.append(node.cond)
                    out.append(node.body)
        return out

    def all_funcs(self) -> list[Func]:
        """This function and every sub-function, callees first."""
        out: list[Func] = []
        seen: set[int] = set()

        def visit(f: Func):
            if id(f) in seen:
                return
            seen.add(id(f))
            for g in f.subfuncs:
                visit(g)
            out.append(f)

        visit(self)
        return out

    def pretty(self) -> str:
        lines = [
            f"def {self.name}("
            + ", ".join(f"{p.name} : {p.ty}" for p in self.params)
            + f") : {self.ty}"
        ]
        for b in self.body:
            lines.append(f"  let {b.var.name} : {b.var.ty} = {b.value}")
        lines.append(f"  {self.result}")
        return "\n".join(lines)


#: The name a traced call to a ``@prove`` kernel carries, ahead of the kernel's own name, so the
#: lowering can tell it from any other jitted helper (``jnp.clip`` lowers to a call named
#: ``clip``).
KERNEL_PREFIX = "noether_kernel__"

#: Marks the name of a ``noether.definition``: a function that stays a Lean definition of its own
#: even when it returns several arrays.
DEFINITION_PREFIX = "noether_definition__"


def walk(e: Expr):
    """Yield every node in an expression tree, parents first."""
    yield e
    for c in e.children():
        yield from walk(c)


def free_vars(e: Expr) -> set[str]:
    return {n.name for n in walk(e) if isinstance(n, Var)}


def subst(e: Expr, env: Mapping[str, Expr]) -> Expr:
    """Capture-free substitution -- IR variables are globally unique per Func."""
    if isinstance(e, Var):
        return env.get(e.name, e)
    if isinstance(e, (Lit, Const)):
        return e
    if isinstance(e, Prim):
        return Prim(e.op, tuple(subst(a, env) for a in e.args), e.params, e.ty)
    if isinstance(e, Tup):
        return Tup(tuple(subst(a, env) for a in e.elts), e.ty)
    if isinstance(e, Proj):
        return Proj(subst(e.src, env), e.index, e.ty, e.arity)
    if isinstance(e, Call):
        return Call(e.func, tuple(subst(a, env) for a in e.args), e.ty)
    if isinstance(e, Scan):
        return Scan(
            e.body,
            tuple(subst(a, env) for a in e.consts),
            tuple(subst(a, env) for a in e.init),
            tuple(subst(a, env) for a in e.xs),
            e.length,
            e.num_carry,
            e.ty,
        )
    if isinstance(e, While):
        return While(
            e.cond,
            e.body,
            tuple(subst(a, env) for a in e.cond_consts),
            tuple(subst(a, env) for a in e.body_consts),
            tuple(subst(a, env) for a in e.init),
            e.num_carry,
            e.ty,
        )
    if isinstance(e, Root):
        return Root(
            tuple(subst(a, env) for a in e.params),
            tuple(subst(a, env) for a in e.init),
            e.ty,
            e.solver,
            e.solve_jaxpr,
            tuple(subst(a, env) for a in e.solve_args),
        )
    raise TypeError(f"cannot substitute into {type(e).__name__}")


def tuple_type(elts: Sequence[Expr]) -> Type:
    return Type("tuple", (), tuple(e.ty for e in elts))

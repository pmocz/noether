"""Forward error bounds: how far a kernel's float result can be from its exact one.

For a kernel ``k`` this emits

* ``k_fl_err fmt x``, a radius for every entry of the result: the kernel's float computation
  run again, with every inexact value followed by its radius (``Noether/Float/Error.lean``);
* ``k_fl_safe fmt x``, only when the kernel divides by a value the two runs may disagree on:
  each such denominator stays further from zero than its radius;
* the theorem ``Near (k_fl_err fmt x) (k_fl fmt x) (k x)``, for every format and every input,
  and its proof: one lemma of ``Noether.Float`` per binding of the kernel.

A value is *exact* when both runs compute it identically: an input, or an operation that only
moves, picks or negates exact values. Exact values have radius ``0`` and need no lemma; a
condition on exact values picks the same branch in both runs. Everything else is inexact, and
carries a radius.

The proof unfolds the three definitions and names every ``let`` of the three chains, without
merging equal ones, so that the names are known here: ``e_t``/``er_t`` for the float value and
radius of binding ``t`` in ``k_fl_err``, ``f_t`` in ``k_fl``, ``x_t`` in ``k``. The float values
``k_fl_err`` recomputes are equal to ``k_fl``'s by definition, which is all Lean needs to match
a lemma's radius to the radius ``let``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..errors import NoetherError
from ..ir.core import Binding, Call, Const, Expr, Func, Lit, Prim, Proj, Tup, Var, subst, walk
from ..ir.registry import lookup
from .emit import (
    FORMAT,
    INDENT,
    _emit_proj,
    _rounds,
    binders,
    emit_def,
    emit_defs,
    emit_expr,
    emit_float_def,
    emit_float_defs,
    float_name,
    float_semantics,
    lean_type,
    renamed,
)


class ErrorBoundUnsupported(NoetherError):
    pass


def err_name(kernel: str) -> str:
    return f"{float_name(kernel)}_err"


def safe_name(kernel: str) -> str:
    return f"{float_name(kernel)}_safe"


#: Operations that move entries without changing them; the radius moves the same way. The
#: lemma is ``near_<name>``, ``<name>`` the operation's Lean function.
_MOVES = frozenset(
    {"replicate", "roll", "roll0", "roll1", "roll2", "roll3", "rev", "rev0", "transpose",
     "rows", "cols"}
)

#: Comparisons: the relation's Lean text and the lemma that it is robust.
_CMP = {
    "gt": ("(· > ·)", "robust_gt"), "ge": ("(· ≥ ·)", "robust_ge"),
    "lt": ("(· < ·)", "robust_lt"), "le": ("(· ≤ ·)", "robust_le"),
    "eq": ("(· = ·)", "robust_eq"), "ne": ("(· ≠ ·)", "robust_ne"),
}

#: Operations on masks: exact when their operands are, otherwise usable only as the
#: condition of a `select`.
_MASK_OPS = frozenset({"eq", "ne", "lt", "le", "gt", "ge", "and", "or", "not"})


@dataclass(frozen=True)
class _Enc:
    """What is known about one value: its radius (in ``k_fl_err``'s terms; ``None`` for an
    exact value) and a proof that the float value is within it of the exact one."""

    rad: str | None
    proof: str
    exact: bool
    mask: bool = False

    @property
    def r(self) -> str:
        return self.rad if self.rad is not None else "0"


def _params(e: Prim) -> dict:
    return {
        **e.params,
        "_scalar": e.ty.rank == 0,
        "_rank": e.ty.rank,
        "_arg_dtypes": tuple(a.ty.dtype for a in e.args),
    }


def flat_name(kernel: str) -> str:
    return f"{kernel}_flat"


def flatten(func: Func) -> Func:
    """``func`` with every call replaced by the callee's let-chain, renamed apart: one flat
    chain, which the error proof can follow binding by binding. Equal to ``func`` by
    definition, which is how the proof moves from one to the other."""
    calls = [n for b in func.body for n in walk(b.value) if isinstance(n, Call)]
    if not calls and not any(isinstance(n, Call) for n in walk(func.result)):
        return func
    body: list[Binding] = []

    def resolve(e: Expr, tuples: dict[str, tuple[Expr, ...]]) -> Expr:
        if isinstance(e, Proj) and isinstance(e.src, Var) and e.src.name in tuples:
            return tuples[e.src.name][e.index]
        if isinstance(e, Prim):
            return Prim(e.op, tuple(resolve(a, tuples) for a in e.args), e.params, e.ty)
        if isinstance(e, Tup):
            return Tup(tuple(resolve(a, tuples) for a in e.elts), e.ty)
        if isinstance(e, Proj):
            return Proj(resolve(e.src, tuples), e.index, e.ty, e.arity)
        if isinstance(e, Call):
            return Call(e.func, tuple(resolve(a, tuples) for a in e.args), e.ty)
        if isinstance(e, (Var, Lit, Const)):
            return e
        raise ErrorBoundUnsupported(
            f"{func.name}: ErrorBound covers a single step; it meets {type(e).__name__.lower()}"
        )

    def chain(f: Func, prefix: str, env: dict[str, Expr]) -> Expr:
        tuples: dict[str, tuple[Expr, ...]] = {}
        for b in f.body:
            value = resolve(subst(b.value, env), tuples)
            name = f"{prefix}{b.var.name}"
            if isinstance(value, Call):
                inner = chain(
                    value.func, f"{name}_", {p.name: a for p, a in zip(value.func.params, value.args)}
                )
                if isinstance(inner, Tup):
                    tuples[b.var.name] = inner.elts
                else:
                    env[b.var.name] = inner
                continue
            if any(isinstance(n, Call) for n in walk(value)):
                raise ErrorBoundUnsupported(f"{func.name}: a call nested inside {b.var.name}")
            var = Var(name, b.var.ty)
            body.append(Binding(var, value))
            env[b.var.name] = var
        return resolve(subst(f.result, env), tuples)

    result = chain(func, "", {})
    return Func(
        flat_name(func.name), func.params, tuple(body), result, func.dim_vars, func.source
    )


class _Gen:
    def __init__(self, func: Func, kernel: str | None = None):
        self.func = func
        self.k = kernel or func.name
        self.bound = {b.var.name: b.value for b in func.body}
        self.params = {p.name for p in func.params}
        for p in func.params:
            if p.ty.dtype == "tuple":
                raise ErrorBoundUnsupported(
                    f"{self.k}: ErrorBound needs each argument to be an array or a scalar; "
                    f"{p.name} is a tuple"
                )
        clash = sorted(n for n in self.params if re.match(r"^(e|er|f|x|s|sr|h|hs)_", n))
        if clash or FORMAT in self.params:
            raise ErrorBoundUnsupported(
                f"{self.k}: argument names {clash or [FORMAT]} clash with the names its error "
                "proof uses; rename them"
            )
        self.exact: dict[str, bool] = {}
        self.rad_name: dict[str, str] = {}
        self.rad_text: dict[str, str] = {}
        self.haves: dict[str, str] = {}
        self.seps: list[str] = []
        self._run()

    # -- texts ---------------------------------------------------------

    def ft(self, e: Expr) -> str:
        """``e`` as ``k_fl_err`` computes it in floats."""
        with float_semantics(body=True):
            return emit_expr(e)

    def pt(self, e: Expr) -> str:
        """``e`` in ``k_fl``'s terms, inside the proof."""
        with renamed({n: f"f_{n}" for n in self.bound}), float_semantics(body=True):
            return emit_expr(e)

    def xt(self, e: Expr) -> str:
        """``e`` in ``k``'s terms, inside the proof."""
        with renamed({n: f"x_{n}" for n in self.bound}):
            return emit_expr(e)

    # -- exactness -----------------------------------------------------

    def is_exact(self, e: Expr) -> bool:
        if isinstance(e, Var):
            return e.name in self.params or self.exact[e.name]
        if isinstance(e, Lit):
            return isinstance(e.value, bool) or float(e.value) == 0.0
        if isinstance(e, Prim):
            return not _rounds(e) and all(self.is_exact(a) for a in e.args)
        raise ErrorBoundUnsupported(
            f"{self.k}: ErrorBound covers a single step built from arithmetic and array "
            f"operations; it meets {type(e).__name__.lower()}"
        )

    # -- encoding ------------------------------------------------------

    def enc(self, e: Expr) -> _Enc:
        mask = e.ty.dtype == "bool"
        if self.is_exact(e):
            if mask:
                return _Enc(None, "", True, True)
            lemma = "near_refl" if e.ty.rank else "nearR_refl"
            return _Enc(None, f"(Noether.Float.{lemma} {self.pt(e)})", True)
        if isinstance(e, Var):
            if mask:
                return _Enc(None, "", False, True)
            return _Enc(self.rad_name[e.name], f"h_{e.name}", False)
        if isinstance(e, Lit):
            with float_semantics(body=False):
                c = emit_expr(e)
            return _Enc(
                f"(Noether.Float.radRnd {FORMAT} {c})", f"(Noether.Float.nearR_lit {FORMAT} {c})", False
            )
        assert isinstance(e, Prim)
        if mask:
            if e.op in _MASK_OPS:
                return _Enc(None, "", False, True)
            raise ErrorBoundUnsupported(f"{self.k}: {e.op} of inexact values")
        return self._prim(e)

    def _prim(self, e: Prim) -> _Enc:
        op, args = e.op, e.args
        tensor = e.ty.rank > 0
        T = "T" if tensor else ""
        N = "near" if tensor else "nearR"
        if op == "identity":
            return self.enc(args[0])
        if op == "select":
            return self._select(e, tensor, N)
        if op in ("integer_pow", "sqrt", "neg", "abs") or (op == "replicate"):
            (a,) = (self.enc(x) for x in args)
        else:
            a = None
        if _rounds(e):
            if op in ("add", "sub", "mul"):
                x, y = (self.enc(v) for v in args)
                name = op.capitalize()
                return _Enc(
                    f"(Noether.Float.rad{name}{T} {FORMAT} {self.ft(args[0])} {self.ft(args[1])} "
                    f"{x.r} {y.r})",
                    f"(Noether.Float.{N}_{op} {x.proof} {y.proof})",
                    False,
                )
            if op == "div":
                x, y = (self.enc(v) for v in args)
                if y.exact:
                    return _Enc(
                        f"(Noether.Float.radDivE{T} {FORMAT} {self.ft(args[0])} "
                        f"{self.ft(args[1])} {x.r})",
                        f"(Noether.Float.{N}_div_exact {self.pt(args[1])} {x.proof})",
                        False,
                    )
                j = len(self.seps)
                b = self.ft(args[1])
                self.seps.append(f"Noether.Float.Sep {y.r} {b}" if tensor else f"{y.r} < |{b}|")
                return _Enc(
                    f"(Noether.Float.radDiv{T} {FORMAT} {self.ft(args[0])} {b} {x.r} {y.r})",
                    f"(Noether.Float.{N}_div {x.proof} {y.proof} hs{j})",
                    False,
                )
            if op == "sqrt":
                return _Enc(
                    f"(Noether.Float.radSqrt{T} {FORMAT} {self.ft(args[0])} {a.r})",
                    f"(Noether.Float.{N}_sqrt {a.proof})",
                    False,
                )
            if op == "integer_pow":
                return _Enc(
                    f"(Noether.Float.radSq{T} {FORMAT} {self.ft(args[0])} {a.r})",
                    f"(Noether.Float.{N}_sq {a.proof})",
                    False,
                )
            raise ErrorBoundUnsupported(f"{self.k}: no error rule for rounded {op}")
        if op in ("neg", "abs"):
            return _Enc(a.rad, f"(Noether.Float.{N}_{op} {a.proof})", False)
        if op == "sign":
            (x,) = (self.enc(v) for v in args)
            rad = (
                f"(Noether.Float.radSignT {self.ft(args[0])} {x.r})"
                if tensor
                else f"(Noether.Float.radSign {self.ft(args[0])} {x.r})"
            )
            return _Enc(rad, f"(Noether.Float.{N}_sign {x.proof})", False)
        if op in ("max", "min"):
            x, y = (self.enc(v) for v in args)
            rad = f"(Tensor.map₂ max {x.r} {y.r})" if tensor else f"(max {x.r} {y.r})"
            return _Enc(rad, f"(Noether.Float.{N}_{op} {x.proof} {y.proof})", False)
        if len(args) == 1 and op != "sign":
            inner = self.enc(args[0])
            moved = lookup(op).lean([inner.r], _params(e))
            fn = moved.lstrip("(").split(" ", 1)[0].removeprefix("Tensor.")
            if fn in _MOVES:
                extra = moved[len(f"(Tensor.{fn} {inner.r}") : -1]
                return _Enc(moved, f"(Noether.Float.near_{fn} {inner.proof}{extra})", False)
        raise ErrorBoundUnsupported(
            f"{self.k}: ErrorBound has no rule for {op} of an inexact value; it covers +, -, *, "
            "/, sqrt and squares, which round, and neg, abs, max, min, select and the "
            "operations that move entries (roll, flip, broadcast, transpose)"
        )

    def _select(self, e: Prim, tensor: bool, N: str) -> _Enc:
        m, no, yes = e.args
        a, b = self.enc(yes), self.enc(no)
        if self.is_exact(m):
            rad = (
                f"(Tensor.select {self.ft(m)} {a.r} {b.r})"
                if tensor
                else f"(if {self.ft(m)} then {a.r} else {b.r})"
            )
            lemma = "near_select" if tensor else "nearR_ite"
            return _Enc(rad, f"(Noether.Float.{lemma} {self.pt(m)} {a.proof} {b.proof})", False)
        fa, fb = self.ft(yes), self.ft(no)
        cmp = self._comparison(m)
        if cmp is not None:
            # Where the computed sides are further apart than their radii, both runs decide
            # the comparison alike, and the chosen branch's radius is enough.
            op, x, y = cmp
            ex, ey = self.enc(x), self.enc(y)
            rel, robust = _CMP[op]
            fn = "radCmpT" if tensor else "radCmp"
            lemma = "near_select_cmp" if tensor else "nearR_ite_cmp"
            return _Enc(
                f"(Noether.Float.{fn} {self.ft(x)} {self.ft(y)} {ex.r} {ey.r} {self.ft(m)} "
                f"{fa} {fb} {a.r} {b.r})",
                f"(Noether.Float.{lemma} {rel} Noether.Float.{robust} {ex.proof} {ey.proof} "
                f"{a.proof} {b.proof})",
                False,
            )
        rad = (
            f"(Noether.Float.radSelT {fa} {fb} {a.r} {b.r})"
            if tensor
            else f"(max {a.r} {b.r} + |{fa} - {fb}|)"
        )
        lemma = "near_select_flip" if tensor else "nearR_ite_flip"
        return _Enc(
            rad, f"(Noether.Float.{lemma} {self.pt(m)} {self.xt(m)} {a.proof} {b.proof})", False
        )

    def _comparison(self, m: Expr):
        """``(op, x, y)`` when the mask ``m`` is the comparison ``x op y`` of real values."""
        e = m
        if isinstance(e, Var) and e.name in self.bound:
            e = self.bound[e.name]
        if isinstance(e, Prim) and e.op in _CMP and all(a.ty.dtype != "bool" for a in e.args):
            return e.op, e.args[0], e.args[1]
        return None

    # -- the kernel ----------------------------------------------------

    def _run(self) -> None:
        for b in self.func.body:
            name = b.var.name
            if b.var.ty.dtype == "tuple":
                raise ErrorBoundUnsupported(f"{self.k}: a tuple-valued binding ({name})")
            if self.is_exact(b.value):
                self.exact[name] = True
                continue
            self.exact[name] = False
            enc = self.enc(b.value)
            if enc.mask:
                continue
            rn = f"{name}_r"
            if rn in self.params or rn in self.bound:
                raise ErrorBoundUnsupported(f"{self.k}: a value named {rn} clashes; rename it")
            self.rad_name[name] = rn
            self.rad_text[name] = enc.rad
            pred = "Noether.Float.Near" if b.var.ty.rank else "Noether.Float.NearR"
            self.haves[name] = f"have h_{name} : {pred} er_{name} f_{name} x_{name} := {enc.proof}"
        res = self.func.result
        parts = list(res.elts) if isinstance(res, Tup) else [res]
        self.results = [self.enc(p) for p in parts]
        for p in parts:
            if p.ty.dtype == "bool" or p.ty.dtype == "tuple":
                raise ErrorBoundUnsupported(f"{self.k}: the result must be real arrays or scalars")

    # -- emission ------------------------------------------------------

    def _float_lines(self) -> dict[str, str]:
        body = emit_float_def(self.func).split("\n")[1:-1]
        return {b.var.name: line for b, line in zip(self.func.body, body)}

    def _chain(self, seeds: list[str]) -> list[tuple[str, str, str]]:
        """The lets (kind, binding, line) that ``seeds`` read, in the kernel's order: float
        values (``"f"``) and radii (``"r"``)."""
        floats = self._float_lines()
        rads = {
            n: f"{INDENT}let {self.rad_name[n]} : {lean_type(v.ty)} := {self.rad_text[n]}"
            for n, v in ((b.var.name, b.var) for b in self.func.body)
            if n in self.rad_name
        }
        word = re.compile(r"[A-Za-z_][A-Za-z_0-9']*")
        by_word = {n: ("f", n) for n in floats} | {self.rad_name[n]: ("r", n) for n in rads}
        need: set[tuple[str, str]] = set()
        todo = list(seeds)
        while todo:
            text = todo.pop()
            for w in word.findall(text):
                key = by_word.get(w)
                if key and key not in need:
                    need.add(key)
                    kind, n = key
                    line = floats[n] if kind == "f" else rads[n]
                    todo.append(line.split(":=", 1)[1])
        out = []
        for b in self.func.body:
            n = b.var.name
            if ("f", n) in need:
                out.append(("f", n, floats[n]))
            if ("r", n) in need:
                out.append(("r", n, rads[n]))
        return out

    def result_rad(self) -> str:
        texts = [r.r for r in self.results]
        return texts[0] if len(texts) == 1 else "(" + ", ".join(texts) + ")"

    def err_def(self) -> str:
        head = (
            f"noncomputable def {err_name(self.k)} ({FORMAT} : Noether.Float.Format) "
            f"{binders(self.func)} : {lean_type(self.func.ty)} :="
        )
        final = self.result_rad()
        self.err_lets = self._chain([final])
        return "\n".join([head, *(line for _, _, line in self.err_lets), INDENT + final])

    def safe_def(self) -> str | None:
        if not self.seps:
            return None
        head = (
            f"noncomputable def {safe_name(self.k)} ({FORMAT} : Noether.Float.Format) "
            f"{binders(self.func)} : Prop :="
        )
        self.safe_lets = self._chain(list(self.seps))
        return "\n".join(
            [head, *(line for _, _, line in self.safe_lets), INDENT + " ∧ ".join(self.seps)]
        )

    def args(self) -> str:
        return " ".join(emit_expr(p) for p in self.func.params)

    def conclusion(self) -> str:
        a = self.args()
        sp = f" {a}" if a else ""
        err, fl, ex = (
            f"({err_name(self.k)} {FORMAT}{sp})",
            f"({float_name(self.k)} {FORMAT}{sp})",
            f"({self.k}{sp})" if a else self.k,
        )
        res = self.func.result
        parts = list(res.elts) if isinstance(res, Tup) else [res]
        out = []
        for i, p in enumerate(parts):
            pred = "Noether.Float.Near" if p.ty.rank else "Noether.Float.NearR"
            if len(parts) == 1:
                out.append(f"{pred} {err} {fl} {ex}")
            else:
                proj = lambda t: _emit_proj(t, i, len(parts))  # noqa: E731
                out.append(f"{pred} {proj(err)} {proj(fl)} {proj(ex)}")
        return " ∧ ".join(out)

    def proof(self) -> str:
        fk = self.func.name
        lines = []
        if fk != self.k:
            # The kernel calls helpers: its flat copy is equal to it by definition.
            shown = re.sub(
                rf"\(({re.escape(float_name(self.k))}|{re.escape(self.k)})\b",
                lambda m: "(" + (float_name(fk) if m.group(1) == float_name(self.k) else fk),
                self.conclusion(),
            )
            lines.append(f"show {shown}")
        lines.append(f"unfold {err_name(self.k)} {float_name(fk)} {fk}")
        if self.seps:
            snames = [("s_" if kind == "f" else "sr_") + n for kind, n, _ in self.safe_lets]
            lines.append(f"unfold {safe_name(self.k)} at hsafe")
            if snames:
                lines.append(f"extract_lets -merge {' '.join(snames)} at hsafe")
            hs = [f"hs{j}" for j in range(len(self.seps))]
            if len(hs) == 1:
                lines.append("have hs0 := hsafe")
            else:
                lines.append(f"obtain ⟨{', '.join(hs)}⟩ := hsafe")
        names = [("e_" if kind == "f" else "er_") + n for kind, n, _ in self.err_lets]
        names += [f"f_{b.var.name}" for b in self.func.body]
        names += [f"x_{b.var.name}" for b in self.func.body]
        if names:
            lines.append(f"extract_lets -merge {' '.join(names)}")
        final = [r.proof for r in self.results]
        # Only the haves the result reads: a value that only decides a condition has none.
        used: set[str] = set()
        todo = list(final)
        while todo:
            for n in re.findall(r"\bh_([A-Za-z_0-9']+)", todo.pop()):
                if n in self.haves and n not in used:
                    used.add(n)
                    todo.append(self.haves[n])
        lines += [self.haves[b.var.name] for b in self.func.body if b.var.name in used]
        lines.append(f"exact {final[0]}" if len(final) == 1 else f"exact ⟨{', '.join(final)}⟩")
        return ("\n" + INDENT).join(lines)


@dataclass(frozen=True)
class ErrorBoundTheorem:
    statement_binders: str
    conclusion: str
    defs: tuple[str, ...]
    tactic: str


def error_bound(func: Func, theorem: str) -> ErrorBoundTheorem:
    """The error theorem of ``func``: its statement, the definitions it needs, its proof."""
    flat = flatten(func)
    g = _Gen(flat, func.name)
    err = g.err_def()
    safe = g.safe_def()
    hyp = f"(hsafe : {safe_name(g.k)} {FORMAT}{' ' + g.args() if g.args() else ''})" if safe else ""
    binder_text = " ".join(p for p in (f"({FORMAT} : Noether.Float.Format)", binders(func), hyp) if p)
    defs = [*emit_defs(func), *emit_float_defs(func)]
    if flat is not func:
        defs += [emit_def(flat).replace("@[noether_simp] ", "", 1), emit_float_def(flat)]
    defs += [err, *([safe] if safe else [])]
    return ErrorBoundTheorem(binder_text, g.conclusion(), tuple(defs), g.proof())

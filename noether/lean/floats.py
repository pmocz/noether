"""Float theorems: a kernel's claims restated for its float semantics, with their proofs.

``emit.emit_float_def`` gives each kernel ``k`` a float semantics ``k_fl fmt``: the same
let-chain, with every operation IEEE rounds wrapped in ``fl fmt`` (or ``fmt.rnd`` for a
scalar). A float theorem is a property of ``k_fl fmt``, for every ``fmt : Noether.Float.Format``
and for inputs that are floats of that format.

Two kinds of claim come out of a real one.

* A pointwise order claim (``Preserves``, ``Bounded``, an order ``Custom``) keeps its statement.
  Rounding is monotone and leaves floats where they are, so a bound that holds in the reals
  between floats often still holds; the proof follows each rounding with
  ``Format.rnd_le``/``Format.le_rnd`` against the floats around it.
* A conservation claim (``Conserves`` with ``sum``) becomes a bound on the drift,
  ``|sum (k_fl fmt x) - sum x| ≤ k_fl_roundoff fmt x``. The bound is computed here: the sum is
  followed back through the kernel, and each rounding enters with the weight the sum gives its
  result. A rounding whose result the sum cancels (the flux both neighbours read after a
  ``roll``) costs nothing; an add or subtract of floats costs ``u`` times the size of its result;
  a multiply, divide or square root also ``eta`` per element, for underflow.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

from ..errors import NoetherError
from ..ir.registry import lookup
from ..ir.core import Call, Expr, Func, Lit, Prim, Tup, Var
from ..spec.prop import Compare
from ..spec.trace import Obligation
from .emit import (
    FORMAT,
    INDENT,
    ROUNDED_OPS,
    binders,
    emit_expr,
    emit_float_def,
    float_name,
    float_semantics,
    lean_type,
)

#: Rounded operations whose error has no underflow term: an add or subtract of two floats.
_EXACT_ON_FLOATS = frozenset({"add", "sub"})


class FloatUnsupported(NoetherError):
    pass


def roundoff_name(kernel: str) -> str:
    return f"{float_name(kernel)}_roundoff"


def _rounds(e: Expr) -> bool:
    if not isinstance(e, Prim):
        return False
    if e.op in ROUNDED_OPS:
        return True
    return e.op == "integer_pow" and e.params.get("y") == 2


def _is_real(v: Var) -> bool:
    return v.ty.dtype == "real"


# --------------------------------------------------------------------------
# Hypotheses: the inputs are floats
# --------------------------------------------------------------------------


def rep_binders(func: Func, only: set[str] | None = None) -> str:
    """``hrep_x``: each real input of the theorem (or each in ``only``) is a float of the
    format."""
    parts = []
    for p in func.params:
        if not _is_real(p) or p.ty.dtype == "tuple":
            continue
        if only is not None and p.name not in only:
            continue
        kind = "Noether.Float.RepT" if p.ty.rank else "Noether.Float.Format.Rep"
        parts.append(f"(hrep_{p.name} : {kind} {FORMAT} {p.name})")
    return " ".join(parts)


class _Reps:
    """Proof terms that a value of a kernel's float semantics is a float."""

    def __init__(self, func: Func):
        self.params = {p.name for p in func.params}
        self.bound = {b.var.name: b.value for b in func.body}
        #: The inputs whose ``hrep_`` hypothesis a term used.
        self.used: set[str] = set()

    def term(self, e: Expr) -> str:
        tensor = bool(e.ty.rank)
        if isinstance(e, Var):
            if e.name in self.params:
                self.used.add(e.name)
                return f"hrep_{e.name}"
            value = self.bound.get(e.name)
            if value is None:
                raise FloatUnsupported(f"no definition of {e.name} to show it is a float")
            if _rounds(value):
                return self._rounded(tensor)
            return self.term(value)
        if isinstance(e, Lit):
            if float(e.value) == 0.0:
                return f"(Noether.Float.Format.rep_zero {FORMAT})"
            return self._rounded(False)
        if _rounds(e):
            return self._rounded(tensor)
        if isinstance(e, Prim):
            if e.op == "replicate":
                return f"(Noether.Float.repT_replicate {self.term(e.args[0])})"
            if e.op == "roll" and tensor:
                shift = f"({e.params['shift']} : ℤ)"
                if e.params.get("rank", 1) == 1:
                    return f"(Noether.Float.repT_roll {self.term(e.args[0])} {shift})"
                axis = e.params["axis"]
                if axis in (0, 1):
                    return f"(Noether.Float.repT_roll{axis} {self.term(e.args[0])} {shift})"
            if e.op == "neg":
                inner = self.term(e.args[0])
                if tensor:
                    return f"(Noether.Float.repT_map_neg {inner})"
                return f"(Noether.Float.Format.Rep.neg {inner})"
        raise FloatUnsupported(
            f"cannot show that {e} is a float: the drift bound needs the operands of each add "
            "and subtract to be floats, which inputs, rounded results, rolls, negations and "
            "broadcast floats are"
        )

    @staticmethod
    def _rounded(tensor: bool) -> str:
        if tensor:
            return f"(Noether.Float.repT_fl {FORMAT} _)"
        return f"(Noether.Float.Format.rep_rnd {FORMAT} _)"


# --------------------------------------------------------------------------
# Weights: symbolic coefficients, polynomials in scalar Lean terms
# --------------------------------------------------------------------------

Mono = tuple[str, ...]
Weight = dict[Mono, Fraction]


def _w(c: Fraction | int = 1, atoms: Iterable[str] = ()) -> Weight:
    return {tuple(sorted(atoms)): Fraction(c)}


def _add(a: Weight, b: Weight) -> Weight:
    out = dict(a)
    for m, c in b.items():
        out[m] = out.get(m, Fraction(0)) + c
        if out[m] == 0:
            del out[m]
    return out


def _scale(a: Weight, c: Fraction | int = 1, atom: str | None = None) -> Weight:
    out: Weight = {}
    for m, k in a.items():
        mono = tuple(sorted((*m, atom))) if atom is not None else m
        out[mono] = out.get(mono, Fraction(0)) + k * c
    return {m: k for m, k in out.items() if k != 0}


def _frac(c: Fraction) -> str:
    if c.denominator == 1:
        return f"({c.numerator} : ℝ)"
    return f"(({c.numerator} : ℝ) / {c.denominator})"


def _w_text(w: Weight) -> str:
    if not w:
        return "(0 : ℝ)"
    terms = []
    for mono, c in sorted(w.items()):
        if not mono:
            terms.append(_frac(c))
        elif abs(c) == 1:
            body = " * ".join(mono)
            terms.append(body if c > 0 else f"-({body})" if len(mono) > 1 else f"-{body}")
        else:
            terms.append(" * ".join([_frac(c), *mono]))
    if len(terms) == 1 and (" " not in terms[0] or terms[0].startswith("(")):
        return terms[0]
    return "(" + " + ".join(terms) + ")"


def _is_unit(w: Weight) -> bool:
    return len(w) == 1 and () in w and abs(w[()]) == 1


# --------------------------------------------------------------------------
# The drift bound of a conservation claim
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Site:
    """One rounding the sum sees: ``var = fl (expr)``, entering the sum with ``weight``."""

    var: Var
    expr: Prim
    weight: Weight


@dataclass(frozen=True)
class Drift:
    kernel: Func
    of: Var
    sites: tuple[Site, ...]


def _scalar_factor(e: Prim, bound: dict[str, Expr]) -> tuple[int, str] | None:
    """For ``replicate s * x`` (or ``x * replicate s``), the operand index of ``x`` and the
    Lean text of ``s``."""
    for i, a in enumerate(e.args):
        r = a
        while isinstance(r, Var) and r.name in bound and not _rounds(bound[r.name]):
            r = bound[r.name]
        if isinstance(r, Prim) and r.op == "replicate" and not r.args[0].ty.rank:
            with float_semantics(body=True):
                return 1 - i, emit_expr(r.args[0])
    return None


def analyse_drift(kernel: Func, of: Var) -> Drift:
    """The roundings of ``kernel``'s result that its sum sees, each with its weight.

    Walks the let-chain backwards from the result, carrying each value's weight in the sum:
    an add passes its weight to both operands, a subtract negates it for the second, a roll
    passes it through, a scaling by a scalar multiplies it. A rounding with nonzero weight is
    a site. What is left on the inputs is the exact identity, and must be weight 1 on ``of``
    and 0 elsewhere: otherwise the kernel does not conserve ``sum`` even in the reals.
    """
    bound = {b.var.name: b.value for b in kernel.body}
    weights: dict[str, Weight] = {}

    def spread(e: Expr, w: Weight, root: bool = False) -> None:
        if not w:
            return
        if isinstance(e, Var):
            weights[e.name] = _add(weights.get(e.name, {}), w)
            return
        if not isinstance(e, Prim):
            raise FloatUnsupported(f"the drift bound cannot follow the sum into {e}")
        if _rounds(e) and not root:
            raise FloatUnsupported(
                f"{e.op} is nested inside another operation; the drift bound needs each "
                "rounded operation bound to its own name, as JAX traces it"
            )
        if e.op == "add":
            spread(e.args[0], w)
            spread(e.args[1], w)
        elif e.op == "sub":
            spread(e.args[0], w)
            spread(e.args[1], _scale(w, -1))
        elif e.op == "neg":
            spread(e.args[0], _scale(w, -1))
        elif e.op in ("roll", "identity"):
            spread(e.args[0], w)
        elif e.op == "mul" and (f := _scalar_factor(e, bound)) is not None:
            i, s = f
            spread(e.args[i], _scale(w, 1, s))
        elif e.op == "div" and (f := _scalar_factor(e, bound)) is not None and f[0] == 0:
            spread(e.args[0], _scale(w, 1, f"({f[1]})⁻¹"))
        else:
            raise FloatUnsupported(
                f"the drift bound follows the sum through +, -, negation, roll and scaling "
                f"by a scalar; it reaches {e.op} with a nonzero weight"
            )

    if isinstance(kernel.result, Var):
        weights[kernel.result.name] = _w()
    else:
        if _rounds(kernel.result):
            raise FloatUnsupported("the kernel's result is a rounded expression; bind it")
        spread(kernel.result, _w())

    sites: list[Site] = []
    for b in reversed(kernel.body):
        w = weights.pop(b.var.name, {})
        if not w or not b.var.ty.rank:
            continue
        if _rounds(b.value):
            sites.append(Site(b.var, b.value, w))
        spread(b.value, w, root=True)

    params = {p.name for p in kernel.params}
    for name, w in weights.items():
        if name not in params:
            raise FloatUnsupported(f"weight left on {name}, which is not an input")
    rest = {k: v for k, v in weights.items() if k != of.name}
    if weights.get(of.name) != _w() or any(rest.values()):
        raise FloatUnsupported(
            f"the sum of {kernel.name}'s result is not the sum of {of.name} plus roundings: "
            "the kernel does not conserve it even in the reals"
        )
    return Drift(kernel, of, tuple(reversed(sites)))


def _sum(text: str, ty) -> str:
    return f"Tensor.sum ({text} : {lean_type(ty)})"


def _site_expr(site: Site) -> str:
    """The exact operation a site rounds, in the float semantics' own terms."""
    e = site.expr
    with float_semantics(body=True):
        args = [emit_expr(a) for a in e.args]
    params = {
        **e.params,
        "_scalar": False,
        "_rank": e.ty.rank,
        "_arg_dtypes": tuple(a.ty.dtype for a in e.args),
    }
    return lookup(e.op).lean(args, params)


def _site_bound(site: Site) -> str:
    e = _site_expr(site)
    ty = lean_type(site.var.ty)
    err = f"{FORMAT}.u * Noether.Float.asum ({e} : {ty})"
    if site.expr.op in _EXACT_ON_FLOATS:
        return err
    return f"{err} + (Fintype.card (Idx {ty.removeprefix('Tensor ')}) : ℝ) * {FORMAT}.eta"


def _site_proof(site: Site, reps: _Reps) -> str:
    op = site.expr.op
    if op in _EXACT_ON_FLOATS:
        a, b = (reps.term(x) for x in site.expr.args)
        return f"Noether.Float.err_fl_{op} {FORMAT} {a} {b}"
    return f"Noether.Float.err_fl {FORMAT} _"


def _needed(k: Func, exprs: list[Expr]) -> set[str]:
    """The let-bound names ``exprs`` read, directly or through other lets."""
    from ..ir.core import walk

    bound = {b.var.name: b.value for b in k.body}
    out: set[str] = set()
    todo = list(exprs)
    while todo:
        for node in walk(todo.pop()):
            if isinstance(node, Var) and node.name in bound and node.name not in out:
                out.add(node.name)
                todo.append(bound[node.name])
    return out


def roundoff_def(d: Drift) -> str:
    """``k_fl_roundoff fmt x``: the drift bound, under the float semantics' own let-chain, so
    that the proof sees the same intermediate values."""
    k = d.kernel
    head = f"noncomputable def {roundoff_name(k.name)} ({FORMAT} : Noether.Float.Format) "
    head += f"{binders(k)} : ℝ :="
    lines = [head]
    needed = _needed(k, [s.expr for s in d.sites])
    body = emit_float_def(k).split("\n")[1:-1]
    lines.extend(line for b, line in zip(k.body, body) if b.var.name in needed)
    # Right-nested, the shape the proof's chain of `abs_wsum_step` builds.
    text, nested = "", False
    for s in reversed(d.sites):
        b = _site_bound(s)
        if not _is_unit(s.weight):
            term = f"|{_w_text(s.weight)}| * ({b})"
        else:
            term = f"({b})" if " + " in b else b
        if not text:
            text = term
        else:
            text, nested = (f"{term} + ({text})" if nested else f"{term} + {text}"), True
    lines.append(INDENT + (text or "0"))
    return "\n".join(lines)


def drift_conclusion(d: Drift, call: Call) -> str:
    with float_semantics():
        args = " ".join(emit_expr(a) for a in call.args)
    k = d.kernel.name
    out = f"({float_name(k)} {FORMAT} {args})"
    return (
        f"|{_sum(out, d.kernel.ty)} - {_sum(d.of.name, d.of.ty)}| ≤ "
        f"{roundoff_name(k)} {FORMAT} {args}"
    )


def drift_proof(d: Drift) -> tuple[str, set[str]]:
    """The proof, and the inputs it needs to be floats."""
    k = d.kernel
    reps = _Reps(k)
    names = " ".join(b.var.name for b in k.body)
    lines = [f"unfold {float_name(k.name)} {roundoff_name(k.name)}"]
    if names:
        lines.append(f"extract_lets {names}")
    for i, s in enumerate(d.sites):
        e = _site_expr(s)
        lines.append(
            f"have e{i} : |{_sum(s.var.name, s.var.ty)} - {_sum(e, s.var.ty)}| ≤ "
            f"{_site_bound(s)} := {_site_proof(s, reps)}"
        )
    with float_semantics(body=True):
        out = emit_expr(k.result)
    lemmas = _identity_lemmas(d)
    lines.append(
        f"have hid : {_sum(out, k.ty)} - {_sum(d.of.name, d.of.ty)} = {_nest(d)} := by"
    )
    lines.append(f"{INDENT}simp only [{', '.join(lemmas)}]")
    lines.append(f"{INDENT}ring")
    lines.append("rw [hid]")
    if not d.sites:
        lines.append("simp")
        return ("\n" + INDENT).join(lines), reps.used
    chain = "Noether.Float.abs_wsum_nil"
    for i in reversed(range(len(d.sites))):
        chain = f"(Noether.Float.abs_wsum_step e{i} {chain})"
    lines.append(f"refine {chain}.trans (le_of_eq ?_)")
    units = [s.weight[()] for s in d.sites if _is_unit(s.weight)]
    tidy = (["abs_neg"] if -1 in units else []) + (["abs_one", "one_mul"] if units else [])
    lines.append(f"simp only [{', '.join([*tidy, 'add_zero'])}]")
    return ("\n" + INDENT).join(lines), reps.used


def _identity_lemmas(d: Drift) -> list[str]:
    """What ``simp only`` needs to turn the exact identity into one ``ring`` closes: the exact
    values it reads, unfolded, and the sum lemma of each operation it then meets. Only those,
    so that the generated proof carries no unused simp argument."""
    k = d.kernel
    bound = {b.var.name: b.value for b in k.body}
    unfold: list[str] = []
    ops: set[str] = set()

    def visit(e: Expr, top: bool) -> None:
        if isinstance(e, Var):
            v = bound.get(e.name)
            if v is not None and e.ty.rank and not _rounds(v):
                if e.name not in unfold:
                    unfold.append(e.name)
                    visit(v, True)
            return
        if isinstance(e, Prim) and e.ty.rank:
            if e.op == "roll":
                rank, axis = e.params.get("rank", 1), e.params.get("axis", 0)
                ops.add("Tensor.sum_roll" if rank == 1 else f"Tensor.sum_roll{axis}")
            elif e.op == "neg":
                ops.add("Tensor.sum_map_neg")
            elif e.op in ("add", "sub"):
                ops.add(f"Tensor.sum_{e.op}")
            elif e.op == "mul":
                f = _scalar_factor(e, bound)
                if f is not None:
                    ops.add("Tensor.sum_replicate_mul" if f[0] == 1 else "Tensor.sum_mul_replicate")
            elif e.op == "div":
                ops.add("Tensor.sum_div_replicate")
            for a in e.args:
                if a.ty.rank:
                    visit(a, False)

    visit(k.result, True)
    for s in d.sites:
        visit(s.expr, True)
    return [*sorted(unfold, key=lambda n: list(bound).index(n)), *sorted(ops)]


def _nest(d: Drift) -> str:
    """``w0 * E0 + (w1 * E1 + (... + 0))``: the shape ``abs_wsum_step`` peels."""
    text = "0"
    for s in reversed(d.sites):
        err = f"({_sum(s.var.name, s.var.ty)} - {_sum(_site_expr(s), s.var.ty)})"
        text = f"{_w_text(s.weight)} * {err} + ({text})"
    return text


# --------------------------------------------------------------------------
# Pointwise order claims
# --------------------------------------------------------------------------


def _prop_names(p) -> set[str]:
    """The program variables a proposition mentions."""
    from ..ir.core import free_vars
    from ..spec.prop import Indexed
    from ..spec.prop import walk as walk_prop

    out: set[str] = set()
    for q in walk_prop(p):
        for leaf in q.leaves():
            if isinstance(leaf, Indexed):
                leaf = leaf.array
            if isinstance(leaf, Expr):
                out |= free_vars(leaf)
    return out


def _call_only(p) -> set[str]:
    """Names the proposition mentions only as arguments of a call."""
    from ..ir.core import free_vars, walk
    from ..spec.prop import Indexed
    from ..spec.prop import walk as walk_prop

    inside: set[str] = set()
    outside: set[str] = set()
    for q in walk_prop(p):
        for leaf in q.leaves():
            if isinstance(leaf, Indexed):
                leaf = leaf.array
            if not isinstance(leaf, Expr):
                continue
            calls = [n for n in walk(leaf) if isinstance(n, Call)]
            for c in calls:
                for a in c.args:
                    inside |= free_vars(a)
            if not calls:
                outside |= free_vars(leaf)
    return inside - outside


def _single_call(obligation: Obligation) -> Call:
    from ..ir.core import walk
    from ..spec.prop import walk as walk_prop

    calls = []
    for q in walk_prop(obligation.conclusion):
        for leaf in q.leaves():
            leaf = getattr(leaf, "array", leaf)
            if isinstance(leaf, Expr):
                calls += [n for n in walk(leaf) if isinstance(n, Call)]
    if len({c.func.name for c in calls}) != 1 or any(c != calls[0] for c in calls):
        raise FloatUnsupported(
            "a float order claim needs its conclusion to be about one call of one kernel"
        )
    call = calls[0]
    for p, a in zip(call.func.params, call.args):
        if not (isinstance(a, Var) and a.name == p.name):
            raise FloatUnsupported(
                f"{call.func.name} is called with {a} for its parameter {p.name}; a float "
                "order claim needs the kernel's inputs passed straight through"
            )
    return call


class _Pointwise:
    """The kernel's values at one index ``i``, as reals, and what is known about them."""

    def __init__(self, k: Func):
        self.k = k
        self.bound = {b.var.name: b.value for b in k.body}
        self.params = {p.name: p for p in k.params}

    def text(self, e: Expr) -> str:
        """``e`` at index ``i``, for an elementwise expression of the float semantics."""
        if isinstance(e, Var):
            return f"{e.name} i" if e.ty.rank else e.name
        if isinstance(e, Lit):
            with float_semantics(body=True):
                return emit_expr(e)
        if isinstance(e, Prim):
            a = [self.text(x) for x in e.args]
            if e.op in ("add", "sub", "mul", "div"):
                sym = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[e.op]
                return f"({a[0]} {sym} {a[1]})"
            if e.op == "replicate":
                return a[0]
            if e.op == "neg":
                return f"(-{a[0]})"
            if e.op == "integer_pow" and e.params.get("y") == 2:
                return f"({a[0]} * {a[0]})"
            if e.op in ("max", "min"):
                return f"({e.op} {a[0]} {a[1]})"
        raise FloatUnsupported(
            f"{e} is not elementwise: a float order proof reads each value at one index, and "
            "needs every roll bound to its own name, as JAX traces it"
        )

    def atoms(self, e: Expr) -> list[Var]:
        """The named values ``e`` reads at index ``i``."""
        from ..ir.core import walk

        out: list[Var] = []
        for n in walk(e):
            if isinstance(n, Var) and n not in out:
                out.append(n)
        return out


def order_proof(obligation: Obligation) -> str:
    """Follow each rounding with the floats around it.

    At an index ``i`` every value of the float semantics is a real. A rounded value
    ``t = rnd e`` lies between the floats that bound ``e``: if ``a ≤ e`` for a float ``a`` then
    ``a ≤ t`` (``Format.le_rnd``), and if ``e ≤ b`` then ``t ≤ b`` (``Format.rnd_le``). The
    candidates are 0, the floats ``e`` reads, and the scalars of the claim; each is tried
    both ways with ``nlinarith``, and kept where it holds. The sign of a value a later
    product reads is split on, since a product's bounds depend on it.
    """
    call = _single_call(obligation)
    k = call.func
    pw = _Pointwise(k)
    bound = pw.bound
    params = pw.params

    # Reads of each input: the input itself, and the rolls of it the kernel names.
    origin: dict[str, str] = {p: p for p, v in params.items() if v.ty.rank}
    for b in k.body:
        v = b.value
        if isinstance(v, Prim) and v.op == "roll" and isinstance(v.args[0], Var):
            src = origin.get(v.args[0].name)
            if src is not None:
                origin[b.var.name] = src

    lines = [f"rw [{float_name(k.name)}]"]
    names = " ".join(b.var.name for b in k.body)
    if names:
        lines.append(f"extract_lets {names}")
    # Hypotheses about an input, restated for each roll of it.
    from .emit import renamed
    from .theorem import emit_prop

    from ..spec.prop import Pointwise
    from ..spec.prop import walk as walk_prop

    def sign_defs(p) -> set[str]:
        return {
            "Tensor.Pos" if q.kind == "positive" else "Tensor.Nonneg"
            for q in walk_prop(p) if isinstance(q, Pointwise)
        }

    defs = sign_defs(obligation.conclusion)
    where = ["⊢"] if defs else []
    for j, h in enumerate(obligation.hypotheses):
        if sign_defs(h):
            defs |= sign_defs(h)
            where.insert(0, f"hyp{j}")
    if defs:
        lines.append(f"unfold {' '.join(sorted(defs))} at {' '.join(where)}")
    pointwise_hyps: list[str] = []
    for j, h in enumerate(obligation.hypotheses):
        mentioned = _prop_names(h) & set(params)
        tensors = [n for n in mentioned if params[n].ty.rank]
        if len(tensors) != 1 or mentioned - set(tensors) - {
            n for n in mentioned if not params[n].ty.rank
        }:
            continue
        (src,) = tensors
        pointwise_hyps.append(f"hyp{j}")
        for var, o in origin.items():
            if o != src or var == src:
                continue
            with float_semantics(), renamed({src: var}):
                stmt = emit_prop(h)
            for d in ("Tensor.Nonneg", "Tensor.Pos"):
                sign = "0 ≤" if d == "Tensor.Nonneg" else "0 <"
                stmt = re.sub(rf"{re.escape(d)} (\S+)", rf"∀ i0, {sign} \1 i0", stmt)
            lines.append(f"have hyp{j}_{var} : {stmt} := fun j => hyp{j} _")
            pointwise_hyps.append(f"hyp{j}_{var}")
    lines.append("intro i")
    head = len(lines)
    for h in pointwise_hyps:
        lines.append(f"have := {h} i")

    rep_of: dict[str, str] = {}
    for var in origin:
        rep_of[var] = f"r_{var}"
        lines.append(f"have r_{var} : {FORMAT}.Rep ({var} i) := hrep_{origin[var]} _")
    for p, v in params.items():
        if not v.ty.rank and v.ty.dtype == "real":
            rep_of[p] = f"hrep_{p}"

    # The scalars the claim itself compares with (`lo`, `hi`), not those it passes to the call.
    claim_scalars = [
        n for n in sorted(_prop_names(obligation.conclusion) - _call_only(obligation.conclusion))
        if n in params and not params[n].ty.rank
    ]
    multiplied: set[str] = set()
    for b in k.body:
        if isinstance(b.value, Prim) and b.value.op in ("mul", "div", "integer_pow"):
            multiplied |= {a.name for a in pw.atoms(b.value) if isinstance(a, Var)}

    def val(n: str) -> str:
        return f"{n} i" if (n in bound and bound[n].ty.rank) or (
            n in params and params[n].ty.rank
        ) else n

    def each(tac: str) -> str:
        return f"all_goals {tac}"

    for b in k.body:
        v, name = b.value, b.var.name
        if b.var.ty.rank and isinstance(v, Prim) and v.op == "roll":
            continue
        if not _rounds(v):
            if isinstance(v, Prim) and v.op == "neg" and isinstance(v.args[0], Var):
                lines.append(f"have d_{name} : {val(name)} = {pw.text(v)} := rfl")
                inner = rep_of.get(v.args[0].name)
                if inner is not None:
                    rep_of[name] = f"r_{name}"
                    lines.append(
                        f"have r_{name} : {FORMAT}.Rep ({val(name)}) := "
                        f"Noether.Float.Format.Rep.neg {inner}"
                    )
                continue
            raise FloatUnsupported(
                f"{name} = {v}: a float order proof follows +, -, *, /, negation and rolls"
            )
        lines.append(f"have d_{name} : {val(name)} = {FORMAT}.rnd {pw.text(v)} := rfl")
        cands = ["0"] + [
            a.name for a in pw.atoms(v) if isinstance(a, Var) and a.name in rep_of
        ] + [c for c in claim_scalars if c in rep_of]
        seen: list[str] = []
        for c in cands:
            if c in seen:
                continue
            seen.append(c)
            r = f"(Noether.Float.Format.rep_zero {FORMAT})" if c == "0" else rep_of[c]
            x = "(0 : ℝ)" if c == "0" else val(c)
            solve = "first | linarith | nlinarith"
            lines.append(each(
                f"try have : {x} ≤ {val(name)} := by "
                f"rw [d_{name}]; exact Noether.Float.Format.le_rnd (by {solve}) {r}"
            ))
            lines.append(each(
                f"try have : {val(name)} ≤ {x} := by "
                f"rw [d_{name}]; exact Noether.Float.Format.rnd_le (by {solve}) {r}"
            ))
        rep_of[name] = f"r_{name}"
        lines.append(f"have r_{name} : {FORMAT}.Rep ({val(name)}) := {FORMAT}.rep_rnd _")
        if name in multiplied:
            lines.append(each(f"rcases le_total 0 ({val(name)}) with s_{name} | s_{name}"))
    lines.append("first | assumption | linarith | (constructor <;> linarith) | nlinarith")
    # After the first split there are several goals; every step applies to each.
    lines[head:] = [ln if ln.startswith("all_goals ") else each(ln) for ln in lines[head:]]
    return ("\n" + INDENT).join(lines)


# --------------------------------------------------------------------------
# Equations: symmetries
# --------------------------------------------------------------------------

#: What moves a reflection or a shift through a float kernel to its inputs.
_PUSH = (
    "Noether.Float.rev_fl", "Tensor.rev_add", "Tensor.rev_sub", "Tensor.rev_mul",
    "Tensor.rev_div", "Tensor.rev_neg", "Tensor.rev_map", "Tensor.rev_replicate",
    "Tensor.rev_roll", "Tensor.rev_rev",
)


def equation_proof(obligation: Obligation) -> str:
    """Unfold every kernel on both sides, push the symmetry down to the inputs, and compare
    each rounded operation's arguments up to the algebra of the reals.

    ``ring_nf`` puts the argument of every ``fl`` in a normal form; two roundings of the same
    real are the same float. So the proof succeeds when the two sides round the same reals in
    the same nesting, which is when the program is written symmetrically.
    """
    from ..ir.core import walk
    from ..spec.prop import walk as walk_prop

    kernels: list[str] = []
    for q in walk_prop(obligation.conclusion):
        for leaf in q.leaves():
            leaf = getattr(leaf, "array", leaf)
            if isinstance(leaf, Expr):
                for n in walk(leaf):
                    if isinstance(n, Call) and float_name(n.func.name) not in kernels:
                        kernels.append(float_name(n.func.name))
    for f in obligation.func.all_funcs():
        if f is not obligation.func and float_name(f.name) not in kernels:
            kernels.append(float_name(f.name))
    return ("\n" + INDENT).join([
        f"simp only [{', '.join([*kernels, *_PUSH])}]",
        "ring_nf",
    ])


# --------------------------------------------------------------------------
# Conservation claims
# --------------------------------------------------------------------------


def _total_sum(e: Expr) -> Expr | None:
    if isinstance(e, Prim) and e.op == "sum" and e.args:
        a = e.args[0]
        axes = e.params.get("axes")
        if axes is None or tuple(sorted(axes)) == tuple(range(a.ty.rank)):
            return a
    return None


def conservation_drift(obligation: Obligation) -> tuple[Drift, Call]:
    c = obligation.conclusion
    if not (isinstance(c, Compare) and c.op == "="):
        raise FloatUnsupported("a float conservation claim needs `sum(f(x)) = sum(x)`")
    out, inp = _total_sum(c.lhs), _total_sum(c.rhs)
    if not isinstance(out, Call) or not isinstance(inp, Var):
        raise FloatUnsupported(
            "a float conservation claim needs the total sum of a kernel's single output and "
            "the total sum of an input"
        )
    kernel = out.func
    try:
        pos = next(i for i, a in enumerate(out.args) if a == inp)
    except StopIteration:
        raise FloatUnsupported(f"{inp.name} is not passed to {kernel.name}") from None
    for p, a in zip(kernel.params, out.args):
        if not (isinstance(a, Var) and a.name == p.name):
            raise FloatUnsupported(
                f"{kernel.name} is called with {a} for its parameter {p.name}; a float "
                "conservation claim needs the kernel's inputs passed straight through"
            )
    return analyse_drift(kernel, kernel.params[pos]), out


__all__ = [
    "Drift",
    "FloatUnsupported",
    "Site",
    "analyse_drift",
    "conservation_drift",
    "drift_conclusion",
    "drift_proof",
    "equation_proof",
    "order_proof",
    "rep_binders",
    "roundoff_def",
    "roundoff_name",
]


# --------------------------------------------------------------------------
# Mirror symmetry of several fields
# --------------------------------------------------------------------------

MIR = "Noether.Float.mir"


@dataclass
class _Image:
    """What the mirrored run computes for one value of the original run.

    ``kind`` is ``"mir"``: the value is ``mir keeps d of_`` of the original value ``of_``, by
    ``proof``; ``"same"``: a scalar both runs compute alike; ``"rep"``: a constant tensor,
    its own mirror at every shift; ``"plain"``: a tensor input the mirror leaves alone.
    """

    kind: str
    keeps: bool = True
    d: int = 0
    of_: str = ""
    proof: str = ""


class MirrorBroken(FloatUnsupported):
    """The kernel does not compute the mirror of its result on mirrored data."""


def _mir_text(keeps: bool, d: int, of_: str) -> str:
    return f"{MIR} {'true' if keeps else 'false'} ({d}) {of_}"


def mirror_statement(func: Func, signs: tuple[tuple[str, bool], ...]) -> str:
    """``k_fl fmt (g x) = g (k_fl fmt x)``: the kernel's float definition, run on the
    reflected fields, returns its results reflected the same way."""
    keeps = dict(signs)
    outs = func.result.elts if isinstance(func.result, Tup) else (func.result,)
    if len(outs) != len(signs):
        raise FloatUnsupported(
            f"{func.name} returns {len(outs)} field(s) but the mirror moves {len(signs)}"
        )

    def moved(name: str, sign: bool) -> str:
        return f"(Tensor.rev {name})" if sign else f"(-(Tensor.rev {name}))"

    args = " ".join(moved(p.name, keeps[p.name]) if p.name in keeps else p.name for p in func.params)
    call = f"({float_name(func.name)} {FORMAT} {' '.join(p.name for p in func.params)})"
    k = len(outs)
    projs = [".2" * i + (".1" if i < k - 1 else "") for i in range(k)] if k > 1 else [""]
    rhs = [moved(f"{call}{pr}", sign) for pr, (_, sign) in zip(projs, signs)]
    right = rhs[0] if k == 1 else "(" + ", ".join(rhs) + ")"
    return f"{float_name(func.name)} {FORMAT} {args} =\n{INDENT}{INDENT}{INDENT}{right}"


def mirror_proof(func: Func, signs: tuple[tuple[str, bool], ...]) -> str:
    """Chain one ``Noether.Float.mir`` lemma per binding of the kernel.

    Each value the mirrored run computes is shown to be the original run's value at the
    same binding, shifted by some ``d``, reflected, and negated or not. A two-sided
    operation, such as a face flux on its two cells, meets its arguments in the other order:
    it is matched with them swapped, where the operation allows it. When no lemma fits, the
    kernel is not mirror-symmetric in floats and the binding is named.
    """
    keeps = dict(signs)
    bound = {b.var.name: b.value for b in func.body}
    # Each original value as a shift of a root value that is not itself a shift.
    root: dict[str, tuple[str, int]] = {}
    chain: dict[str, list[str]] = {}
    images: dict[str, _Image] = {}
    lines: list[str] = []

    def mirrored(name: str) -> str:
        return f"{name}'" if name in bound else name

    for p in func.params:
        root[p.name], chain[p.name] = (p.name, 0), []
        if p.name in keeps:
            lemma = "of_rev" if keeps[p.name] else "of_neg_rev"
            images[p.name] = _Image("mir", keeps[p.name], 0, p.name, f"({MIR}.{lemma} {p.name})")
        elif p.ty.rank == 0:
            images[p.name] = _Image("same")
        else:
            images[p.name] = _Image("plain")

    def chain_proof(x: str) -> str:
        r, c = root[x]
        if x == r:
            return "(by simp only [Tensor.roll_zero])"
        return f"(by simp only [{', '.join(chain[x])}, Tensor.roll_roll, Tensor.roll_zero] <;> norm_num)"

    def image(e: Expr, where: str) -> _Image:
        if isinstance(e, Var):
            return images[e.name]
        if isinstance(e, Prim) and e.op == "replicate":
            if any(images[v.name].kind != "same" for v in _vars(e)):
                raise MirrorBroken(f"{where}: a constant built from a field")
            return _Image("rep")
        if isinstance(e, Lit) and e.ty.rank == 0:
            return _Image("same")
        raise FloatUnsupported(f"{where}: the mirror proof cannot follow {e}")

    def against(img: _Image, target: str, d: int) -> str:
        """``img``'s proof, restated against the original value ``target`` at shift ``d``."""
        if img.kind == "rep":
            return f"({MIR}.replicate rfl ({d}))"
        if img.of_ == target and img.d == d:
            return img.proof
        r, c_from = root[img.of_]
        _, c_to = root[target]
        return (
            f"({img.proof}.trans ({MIR}.shift (R := {r}) (kX := {c_from}) (kY := {c_to}) "
            f"{chain_proof(img.of_)} {chain_proof(target)} (by norm_num)))"
        )

    def canon(img: _Image) -> tuple[str, int]:
        r, c = root[img.of_]
        return r, c + img.d

    def arg_name(e: Expr, where: str) -> str:
        if isinstance(e, Var):
            return e.name
        raise FloatUnsupported(f"{where}: the mirror proof needs each argument bound to a name")

    try:
        final = _mirror_chain(func, signs, keeps, bound, root, chain, images, lines, mirrored,
                              chain_proof, image, against, canon, arg_name)
    except MirrorBroken as exc:
        # Lean is told why, at the binding where it breaks: the claim fails there.
        final = None
        lines.append("fail " + _lean_string(str(exc)))
    names = [mirrored(b.var.name) for b in func.body] + [b.var.name for b in func.body]
    head = [f"unfold {float_name(func.name)}"]
    if func.body:
        head.append(f"extract_lets -merge {' '.join(names)}")
    tail = [f"exact {final}"] if final else []
    return ("\n" + INDENT).join([*head, *lines, *tail])


def _lean_string(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ") + '"'


def _mirror_chain(func, signs, keeps, bound, root, chain, images, lines, mirrored, chain_proof,
                  image, against, canon, arg_name) -> str:
    seen: dict[tuple, str] = {}
    for b in func.body:
        name, e = b.var.name, b.value
        where = f"{func.name}: {name} = {e}"
        if b.var.ty.rank == 0:
            if any(images[v.name].kind != "same" for v in _vars(e)):
                raise FloatUnsupported(f"{where}: a scalar computed from a field (a reduction)")
            images[name] = _Image("same")
            continue
        if not isinstance(e, Prim):
            raise FloatUnsupported(f"{where}: the mirror proof cannot follow it")
        if e.op == "replicate":
            images[name] = image(e, where)
            continue
        args = [image(a, where) for a in e.args]
        if any(a.kind == "plain" for a in args):
            raise MirrorBroken(f"{where}: reads a tensor input the mirror leaves alone")
        if e.op == "roll":
            if e.params.get("rank", 1) != 1:
                raise FloatUnsupported(f"{where}: a roll along an axis of a grid")
            x = arg_name(e.args[0], where)
            k = int(e.params["shift"])
            (a,) = args
            r, c = root[x]
            root[name], chain[name] = (r, c + k), [name, *chain[x]]
            d = a.d + root[a.of_][1] - c - 2 * k
            images[name] = _Image("mir", a.keeps, d, name, f"h_{name}")
            proof = f"{MIR}.roll {against(a, x, a.d + root[a.of_][1] - c)} (by norm_num)"
        else:
            # A value computed twice, as `jnp.abs(u)` written twice, is one value: later
            # operations may meet either copy.
            key = (e.op, tuple(sorted(e.params.items())), tuple(str(a) for a in e.args))
            if key in seen:
                first = seen[key]
                root[name], chain[name] = (first, 0), [name, first]
            else:
                seen[key] = name
                root[name], chain[name] = (name, 0), []
            keeps_, d, proof = _mirror_step(e, args, against, canon, root, where)
            images[name] = _Image("mir", keeps_, d, name, f"h_{name}")
        lines.append(f"have h_{name} : {mirrored(name)} = {_mir_text(images[name].keeps, images[name].d, name)} :=")
        lines.append(f"{INDENT}{proof}")

    outs = func.result.elts if isinstance(func.result, Tup) else (func.result,)
    finals = []
    for out, (field, sign) in zip(outs, signs):
        if not isinstance(out, Var) or images[out.name].kind != "mir":
            raise MirrorBroken(f"{func.name}: result {out} is not a mirror of a computed value")
        img = images[out.name]
        if img.keeps != sign:
            raise MirrorBroken(
                f"{func.name}: on mirrored data its result for {field} comes out with the "
                f"{'same' if img.keeps else 'opposite'} sign, not the "
                f"{'same' if sign else 'opposite'} one"
            )
        if canon(img) != (root[out.name][0], root[out.name][1]):
            raise MirrorBroken(
                f"{func.name}: on mirrored data its result for {field} comes out shifted by "
                f"{canon(img)[1] - root[out.name][1]} cell(s): the scheme is lopsided"
            )
        lemma = "to_rev" if sign else "to_neg_rev"
        finals.append(f"({MIR}.{lemma} {against(img, out.name, 0)})")
    final = finals[-1]
    for f in reversed(finals[:-1]):
        final = f"(Prod.ext {f} {final})"
    return final


def _vars(e: Expr) -> list[Var]:
    from ..ir.core import walk

    return [n for n in walk(e) if isinstance(n, Var)]


def _mirror_step(e: Prim, args: list[_Image], against, canon, root, where: str):
    """The lemma for one pointwise operation, its arguments' images, and the sign and shift
    of its result's image."""
    names = [a.name if isinstance(a, Var) else None for a in e.args]
    op = e.op
    unary = {"abs": "abs", "neg": "neg", "sqrt": "sqrt"}
    if op in unary:
        (a,) = args
        if a.kind != "mir":
            raise FloatUnsupported(f"{where}: {op} of a constant")
        if op == "sqrt" and not a.keeps:
            raise MirrorBroken(f"{where}: the square root of a field that changes sign")
        x = names[0]
        d = canon(a)[1] - root[x][1]
        keeps = True if op == "abs" else a.keeps
        return keeps, d, f"{MIR}.{unary[op]} {against(a, x, d)}"
    if op not in ("add", "sub", "mul", "div", "max", "min"):
        raise FloatUnsupported(f"{where}: no mirror lemma for {op}")
    a, b = args
    if any(n is None for n, img in zip(names, args) if img.kind != "rep"):
        raise FloatUnsupported(f"{where}: the mirror proof needs each argument bound to a name")

    def sign_rule(sa: bool, sb: bool, swapped: bool) -> bool | None:
        if op in ("add", "sub"):
            if sa != sb:
                return None
            return (not sa) if (op == "sub" and swapped) else sa
        if op in ("mul", "div"):
            return sa == sb
        return True if (sa and sb) else None

    def shift_of(img: _Image, target: Expr) -> int | None:
        """The shift at which ``img`` mirrors the original argument ``target``."""
        if img.kind == "rep":
            return None
        if not isinstance(target, Var):
            return "x"  # type: ignore[return-value]
        r, c = canon(img)
        rt, ct = root[target.name]
        return c - ct if r == rt else "x"  # type: ignore[return-value]

    for swapped in (False, True):
        if swapped and op in ("div",):
            continue
        targets = (e.args[1], e.args[0]) if swapped else (e.args[0], e.args[1])
        if swapped and any(img.kind == "rep" for img in args):
            continue
        shifts = [shift_of(img, t) for img, t in zip(args, targets)]
        if "x" in shifts:
            continue
        known = {s for s in shifts if s is not None}
        if len(known) > 1:
            continue
        d = known.pop() if known else 0
        sa, sb = a.keeps, b.keeps
        keeps = sign_rule(sa, sb, swapped)
        if keeps is None:
            raise MirrorBroken(
                f"{where}: {op} of values that change sign differently on mirrored data"
            )
        if op == "mul" and swapped:
            keeps = sb == sa
        pa = against(a, targets[0].name if isinstance(targets[0], Var) else "", d)
        pb = against(b, targets[1].name if isinstance(targets[1], Var) else "", d)
        lemma = f"{op}_swap" if swapped else op
        if op in ("max", "min") and not (sa and sb):
            raise MirrorBroken(f"{where}: {op} of a field that changes sign")
        return keeps, d, f"{MIR}.{lemma} {pa} {pb}"
    seen = ", ".join(
        f"{t.name} reflected about cell {canon(img)[1] - root[t.name][1]}"
        for img, t in zip(args, e.args)
        if img.kind == "mir" and isinstance(t, Var) and canon(img)[0] == root[t.name][0]
    )
    raise MirrorBroken(
        f"{where}: on mirrored data this {op} meets its arguments at different cells "
        f"({seen or 'from different values'}), in either order; the scheme treats its two "
        "sides differently here"
    )

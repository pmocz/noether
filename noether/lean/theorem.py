"""Proof obligations -> Lean theorems.

Also where **side conditions** are handled.  Lean's `ℝ` is total: `x / 0 = 0`,
`Real.sqrt (-1) = 0`.  JAX is not.  Silently adopting Lean's junk values would
mean proving a theorem about a function that is not the one the user wrote, so
every partial operation contributes an explicit hypothesis to the theorem and a
line to the trust ledger.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from ..errors import NoetherError
from ..ir.core import Expr, Var, While, subst
from ..ir.guards import Site, sites
from ..spec.prop import (
    Accuracy,
    Compare,
    Conj,
    Disj,
    Exact,
    ForallIdx,
    HasDeriv,
    Implies,
    Indexed,
    Not,
    Pointwise,
    Prop,
)
from ..spec.trace import Obligation
from ..ir.from_jaxpr import _lean_name as lean_param
from .emit import (
    FORMAT,
    INDENT,
    binders,
    emit_def,
    emit_defs,
    emit_expr,
    emit_float_def,
    float_semantics,
    inline,
    lean_type,
    scan_parts,
    while_parts,
)


@dataclass(frozen=True)
class SideCondition:
    """A domain hypothesis forced onto a theorem by a partial operation."""

    name: str
    lean: str
    description: str


@dataclass(frozen=True)
class LeanTheorem:
    name: str
    statement: str
    defs: tuple[str, ...]
    side_conditions: tuple[SideCondition, ...]
    obligation: Obligation
    #: ``(definition, module)`` for each called kernel the statement sees only through the
    #: proved theorems in that module.
    uses: tuple[tuple[str, str], ...] = ()
    #: A proof script made with the statement, for a float theorem: Noether computed the
    #: bound, so it writes the proof that follows the same computation.
    tactic: str | None = None

    @property
    def statement_hash(self) -> str:
        return hashlib.sha256(self.statement.encode()).hexdigest()[:12]


# --------------------------------------------------------------------------
# Propositions
# --------------------------------------------------------------------------


def emit_prop(p: Prop) -> str:
    if isinstance(p, Compare):
        return _emit_compare(p)
    if isinstance(p, Conj):
        return " ∧ ".join(f"({emit_prop(q)})" for q in p.parts)
    if isinstance(p, Disj):
        return " ∨ ".join(f"({emit_prop(q)})" for q in p.parts)
    if isinstance(p, Implies):
        return f"({emit_prop(p.hyp)}) → ({emit_prop(p.concl)})"
    if isinstance(p, Not):
        return f"¬ ({emit_prop(p.inner)})"
    if isinstance(p, Pointwise):
        lean = {"nonneg": "Tensor.Nonneg", "positive": "Tensor.Pos"}[p.kind]
        return f"{lean} {_value(p.over)}"
    if isinstance(p, HasDeriv):
        # The binder shadows the theorem's parameter of the same name: the function varies it
        # alone, and the trailing name is the theorem's, the point of the derivative.
        w = lean_param(p.wrt)
        return f"HasDerivAt (fun {w} : ℝ => {_value(p.value)}) ({_value(p.deriv)}) {w}"
    if isinstance(p, Accuracy):
        # The samples are bound by the `fun`, not the theorem: the claim is about `f`.
        f, x, m = _accuracy_names(p)
        h = lean_param(p.step)
        names = " ".join(lean_param(k) for k, _ in p.samples)
        args = " ".join(f"({f} ({x} + {_value(s)} * {h}))" for _, s in p.samples)
        return (
            f"|(fun {names} : ℝ => {_value(p.value)}) {args} - iteratedDeriv {p.derivative} "
            f"{f} {x}| ≤ {_value(p.constant)} * {m} * {h} ^ {p.order}"
        )
    if isinstance(p, ForallIdx):
        if p._expanded is None or p.ivar is None:
            raise NoetherError("forall_idx was not expanded during tracing")
        return f"∀ {p.ivar.name}, {emit_prop(p._expanded)}"
    raise NoetherError(f"cannot emit proposition {type(p).__name__}")


def _accuracy_names(p: Accuracy) -> tuple[str, str, str]:
    """Names for the function, the point and the derivative bound, clear of the kernel's."""
    taken = {lean_param(k) for k, _ in p.samples} | {lean_param(p.step)}

    def fresh(n):
        while n in taken:
            n += "'"
        return n

    return fresh("f"), fresh("x"), fresh("M")


def _accuracy_binders(p: Accuracy) -> str:
    f, x, m = _accuracy_names(p)
    h, k = lean_param(p.step), p.degree + 1
    return (
        f"({h} : ℝ) ({f} : ℝ → ℝ) ({x} {m} : ℝ) (hf : ContDiff ℝ {k} {f}) "
        f"(hM : ∀ y, |iteratedDeriv {k} {f} y| ≤ {m}) (hh : 0 < {h})"
    )


def _tensor_type(v) -> str | None:
    ty = getattr(v, "ty", None)
    if isinstance(v, Expr) and ty is not None and getattr(ty, "shape", None):
        return lean_type(ty)
    return None


def _emit_compare(p: Compare) -> str:
    """Equality of tensors is equality of functions, with each side's type written out: a side
    built from scalars alone, `replicate u * replicate 1`, gives Lean no shape to infer. An
    order between tensors holds at every index, with a scalar side compared to each element."""
    lhs, rhs = _value(p.lhs), _value(p.rhs)
    lty, rty = _tensor_type(p.lhs), _tensor_type(p.rhs)
    if lty is None and rty is None:
        return f"{lhs} {p.op} {rhs}"
    if p.op in ("=", "≠"):
        ty = lty or rty
        # A scalar side of `=` against a tensor (`eq(s * f(s), 1.0)`) is that number at every index:
        # Lean has no coercion from ℝ to a tensor, and `((1 : ℝ) : Tensor [n])` would elaborate to
        # `sorry`. Not for `≠`: replicated, `ne(t, 0.0)` would say "t is not identically 0", where
        # `gt(t, 0.0)` and the other orders hold at every index; which one `ne` means is open.
        if p.op == "=":
            lhs = lhs if lty else f"(Tensor.replicate {lhs})"
            rhs = rhs if rty else f"(Tensor.replicate {rhs})"
        return f"({lhs} : {ty}) {p.op} ({rhs} : {ty})"
    text = lhs + rhs
    i = "i"
    while re.search(rf"(?<![\w']){re.escape(i)}(?![\w'])", text):
        i += "'"
    lhs = f"(({lhs} : {lty}) {i})" if lty else lhs
    rhs = f"(({rhs} : {rty}) {i})" if rty else rhs
    return f"∀ {i}, {lhs} {p.op} {rhs}"


def _value(v) -> str:
    if isinstance(v, Exact):
        return f"({v.num} : ℝ)" if v.den == 1 else f"(({v.num} : ℝ) / {v.den})"
    if isinstance(v, Indexed):
        # Ascribe the tensor type: applied to an index, `a * b - c` gives Lean no way to know
        # the arithmetic is a `Tensor`'s before it needs a function.
        array = v.array
        typed = getattr(array, "ty", None)
        if isinstance(array, Expr) and typed is not None and getattr(typed, "shape", None):
            return f"(({_value(array)} : {lean_type(typed)}) {v.index.name})"
        return f"({_value(array)} {v.index.name})"
    if isinstance(v, Expr):
        return emit_expr(v)
    raise NoetherError(f"unresolved value {v!r} in a proposition")


# --------------------------------------------------------------------------
# Side conditions
# --------------------------------------------------------------------------


def collect_side_conditions(obligation: Obligation) -> tuple[SideCondition, ...]:
    """Find every partial operation reachable from the obligation.

    Calls are inlined here (and only here) so that a division hidden inside a
    helper still surfaces as a hypothesis on the theorem rather than quietly
    inheriting Lean's ``x / 0 = 0``. Scan bodies are entered too: a condition
    that depends on the loop's state is stated for every step.
    """
    root = inline(obligation.func, expand_calls=True)
    out: list[SideCondition] = []
    seen: set[str] = set()
    for site in sites(root):
        pred = _site_pred(site)
        if pred in seen:
            continue
        seen.add(pred)
        out.append(
            SideCondition(name=f"hdom{len(out)}", lean=pred, description=site.describe())
        )
    return tuple(out)


def _site_pred(site: Site) -> str:
    """The site's condition, preceded by ``∀ k : Fin L,`` for each enclosing loop, with the
    loop's state before step ``k`` and its row ``k`` of ``xs`` written in."""
    env: dict[str, Expr] = {}
    quants = []
    for depth, loop in enumerate(site.loops):
        k = f"k{depth}"
        if isinstance(loop.scan, While):
            wparts = while_parts(subst(loop.scan, env))
            terms = wparts.carry_at(k)
            env.update({v.name: Var(t, v.ty) for v, t in zip(loop.binders, terms)})
            quants.append(f"∀ {k} : ℕ,")
        else:
            parts = scan_parts(subst(loop.scan, env))
            terms = (parts.state_before(k), *parts.inputs_at(k))
            # A variable whose name is the Lean term it stands for, so emit_expr writes the term.
            env.update({v.name: Var(t, v.ty) for v, t in zip(loop.binders, terms)})
            quants.append(f"∀ {k} : Fin {parts.length},")
    arg = subst(site.arg, env)
    term = emit_expr(arg)
    if arg.ty.rank > 0:
        term = f"{term} : {lean_type(arg.ty)}"  # applied to `i`, as in `_value`
    return " ".join([*quants, site.guard.lean_pred(f"({term})", arg.ty.rank)])


# --------------------------------------------------------------------------
# Theorems
# --------------------------------------------------------------------------


def build_theorem(
    obligation: Obligation, opaque: Mapping[str, str] | None = None
) -> LeanTheorem:
    """``opaque`` maps the definition of a called kernel to the module holding its proved
    theorems. Such a kernel is imported from there rather than defined here, and is
    irreducible: the proof can use what its theorems say about it, and nothing else."""
    if obligation.rounding:
        return _build_float_theorem(obligation)
    func = obligation.func
    _check_derivatives(obligation)
    side = () if obligation.total else collect_side_conditions(obligation)

    concl = obligation.conclusion
    parts = [_accuracy_binders(concl) if isinstance(concl, Accuracy) else binders(func)]
    for i, hyp in enumerate(obligation.hypotheses):
        parts.append(f"(hyp{i} : {emit_prop(hyp)})")
    for sc in side:
        parts.append(f"({sc.name} : {sc.lean})")
    binder_text = " ".join(p for p in parts if p)

    concl = emit_prop(obligation.conclusion)
    statement = f"theorem {obligation.name} {binder_text} :\n{INDENT}{INDENT}{concl}"
    defs, uses = _kernel_defs(obligation, opaque or {})
    return LeanTheorem(
        name=obligation.name,
        statement=statement,
        defs=tuple(defs),
        side_conditions=side,
        obligation=obligation,
        uses=tuple(uses),
    )


def _build_float_theorem(obligation: Obligation) -> LeanTheorem:
    """A claim about the kernel's float semantics: ``k_fl fmt`` in place of ``k``, for every
    format, with each real input a float of it."""
    from .floats import (
        conservation_drift,
        drift_conclusion,
        drift_proof,
        equation_proof,
        order_proof,
        rep_binders,
        roundoff_def,
    )

    func = obligation.func
    if obligation.rounding == "mirror":
        return _build_mirror_theorem(obligation)
    if obligation.rounding == "error":
        return _build_error_theorem(obligation)
    side = collect_side_conditions(obligation)
    if side:
        raise NoetherError(
            f"{obligation.name}: float claims about kernels with side conditions "
            f"({', '.join(sc.description for sc in side)}) are not supported yet"
        )
    parts = [f"({FORMAT} : Noether.Float.Format)", binders(func), ""]
    with float_semantics():
        for i, hyp in enumerate(obligation.hypotheses):
            parts.append(f"(hyp{i} : {emit_prop(hyp)})")
        concl = emit_prop(obligation.conclusion)
    defs = []
    seen: set[str] = set()
    for f in func.all_funcs():
        if f is not func and f.name not in seen:
            seen.add(f.name)
            defs.append(emit_float_def(f))
    if obligation.rounding == "drift":
        drift, call = conservation_drift(obligation)
        concl = drift_conclusion(drift, call)
        defs.append(roundoff_def(drift))
        tactic, used = drift_proof(drift)
        parts[2] = rep_binders(func, used)
    else:
        tactic = equation_proof(obligation) if obligation.rounding == "equation" else (
            order_proof(obligation)
        )
        parts[2] = rep_binders(func, {p.name for p in func.params if f"hrep_{p.name}" in tactic})
    binder_text = " ".join(p for p in parts if p)
    statement = f"theorem {obligation.name} {binder_text} :\n{INDENT}{INDENT}{concl}"
    return LeanTheorem(
        name=obligation.name,
        statement=statement,
        defs=tuple(defs),
        side_conditions=(),
        obligation=obligation,
        tactic=tactic,
    )


def _build_error_theorem(obligation: Obligation) -> LeanTheorem:
    """``Near (k_fl_err fmt x) (k_fl fmt x) (k x)``: the float result is within the radius
    Noether computes of the exact one, entry by entry, for every format and input."""
    from .error_bound import error_bound

    thm = error_bound(obligation.func, obligation.name)
    statement = (
        f"theorem {obligation.name} {thm.statement_binders} :\n{INDENT}{INDENT}{thm.conclusion}"
    )
    return LeanTheorem(
        name=obligation.name,
        statement=statement,
        defs=thm.defs,
        side_conditions=(),
        obligation=obligation,
        tactic=thm.tactic,
    )


def _build_mirror_theorem(obligation: Obligation) -> LeanTheorem:
    """``k_fl fmt (g x) = g (k_fl fmt x)`` for a mirror ``g`` of several fields: about the
    kernel's float definition itself, for every input. Division and square root are total in
    Lean, so the claim needs no side conditions, and no input need be a float."""
    from .floats import mirror_proof, mirror_statement

    func = obligation.func
    defs = []
    seen: set[str] = set()
    for f in func.all_funcs():
        if f.name not in seen:
            seen.add(f.name)
            defs.append(emit_float_def(f))
    binder_text = " ".join(p for p in (f"({FORMAT} : Noether.Float.Format)", binders(func)) if p)
    statement = (
        f"theorem {obligation.name} {binder_text} :\n{INDENT}{INDENT}"
        f"{mirror_statement(func, obligation.symmetry)}"
    )
    return LeanTheorem(
        name=obligation.name,
        statement=statement,
        defs=tuple(defs),
        side_conditions=(),
        obligation=obligation,
        tactic=mirror_proof(func, obligation.symmetry),
    )


def _check_derivatives(obligation: Obligation) -> None:
    from ..spec.prop import walk as walk_prop

    for p in walk_prop(obligation.conclusion):
        if not isinstance(p, HasDeriv):
            continue
        spec = obligation.specs.get(p.wrt)
        if spec is None:
            raise NoetherError(
                f"{obligation.name}: has_deriv names {p.wrt!r}, which is not a parameter "
                f"(parameters: {list(obligation.specs)})"
            )
        if spec.shape:
            raise NoetherError(
                f"{obligation.name}: has_deriv differentiates in {p.wrt!r}, which has shape "
                f"{spec.shape}; it needs a rank-0 parameter"
            )
        for v in (p.value, p.deriv):
            if getattr(v, "ty", None) is not None and v.ty.rank:
                raise NoetherError(
                    f"{obligation.name}: has_deriv needs rank-0 values; trace the kernel "
                    "at shape () for a pointwise derivative"
                )


def default_tactic(thm: LeanTheorem) -> str:
    """``noether_deriv`` for a derivative claim, ``noether_stencil`` with the stencil's weights
    for an accuracy claim, ``noether_auto`` for everything else."""
    if thm.tactic is not None:
        return thm.tactic
    c = thm.obligation.conclusion
    if isinstance(c, HasDeriv):
        return "noether_deriv"
    if isinstance(c, Accuracy):

        def vec(xs):
            return "![" + ", ".join(f"({x.num} / {x.den} : ℝ)" for x in xs) + "]"

        offsets = vec(s for _, s in c.samples)
        return f"noether_stencil {c.degree} {c.derivative} {vec(c.weights)} {offsets}"
    return "noether_auto"


def accuracy_gap(c: Accuracy) -> str:
    """Why an accuracy claim fails, read off the weights: the first Taylor term they leave.

    ``sum_j w_j f(x + s_j h) / h^d`` expands to ``sum_k f^(k)(x) h^(k-d) m_k / k!`` with
    ``m_k = sum_j w_j s_j^k``, and the claim needs ``m_k = d!`` at ``k = d`` and 0 elsewhere.
    """
    from fractions import Fraction
    from math import factorial

    w = [Fraction(x.num, x.den) for x in c.weights]
    s = [Fraction(x.num, x.den) for _, x in c.samples]
    d, h = c.derivative, c.step
    for k in range(c.degree + 1):
        m = sum(wj * sj**k for wj, sj in zip(w, s))
        want = factorial(d) if k == d else 0
        if m == want:
            continue
        if k < d:
            term = _term((m - want) / factorial(k), h, k - d, k)
            return f"The weights leave {term}, which grows as {h} shrinks: it approximates nothing."
        if k == d:
            return f"The weights give {_term(m / want, h, 0, d)}, not {_term(Fraction(1), h, 0, d)}."
        term = _term((m - want) / factorial(k), h, k - d, k)
        return f"The weights leave {term}, so it is order {k - d}, not {c.order}."
    return (
        "Its weights, read at step 1, cancel every Taylor term the claim needs, so the kernel is "
        f"not that weighted sum of its samples over {h}^{d}. Is it linear in them?"
    )


def _term(coef, h: str, power: int, k: int) -> str:
    deriv = {0: "f(x)", 1: "f'(x)", 2: "f''(x)", 3: "f'''(x)"}.get(k, f"f^({k})(x)")
    scale = "" if power == 0 else f"{h} " if power == 1 else f"{h}^{power} "
    if coef == 1:
        lead = ""
    elif coef == -1:
        lead = "-"
    else:
        lead = f"{coef} " if coef.denominator == 1 else f"({coef}) "
    return f"`{lead}{scale}{deriv}`"


def _kernel_defs(
    obligation: Obligation, opaque: Mapping[str, str]
) -> tuple[list[str], list[tuple[str, str]]]:
    """The kernel definitions the statement refers to, and the opaque kernels it uses.

    The obligation's own top-level function is a scaffold that only exists to
    carry the traced values, so it is not emitted -- its body is inlined into
    the statement.  Its sub-functions *are* the user's kernels.

    An opaque kernel's definition comes from its module, so neither it nor anything only it
    calls is emitted here.
    """
    if opaque:
        defs: list[str] = []
        uses: set[tuple[str, str]] = set()
        named: set[str] = set()

        def visit(f):
            for g in f.callees():
                if g.name in opaque:
                    uses.add((g.name, opaque[g.name]))
                elif g.name not in named:
                    named.add(g.name)
                    visit(g)
                    defs.append(emit_def(g))

        visit(obligation.func)
        return defs, sorted(uses)
    out, seen = [], set()
    for f in obligation.func.all_funcs():
        if f is obligation.func:
            continue
        if f.name in seen:
            continue
        seen.add(f.name)
        out.extend(emit_defs(f))
    return out, []


HEADER = """import Noether

/-!
GENERATED BY NOETHER -- DO NOT EDIT.

Regenerate with `noether check`.  Hand-written proofs belong in
`Noether/Proofs/`, which Noether never overwrites.

Floats in the source program are modelled as real numbers.  These theorems say
nothing about rounding, overflow, or floating-point summation order.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- `noether_split` case-splits piecewise goals, and a limiter's symmetries split both sides:
-- five times Lean's default budget.
set_option maxHeartbeats 1000000
-- A whole stage of a 2-D solver, written out, nests deeper than Lean's default depth allows.
set_option maxRecDepth 8000
"""

FOOTER = "\nend Noether.Generated\n"


FLOAT_NOTE_OLD = """Floats in the source program are modelled as real numbers.  These theorems say
nothing about rounding, overflow, or floating-point summation order."""

FLOAT_NOTE_NEW = """Floats in the source program are modelled as real numbers, except in the
theorems about a kernel's float semantics `k_fl fmt`: those round every +, -, *,
/ and sqrt to the nearest float of `fmt` (ties to even), and assume no
overflow, no fused multiply-add and no flush-to-zero."""

FLOAT_PROOF_OPTIONS = (
    "set_option linter.unusedSimpArgs false in\n"
    "set_option linter.unusedTactic false in\n"
    "set_option linter.unreachableTactic false in\n"
)


def _header(uses: Sequence[tuple[str, str]]) -> str:
    """`HEADER`, importing each opaque kernel's module and opening its definition alone, so
    that same-named helpers on the two sides (two `jnp.clip`s) do not collide."""
    if not uses:
        return HEADER
    imports = "".join(f"import {m}\n" for m in sorted({m for _, m in uses}))
    opens = "".join(f"open {m} ({n})\n" for n, m in sorted(set(uses)))
    return HEADER.replace("import Noether\n", "import Noether\n" + imports, 1).replace(
        "namespace Noether.Generated\n", "namespace Noether.Generated\n" + opens, 1
    )


def _all_uses(theorems: Sequence[LeanTheorem]) -> list[tuple[str, str]]:
    return sorted({u for t in theorems for u in t.uses})


def is_equation(thm: LeanTheorem) -> bool:
    c = thm.obligation.conclusion
    return isinstance(c, Compare) and c.op == "="


def emit_spec_module(
    namespace: str,
    kernel: str,
    theorems: Sequence[tuple[LeanTheorem, str]],
) -> str:
    """The module a caller of ``kernel`` imports: its definition and its proved theorems.

    ``theorems`` pairs each proved theorem with the tactic block that proved it. They are
    proved here as they were in the kernel's own module, with the definition unfolding. After
    them the definition is made irreducible, and the theorems are labelled ``noether_spec``
    (the ones that state an equation go in ``noether_simp`` too), so in a caller they are all
    a proof knows about ``kernel``.
    """
    uses = _all_uses([t for t, _ in theorems])
    chunks = [
        _header(uses)
        .replace("namespace Noether.Generated\n", f"namespace {namespace}\n", 1)
        .replace(
            "Regenerate with `noether check`.",
            f"The proved theorems of `{kernel}`, for the kernels that call it. Regenerated by\n"
            "`noether check` when a caller needs it.",
            1,
        )
    ]
    emitted: set[str] = set()
    for thm, _ in theorems:
        for d in thm.defs:
            key = d.split("\n", 1)[0]
            if key in emitted:
                continue
            emitted.add(key)
            if key.startswith(f"@[noether_simp] noncomputable def {kernel} "):
                d = d.replace("@[noether_simp] ", "", 1)
                d += f"\nattribute [local noether_simp] {kernel}"
            chunks.append(d + "\n")
    for thm, tactic in theorems:
        chunks.append(f"{thm.statement} := by\n{INDENT}{tactic}\n")
    chunks.append(f"end {namespace}\n")
    full = lambda name: f"{namespace}.{name}"  # noqa: E731
    chunks.append(f"attribute [irreducible] {full(kernel)}")
    if theorems:
        chunks.append(
            "attribute [noether_spec] " + " ".join(full(t.name) for t, _ in theorems)
        )
    equations = [full(t.name) for t, _ in theorems if is_equation(t)]
    if equations:
        chunks.append("attribute [noether_simp] " + " ".join(equations))
    return "\n".join(chunks) + "\n"


def emit_module(
    theorems: Sequence[LeanTheorem],
    *,
    proofs: dict[str, str],
    source: Callable[[str], str] | None = None,
    defs_only: Sequence[LeanTheorem] = (),
    preamble: str = "",
) -> tuple[str, dict[str, tuple[int, int]]]:
    """Assemble one Lean module from a group of theorems.

    ``proofs`` maps a theorem name to its tactic block; anything absent gets
    ``noether_auto``. ``source`` rewrites each kernel's ``path:line`` for the docstring;
    the checker passes one that gives a path relative to the repository, so a committed
    module reads the same in every checkout.

    ``defs_only`` are theorems stated elsewhere (by hand, in ``Proofs/``) whose helper
    definitions this module must still provide: the hand-written file imports it, and its
    statement can name a sub-function such as a ``jit``-wrapped helper.

    ``preamble`` is Lean placed after the definitions and before the theorems: a hand-written
    proof file's own helper lemmas, when its proofs are checked.

    Returns the module text and each theorem's 1-based line span.  Lean reports
    diagnostics by position, not by declaration name, so without the span an
    error in one theorem would have to be blamed on every theorem in the file.
    """
    header = _header(_all_uses([*theorems, *defs_only]))
    if any(t.obligation.rounding for t in theorems):
        header = header.replace(FLOAT_NOTE_OLD, FLOAT_NOTE_NEW, 1)
    chunks: list[str] = [header]
    emitted: set[str] = set()
    for thm in [*theorems, *defs_only]:
        for d in thm.defs:
            key = d.split("\n", 1)[0]
            if key not in emitted:
                emitted.add(key)
                chunks.append(d + "\n")

    if preamble.strip():
        chunks.append(preamble.strip("\n") + "\n")

    spans: dict[str, tuple[int, int]] = {}
    for thm in theorems:
        start = _line_count(chunks) + 1
        tactic = proofs.get(thm.name) or default_tactic(thm)
        src = thm.obligation.source
        if src and source is not None:
            src = source(src)
        doc = [f"/-- `{thm.obligation.property_name}`"]
        if src:
            doc.append(f"    Source: {src}")
        for sc in thm.side_conditions:
            doc.append(f"    Side condition: {sc.description}")
        doc.append("-/")
        # A generated float proof tries bounds that may not hold, and splits cases that may
        # not need it: the linters that flag those steps would flag every such proof.
        if thm.tactic is not None:
            doc.insert(0, FLOAT_PROOF_OPTIONS.rstrip("\n"))
        chunks.append("\n".join(doc))
        chunks.append(f"{thm.statement} := by\n{INDENT}{tactic}\n")
        spans[thm.name] = (start, _line_count(chunks))
    chunks.append(FOOTER)
    return "\n".join(chunks), spans


def emit_explain_module(thm: LeanTheorem) -> str:
    """A throwaway module that prints the goal left over after normalisation.

    When ``noether_auto`` fails, Lean's own error is whichever alternative it
    tried last -- almost never the informative one.  Showing the residual goal
    instead tells the user *what Noether could not prove*, which is usually
    enough to spot the missing minus sign.
    """
    chunks = [_header(thm.uses)]
    for d in thm.defs:
        chunks.append(d + "\n")
    stmt = thm.statement.split("\n", 1)
    head = stmt[0].replace(f"theorem {thm.name}", "example", 1)
    body = stmt[1] if len(stmt) > 1 else ""
    # `try`: when normalisation makes no progress (the statement is already unfolded, as a goal
    # with hypotheses often is), `simp only` fails, `trace_state` never runs and the user would
    # see whichever alternative of `noether_auto` Lean reported last instead of the goal.
    chunks.append(
        f"set_option linter.unusedSimpArgs false in\n{head}\n{body} := by\n"
        f"{INDENT}intros\n{INDENT}try simp only [noether_simp, noether_equiv]\n"
        f"{INDENT}trace_state\n{INDENT}sorry\n"
    )
    chunks.append(FOOTER)
    return "\n".join(chunks)


def _line_count(chunks: Sequence[str]) -> int:
    """Lines produced so far, given that chunks are joined by newlines."""
    return sum(c.count("\n") for c in chunks) + max(len(chunks) - 1, 0)

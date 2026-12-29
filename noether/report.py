"""Results, the trust ledger, and terminal output.

The ledger is not decoration.  A checkmark from Noether means "Lean verified
this, *given* a list of assumptions", and the list is long enough that hiding it
would be misleading.  Every run can print exactly what was assumed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

from .lean.axioms import describe


class Status(str, Enum):
    PROVED = "proved"  # noether_auto discharged it
    PROVED_MANUAL = "manual"  # a hand-written proof in Noether/Proofs/
    FAILED = "failed"  # Lean rejected it, or a `sorry` remains
    STALE = "stale"  # the statement changed under a manual proof
    ADMITTED = "admitted"  # accepted as an axiom at the user's request
    SKIPPED = "skipped"  # Lean unavailable; statement emitted only
    ERROR = "error"  # Noether could not build the obligation
    XFAIL = "expected failure"  # failed, as `expect_fail` declares it should
    XPASS = "unexpected pass"  # proved, though `expect_fail` declares it should fail

    @property
    def ok(self) -> bool:
        """Proved."""
        return self in (Status.PROVED, Status.PROVED_MANUAL)

    @property
    def passes(self) -> bool:
        """What was declared: proved, or failed as `expect_fail` says it should."""
        return self.ok or self is Status.XFAIL


_SYMBOL = {
    Status.PROVED: "✓",
    Status.PROVED_MANUAL: "✓",
    Status.FAILED: "✗",
    Status.STALE: "!",
    Status.ADMITTED: "A",
    Status.SKIPPED: "-",
    Status.ERROR: "E",
    Status.XFAIL: "x",
    Status.XPASS: "X",
}


@dataclass
class Result:
    kernel: str
    property_name: str
    theorem: str
    status: Status
    detail: str = ""
    source: str | None = None
    duration: float = 0.0
    cached: bool = False
    symbolic: bool = False
    dim_vars: tuple[str, ...] = ()
    side_conditions: tuple[str, ...] = ()
    #: Stated with ``total=True`` about a kernel that divides or takes roots: the domain
    #: conditions that would be hypotheses are not written down.
    unstated_domain: bool = False
    statement: str = ""
    lean_file: str | None = None
    #: Whether an input satisfying every hypothesis was found: ``None`` when there are no
    #: hypotheses or they could not be evaluated. See :mod:`noether.witness`.
    witnessed: bool | None = None
    witness_detail: str = ""
    #: What Noether rebuilt while lowering the kernel; see :mod:`noether.ir.idiom`.
    idioms: tuple[str, ...] = ()
    #: The axioms the proof rests on beyond Lean's standard three, as Lean lists them; ``None``
    #: when Lean did not say. See :mod:`noether.lean.axioms`.
    axioms: tuple[str, ...] | None = None

    @property
    def vacuous_risk(self) -> bool:
        """Proved, but possibly of nothing: no input meeting the hypotheses was found."""
        return self.status.ok and self.witnessed is False

    @property
    def scope(self) -> str:
        """How general the theorem is -- a proof at one size is not a proof."""
        if self.symbolic:
            return "∀ " + " ".join(self.dim_vars)
        return "fixed shapes"


@dataclass
class Ledger:
    """Everything a Noether result is conditional on."""

    float_model: str = "IEEE floats are modelled as ℝ (exact, associative, no NaN/Inf)"
    admitted: list[str] = field(default_factory=list)
    side_conditions: list[str] = field(default_factory=list)
    unproved: list[str] = field(default_factory=list)
    expected_failures: list[str] = field(default_factory=list)
    fixed_shape: list[str] = field(default_factory=list)
    untested_primitives: list[str] = field(default_factory=list)
    unwitnessed: list[str] = field(default_factory=list)
    lean_untested: list[str] = field(default_factory=list)
    #: What proofs rest on beyond the standard axioms, with the theorems that do.
    extra_axioms: dict[str, list[str]] = field(default_factory=dict)
    unread_axioms: list[str] = field(default_factory=list)
    unstated_domain: list[str] = field(default_factory=list)

    def render(self) -> str:
        lines = [
            "Trust ledger",
            "=" * 60,
            f"  modelling   {self.float_model}",
            "              a conservation proof is about the algorithm, not "
            "the float\n              arithmetic; expect O(eps*n) drift in "
            "real execution",
        ]
        if self.fixed_shape:
            lines.append("  scope       proved only at fixed shapes:")
            lines += [f"                {n}" for n in self.fixed_shape]
        if self.side_conditions:
            lines.append("  assumed     domain conditions hoisted into hypotheses:")
            lines += [f"                {s}" for s in self.side_conditions]
        if self.unstated_domain:
            lines.append(
                "  TOTAL       stated with Lean's x / 0 = 0 and no domain conditions (total=True); "
                "they\n              say nothing of JAX's result where a divisor is zero or a root "
                "negative:"
            )
            lines += [f"                {s}" for s in self.unstated_domain]
        if self.admitted:
            lines.append("  ADMITTED    accepted without proof:")
            lines += [f"                {s}" for s in self.admitted]
        if self.extra_axioms:
            lines.append(
                "  AXIOMS      proofs that rest on more than propext, Classical.choice and "
                "Quot.sound:"
            )
            for axiom, labels in self.extra_axioms.items():
                lines.append(f"                {axiom}")
                lines += [f"                  {s}" for s in labels]
        if self.unread_axioms:
            lines.append("  AXIOMS?     proved, but Lean did not list the axioms:")
            lines += [f"                {s}" for s in self.unread_axioms]
        if self.unproved:
            lines.append("  UNPROVED    obligations Lean did not discharge:")
            lines += [f"                {s}" for s in self.unproved]
        if self.expected_failures:
            lines.append("  expected    fail, as expect_fail declares:")
            lines += [f"                {s}" for s in self.expected_failures]
        if self.unwitnessed:
            lines.append(
                "  VACUOUS?    proved, but no input satisfying the hypotheses was found:"
            )
            lines += [f"                {s}" for s in self.unwitnessed]
        if self.untested_primitives:
            lines.append(
                "  untested    primitive models not covered by a differential test:"
            )
            lines.append("                " + ", ".join(self.untested_primitives))
        if self.lean_untested:
            lines.append(
                "  untested    Lean definitions not evaluated against the NumPy model:"
            )
            lines.append("                " + ", ".join(self.lean_untested))
        if not (self.admitted or self.unproved or self.unwitnessed):
            if self.extra_axioms or self.unread_axioms:
                lines.append("  no outstanding obligations")
            else:
                lines.append("  no axioms beyond Lean's standard three, no outstanding obligations")
        return "\n".join(lines)


def ledger_from(results: Sequence[Result]) -> Ledger:
    led = Ledger()
    for r in results:
        label = f"{r.kernel}: {r.property_name}"
        if r.status is Status.ADMITTED:
            led.admitted.append(label)
        if r.status in (
            Status.FAILED, Status.STALE, Status.SKIPPED, Status.ERROR, Status.XPASS
        ):
            led.unproved.append(f"{label} [{r.status.value}]")
        if r.status is Status.XFAIL:
            led.expected_failures.append(label)
        if r.status.ok and not r.symbolic:
            led.fixed_shape.append(label)
        if r.vacuous_risk:
            led.unwitnessed.append(label)
        if r.status.ok and r.axioms is None:
            led.unread_axioms.append(label)
        for axiom in r.axioms or () if r.status.ok else ():
            labels = led.extra_axioms.setdefault(describe(axiom), [])
            if label not in labels:
                labels.append(label)
        if r.unstated_domain and r.status.ok:
            led.unstated_domain.append(label)
        for sc in r.side_conditions:
            entry = f"{r.kernel}: {sc}"
            if entry not in led.side_conditions:
                led.side_conditions.append(entry)
    return led


def render(results: Sequence[Result], *, verbose: bool = False) -> str:
    lines: list[str] = []
    # By kernel and file: two kernels of one name in different files are two kernels.
    by_kernel: dict[tuple[str, str], list[Result]] = {}
    for r in results:
        by_kernel.setdefault((r.kernel, _file(r.source)), []).append(r)

    width = max((len(r.property_name) for r in results), default=10)
    for (kernel, _), group in by_kernel.items():
        src = group[0].source or ""
        lines.append(f"{kernel}  {_dim(src)}")
        for r in group:
            mark = "?" if r.vacuous_risk else _SYMBOL[r.status]
            timing = "cached" if r.cached else f"{r.duration:.1f}s"
            lines.append(
                f"  {mark} {r.property_name:<{width}}  ({r.scope}){'':<2}{timing}"
            )
            if r.detail and (verbose or not r.status.passes):
                for dl in r.detail.strip().splitlines():
                    lines.append(f"      {dl}")
            if r.witness_detail and (verbose or r.vacuous_risk):
                lines.append(f"      {r.witness_detail}")
            if verbose and r.statement:
                for sl in r.statement.strip().splitlines():
                    lines.append(f"      | {sl}")
        for note in dict.fromkeys(n for r in group for n in r.idioms):
            lines.append(f"  note: {note}")
        if any(r.unstated_domain for r in group):
            lines.append(
                "  note: total=True: no hypothesis per division or root, so the claim says nothing "
                "of JAX's result where one is out of its domain"
            )
        extra = dict.fromkeys(r.property_name for r in group if r.status.ok and r.axioms)
        if extra:
            lines.append(
                f"  note: axioms beyond Lean's standard three are used for {', '.join(extra)}; "
                "`--ledger` lists them"
            )
        lines.append("")

    counts: dict[str, int] = {}
    for r in results:
        key = "possibly vacuous" if r.vacuous_risk else r.status.value
        counts[key] = counts.get(key, 0) + 1
    summary = ", ".join(f"{n} {s}" for s, n in sorted(counts.items()))
    lines.append(summary or "nothing to check")
    return "\n".join(lines)


def _file(source: str | None) -> str:
    """`path:line` as the path alone."""
    if not source:
        return ""
    head, _, tail = source.rpartition(":")
    return head if head and tail.isdigit() else source


def _dim(text: str) -> str:
    return f"({text})" if text else ""


def exit_code(results: Sequence[Result]) -> int:
    return 0 if all(r.status.passes and not r.vacuous_risk for r in results) else 1


def render_markdown(results: Sequence[Result], ledger: Ledger) -> str:
    """The results and the ledger as Markdown, for a CI job summary."""
    rows = ["| | Kernel | Property | Scope | Status |", "|---|---|---|---|---|"]
    for r in results:
        mark = "?" if r.vacuous_risk else _SYMBOL[r.status]
        status = "cached" if r.cached and r.status.passes else r.status.value
        prop = r.property_name.replace("|", "\\|")
        rows.append(f"| {mark} | `{r.kernel}` | {prop} | {r.scope} | {status} |")
    failing = [r for r in results if not r.status.passes or r.vacuous_risk]
    head = (
        f"{len(failing)} of {len(results)} obligations need attention"
        if failing
        else f"All {len(results)} obligations hold as declared"
    )
    return "\n".join(
        ["## Noether", "", head, "", *rows, "", "```", ledger.render(), "```", ""]
    )


def github_annotations(results: Sequence[Result], base: str) -> list[str]:
    """GitHub Actions `::error` lines for the obligations that do not hold, placed at each
    kernel's definition, with paths relative to `base` (the repository root)."""
    import os

    out = []
    for r in results:
        if r.status.passes and not r.vacuous_risk:
            continue
        where = ""
        if r.source and ":" in r.source:
            path, line = r.source.rsplit(":", 1)
            where = f"file={os.path.relpath(path, base)},line={line},"
        what = "proved, possibly vacuously" if r.vacuous_risk else r.status.value
        detail = (r.witness_detail if r.vacuous_risk else r.detail).strip()
        message = f"{r.property_name}: {what}" + (f"\n{detail}" if detail else "")
        message = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        out.append(f"::error {where}title=noether {r.kernel}::{message}")
    return out

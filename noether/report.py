"""Results, the trust ledger, and terminal output.

The ledger is not decoration.  A checkmark from Noether means "Lean verified
this, *given* a list of assumptions", and the list is long enough that hiding it
would be misleading.  Every run can print exactly what was assumed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum


class Status(str, Enum):
    PROVED = "proved"  # noether_auto discharged it
    PROVED_MANUAL = "manual"  # a hand-written proof in Noether/Proofs/
    FAILED = "failed"  # Lean rejected it, or a `sorry` remains
    STALE = "stale"  # the statement changed under a manual proof
    ADMITTED = "admitted"  # accepted as an axiom at the user's request
    SKIPPED = "skipped"  # Lean unavailable; statement emitted only
    ERROR = "error"  # Noether could not build the obligation

    @property
    def ok(self) -> bool:
        return self in (Status.PROVED, Status.PROVED_MANUAL)


_SYMBOL = {
    Status.PROVED: "✓",
    Status.PROVED_MANUAL: "✓",
    Status.FAILED: "✗",
    Status.STALE: "!",
    Status.ADMITTED: "A",
    Status.SKIPPED: "-",
    Status.ERROR: "E",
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
    statement: str = ""
    lean_file: str | None = None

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
    fixed_shape: list[str] = field(default_factory=list)
    untested_primitives: list[str] = field(default_factory=list)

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
        if self.admitted:
            lines.append("  ADMITTED    accepted without proof:")
            lines += [f"                {s}" for s in self.admitted]
        if self.unproved:
            lines.append("  UNPROVED    obligations Lean did not discharge:")
            lines += [f"                {s}" for s in self.unproved]
        if self.untested_primitives:
            lines.append(
                "  untested    primitive models not covered by a differential test:"
            )
            lines.append("                " + ", ".join(self.untested_primitives))
        if not (self.admitted or self.unproved):
            lines.append("  no admitted axioms, no outstanding obligations")
        return "\n".join(lines)


def ledger_from(results: Sequence[Result]) -> Ledger:
    led = Ledger()
    for r in results:
        label = f"{r.kernel}: {r.property_name}"
        if r.status is Status.ADMITTED:
            led.admitted.append(label)
        if r.status in (Status.FAILED, Status.STALE, Status.SKIPPED, Status.ERROR):
            led.unproved.append(f"{label} [{r.status.value}]")
        if r.status.ok and not r.symbolic:
            led.fixed_shape.append(label)
        for sc in r.side_conditions:
            entry = f"{r.kernel}: {sc}"
            if entry not in led.side_conditions:
                led.side_conditions.append(entry)
    return led


def render(results: Sequence[Result], *, verbose: bool = False) -> str:
    lines: list[str] = []
    by_kernel: dict[str, list[Result]] = {}
    for r in results:
        by_kernel.setdefault(r.kernel, []).append(r)

    width = max((len(r.property_name) for r in results), default=10)
    for kernel, group in by_kernel.items():
        src = group[0].source or ""
        lines.append(f"{kernel}  {_dim(src)}")
        for r in group:
            mark = _SYMBOL[r.status]
            timing = "cached" if r.cached else f"{r.duration:.1f}s"
            lines.append(
                f"  {mark} {r.property_name:<{width}}  ({r.scope}){'':<2}{timing}"
            )
            if r.detail and (verbose or not r.status.ok):
                for dl in r.detail.strip().splitlines():
                    lines.append(f"      {dl}")
            if verbose and r.statement:
                for sl in r.statement.strip().splitlines():
                    lines.append(f"      | {sl}")
        lines.append("")

    counts: dict[Status, int] = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    summary = ", ".join(
        f"{n} {s.value}" for s, n in sorted(counts.items(), key=lambda kv: kv[0].value)
    )
    lines.append(summary or "nothing to check")
    return "\n".join(lines)


def _dim(text: str) -> str:
    return f"({text})" if text else ""


def exit_code(results: Sequence[Result]) -> int:
    return 0 if all(r.status.ok for r in results) else 1

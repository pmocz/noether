"""The checking engine: kernels -> obligations -> Lean -> results."""

from __future__ import annotations

import re

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .errors import NoetherError
from .lean.cache import CacheKey, ProofCache, hash_text
from .lean.driver import LeanDriver
from .lean.project import LeanProject, default_root, module_name
from .lean.theorem import (
    LeanTheorem,
    build_theorem,
    emit_explain_module,
    emit_module,
)
from .report import Result, Status
from .witness import search as search_witness

_SOURCE_LINE = re.compile(r"^\s*(?:Source:|-- kernel source:) (\S+)$", re.MULTILINE)


@dataclass
class Checker:
    project: LeanProject
    driver: LeanDriver | None = None
    cache: ProofCache | None = None
    use_cache: bool = True
    #: Compare each generated module with the one on disk instead of writing it; the modules
    #: that differ are collected in `drifted`. Implies an emit-only run.
    frozen: bool = False
    drifted: list[Path] = field(default_factory=list)
    _library: str | None = None

    @classmethod
    def create(
        cls, root: Path | None = None, *, use_cache: bool = True, frozen: bool = False
    ) -> Checker:
        project = LeanProject(root or default_root())
        driver = LeanDriver(project) if LeanDriver.available() else None
        cache = ProofCache(project.root.parent / ".noether" / "cache.json")
        return cls(project, driver, cache, use_cache, frozen)

    @property
    def source_root(self) -> Path:
        """The directory holding the Lean project, usually the repository root. Generated
        modules record kernel sources relative to it, so they read the same in every checkout."""
        return self.project.root.parent

    def _relative(self, source: str) -> str:
        """`path:line` as the path alone, relative to `source_root` when it is inside it."""
        path = Path(source.rsplit(":", 1)[0] if _has_line(source) else source)
        try:
            return path.resolve().relative_to(self.source_root.resolve()).as_posix()
        except ValueError:
            return str(path)

    # ------------------------------------------------------------------

    def check(
        self,
        kernels: Sequence[KernelSpec],
        *,
        emit_only: bool = False,
        verbose: bool = False,
    ) -> list[Result]:
        results: list[Result] = []
        for kernel in kernels:
            results.extend(self._check_kernel(kernel, emit_only=emit_only))
        if self.cache is not None and self.use_cache:
            self.cache.save()
        return results

    def _module_clash(self, kernel: KernelSpec, module: str) -> str | None:
        """The Lean module is named after the function alone, so two kernels with one name in
        different files share a module: each run would overwrite the other's theorems and append
        stubs to the other's hand proofs. The generated file records its source; refuse when
        that source is another file."""
        path = self.project.generated_file(module)
        if kernel.source is None or not path.exists():
            return None
        mine = Path(kernel.source.rsplit(":", 1)[0]).resolve()
        theirs = set()
        for m in _SOURCE_LINE.findall(path.read_text()):
            p = Path(m.rsplit(":", 1)[0] if _has_line(m) else m)
            theirs.add(p if p.is_absolute() else self.source_root / p)
        # An absolute recorded path from another checkout names a file that is not there:
        # only a recorded file that exists here, and is not this one, is a clash.
        others = sorted(str(t) for t in theirs if t.exists() and t.resolve() != mine)
        if not others:
            return None
        return (
            f"the Lean module {module} already holds theorems for a kernel named "
            f"{kernel.name!r} in {others[0]}; checking this one would overwrite them and "
            f"mix stubs into {self.project.proof_file(module).name}. Rename one of the two "
            f"functions (or, if the kernel moved here, delete {path})."
        )

    def _check_kernel(self, kernel: KernelSpec, *, emit_only: bool) -> list[Result]:
        module = module_name(kernel.name)
        try:
            obligations = kernel.build_obligations()
        except NoetherError as exc:
            return [
                Result(
                    kernel=kernel.name,
                    property_name=p.describe(),
                    theorem="<not built>",
                    status=Status.ERROR,
                    detail=str(exc),
                    source=kernel.source,
                )
                for p in kernel.properties
            ]

        clash = self._module_clash(kernel, module)
        if clash is not None:
            return [
                Result(
                    kernel=kernel.name,
                    property_name=p.describe(),
                    theorem="<not built>",
                    status=Status.ERROR,
                    detail=clash,
                    source=kernel.source,
                )
                for p in kernel.properties
            ]

        theorems = [build_theorem(o) for o in obligations]
        declared = kernel.expected_failures
        expected = {
            t.name
            for t in theorems
            if t.name in declared or t.obligation.property_name in declared
        }
        known = {t.name for t in theorems} | {t.obligation.property_name for t in theorems}
        unknown = sorted(declared - known)
        manual = self.project.read_proofs(module)
        # A stub nobody has touched proves nothing, so the tactic gets another try: it may have
        # learned to since the stub was written.
        bodies = self.project.read_proof_bodies(module)
        untouched = {name for name, body in bodies.items() if body.strip() == "sorry"}

        auto: list[LeanTheorem] = []
        hand: list[LeanTheorem] = []
        results: list[Result] = [
            Result(
                kernel=kernel.name,
                property_name=f"expect_fail {name!r}",
                theorem="<none>",
                status=Status.ERROR,
                detail=(
                    f"expect_fail names {name!r}, which is not a theorem or property of this "
                    f"kernel; its theorems are {', '.join(sorted(t.name for t in theorems))}"
                ),
                source=kernel.source,
            )
            for name in unknown
        ]
        for thm in theorems:
            if thm.name in untouched and manual.get(thm.name) == thm.statement_hash:
                auto.append(thm)
            elif thm.name in manual and manual[thm.name] == thm.statement_hash:
                hand.append(thm)
            elif thm.name in manual:
                detail = (
                    f"the statement changed since the proof in "
                    f"{self.project.proof_file(module)} was written "
                    f"(recorded {manual[thm.name]}, now {thm.statement_hash}). "
                    "Re-check the proof, then update the stmt-hash comment."
                )
                results.append(self._result(kernel, thm, Status.STALE, detail, module))
            elif thm.name in kernel.admitted:
                results.append(
                    self._result(
                        kernel,
                        thm,
                        Status.ADMITTED,
                        "accepted as an axiom at the user's request",
                        module,
                    )
                )
            else:
                auto.append(thm)

        text, spans = emit_module(auto, proofs={}, source=self._relative)
        if kernel.source is not None:
            # Recorded even when every theorem is hand-proved, so `_module_clash` can tell.
            text = text.rstrip("\n") + f"\n\n-- kernel source: {self._relative(kernel.source)}\n"
        if self.frozen:
            path = self.project.generated_file(module)
            if not path.exists() or path.read_text() != text:
                self.drifted.append(path)
        else:
            path = self.project.write_generated(module, text)

        if emit_only or self.frozen or self.driver is None:
            for thm in [*auto, *hand]:
                results.append(
                    self._result(
                        kernel,
                        thm,
                        Status.SKIPPED,
                        "Lean not available; statement emitted only"
                        if self.driver is None
                        else "emit-only run",
                        module,
                    )
                )
            return results

        results.extend(self._run(kernel, auto, module, path, spans, expected))
        results.extend(self._run_manual(kernel, hand, module))
        return results

    def _run_manual(self, kernel, theorems: Sequence[LeanTheorem], module: str) -> list[Result]:
        """Check hand-written proofs against the statements generated now.

        A matching statement hash says the proof was written for this statement, not that it
        proves it: a stub that still says `sorry` matches too. So each proof's tactic block is
        compiled under the generated statement, and an error or a `sorry` fails it.
        """
        if not theorems:
            return []
        bodies = self.project.read_proof_bodies(module)
        text, spans = emit_module(theorems, proofs={t.name: bodies.get(t.name, "sorry") for t in theorems})
        path = self.project.manual_check_file(module)
        path.write_text(text)
        start = time.perf_counter()
        check = self.driver.check_file(path)
        per = (time.perf_counter() - start) / len(theorems)
        unattributed = _unattributed(check, spans)
        results: list[Result] = []
        for thm in theorems:
            failures = _diagnostics_for(check, thm, spans.get(thm.name))
            if not failures and not unattributed:
                status, detail = Status.PROVED_MANUAL, ""
            else:
                status = Status.FAILED
                detail = "the hand-written proof in {} does not check:\n{}".format(
                    self.project.proof_file(module),
                    _explain(failures or unattributed, thm).rsplit("\n", 1)[0],
                )
            results.append(self._result(kernel, thm, status, detail, module, duration=per))
        return results

    # ------------------------------------------------------------------

    def _run(
        self,
        kernel,
        theorems: Sequence[LeanTheorem],
        module: str,
        path: Path,
        spans: Mapping[str, tuple[int, int]],
        expected: frozenset[str] | set[str] = frozenset(),
    ) -> list[Result]:
        if not theorems:
            return []

        keys = {t.name: self._key(t) for t in theorems}
        if self.use_cache and self.cache is not None:
            # Lean is skipped only when every theorem's cached outcome is the declared one: a
            # pass, or a failure for a theorem `expect_fail` names.
            cached = {t.name: self.cache.get(keys[t.name]) for t in theorems}
            if all(
                c is not None and bool(c.get("ok")) is (name not in expected)
                for name, c in cached.items()
            ):
                return [
                    self._result(
                        kernel,
                        t,
                        Status.XFAIL if t.name in expected else Status.PROVED,
                        "failed, as expect_fail declares" if t.name in expected else "",
                        module,
                        cached=True,
                    )
                    for t in theorems
                ]

        start = time.perf_counter()
        check = self.driver.check_file(path)
        elapsed = time.perf_counter() - start
        per = elapsed / max(len(theorems), 1)

        unattributed = _unattributed(check, spans)
        results: list[Result] = []
        for thm in theorems:
            failures = _diagnostics_for(check, thm, spans.get(thm.name))
            proved = not failures and not unattributed
            if proved and thm.name in expected:
                status = Status.XPASS
                detail = "proved, but expect_fail declares it should fail; take it out of expect_fail"
            elif proved:
                status, detail = Status.PROVED, ""
            elif thm.name in expected:
                # No residual goal and no stub: nobody is meant to prove it.
                status, detail = Status.XFAIL, "failed, as expect_fail declares"
            else:
                status = Status.FAILED
                detail = _explain(failures or unattributed, thm, self._residual(thm))
                self._write_stub(module, thm)
            if self.cache is not None:
                self.cache.put(keys[thm.name], {"ok": proved})
            results.append(
                self._result(kernel, thm, status, detail, module, duration=per)
            )
        return results

    def _residual(self, thm: LeanTheorem) -> str | None:
        """What was still unproved after normalisation, if Lean will tell us."""
        if self.driver is None:
            return None
        return self.driver.residual_goal(emit_explain_module(thm))

    def _write_stub(self, module: str, thm: LeanTheorem) -> None:
        """Give the user somewhere to finish the proof by hand."""
        existing = self.project.read_proofs(module)
        if thm.name in existing:
            return
        body = f"{thm.statement} := by\n  sorry\n"
        self.project.append_stub(module, thm.name, thm.statement_hash, body)

    def _key(self, thm: LeanTheorem) -> CacheKey:
        if self._library is None:
            self._library = self.project.library_hash()
        return CacheKey(
            statement_hash=thm.statement_hash,
            defs_hash=hash_text(*thm.defs),
            proof_hash="auto",
            toolchain=self.project.toolchain(),
            mathlib_rev=self.project.mathlib_rev(),
            library_hash=self._library,
        )

    def _result(
        self,
        kernel,
        thm: LeanTheorem,
        status: Status,
        detail: str,
        module: str,
        *,
        cached: bool = False,
        duration: float = 0.0,
    ) -> Result:
        o = thm.obligation
        found = search_witness(o, explicit=getattr(kernel, "witnesses", ()))
        return Result(
            kernel=kernel.name,
            property_name=o.property_name,
            theorem=thm.name,
            status=status,
            detail=detail,
            source=o.source,
            duration=duration,
            cached=cached,
            symbolic=o.is_symbolic,
            dim_vars=o.dim_vars,
            side_conditions=tuple(sc.description for sc in thm.side_conditions),
            statement=thm.statement,
            lean_file=str(self.project.generated_file(module)),
            witnessed=found.found,
            witness_detail=found.detail,
        )


def _has_line(source: str) -> bool:
    """Whether `source` ends in `:<line>`."""
    head, _, tail = source.rpartition(":")
    return bool(head) and tail.isdigit()


def _bad(d) -> bool:
    """A `sorry` counts as a failure, not a warning to be tolerated."""
    return d.severity == "error" or d.is_sorry


def _diagnostics_for(check, thm: LeanTheorem, span: tuple[int, int] | None):
    """Diagnostics belonging to this theorem.

    Attribution is by source position: Lean reports a line, and the emitter
    recorded each theorem's line span.  Without the span, one failing theorem
    would have to fail every theorem in the file.
    """
    named = [d for d in check.diagnostics if _bad(d) and thm.name in d.message]
    if span is None:
        return tuple(named)
    lo, hi = span
    positional = [d for d in check.diagnostics if _bad(d) and lo <= d.line <= hi]
    return tuple({id(d): d for d in named + positional}.values())


def _unattributed(check, spans: Mapping[str, tuple[int, int]]):
    """Problems outside every theorem -- a broken generated definition, say.

    Those taint the whole module, so they are reported against each theorem
    rather than quietly dropped.
    """
    if not spans:
        return tuple(d for d in check.diagnostics if _bad(d))
    return tuple(
        d
        for d in check.diagnostics
        if _bad(d) and not any(lo <= d.line <= hi for lo, hi in spans.values())
    )


def _explain(diagnostics, thm: LeanTheorem, residual: str | None = None) -> str:
    if residual:
        return (
            "noether_auto could not discharge this. After normalisation the "
            "goal was:\n"
            + "\n".join("  " + l for l in residual.splitlines())
            + "\nA stub was written to Noether/Proofs/ -- prove it there and "
            "re-run, or check whether the property actually holds."
        )
    if not diagnostics:
        return "Lean rejected the module but attributed no diagnostic"
    lines = []
    for d in diagnostics[:4]:
        if d.is_sorry:
            lines.append("proof incomplete (`sorry`)")
        else:
            first = d.message.strip().splitlines()[0]
            lines.append(f"{d.severity} at line {d.line}: {first}")
    lines.append(
        "noether_auto could not discharge this. A stub was written to "
        "Noether/Proofs/ -- prove it there and re-run."
    )
    return "\n".join(lines)

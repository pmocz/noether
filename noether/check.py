"""The checking engine: kernels -> obligations -> Lean -> results."""

from __future__ import annotations

import re

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from .errors import NoetherError
from .ir.core import Func
from .ir.from_jaxpr import _lean_name
from .ir.guards import is_guarded
from .lean import axioms
from .lean.cache import CacheKey, ProofCache, hash_text
from .lean.driver import LeanDriver
from .lean.emit import emit_def
from .lean.project import LeanProject, default_root, module_name
from .lean.theorem import (
    LeanTheorem,
    accuracy_gap,
    build_theorem,
    default_tactic,
    emit_explain_module,
    emit_module,
    emit_spec_module,
    is_equation,
)
from .report import Result, Status
from .spec.prop import Accuracy
from .witness import search as search_witness

if TYPE_CHECKING:
    from .api import KernelSpec

_RESTS_ON_SORRY = "this proof uses a lemma that is not proved: Lean reports a `sorry` behind it"

_SOURCE_LINE = re.compile(r"^\s*(?:Source:|-- kernel source:) (\S+)$", re.MULTILINE)


@dataclass(frozen=True)
class _Callee:
    """What the kernels that call a kernel need from it."""

    #: Its Lean module under `Generated/`, and the module holding its proved theorems.
    module: str
    spec: str
    #: Its definition's name, and the definition with the dimensions renamed, which a call
    #: must match to be proved through the theorems.
    name: str
    signature: str
    head: str
    #: A partial operation inside (a division, a square root). Its theorems then carry domain
    #: hypotheses about its insides, which a caller cannot state, so callers unfold it.
    guarded: bool
    #: Each proved theorem, with the tactic block that proved it.
    proved: tuple[tuple[LeanTheorem, str], ...] = ()

    def fingerprint(self) -> str:
        """What a caller's proof can depend on: the definition's type and what is proved."""
        return hash_text(
            self.head, *(t.statement + ("=" if is_equation(t) else "") for t, _ in self.proved)
        )


def _shape_free(func: Func) -> str:
    """The definition with its dimensions renamed by position, so that a call at `m` matches
    a kernel declared at `n`."""
    text = emit_def(func)
    for i, d in enumerate(func.dim_vars):
        text = re.sub(rf"\b{re.escape(d)}\b", f"_d{i}", text)
    return text


def _called_kernels(kernel: KernelSpec, obligations) -> list[str]:
    if isinstance(obligations, NoetherError):
        return []
    return sorted(
        {
            f.kernel
            for o in obligations
            for f in o.func.all_funcs()
            if f.kernel and f.kernel != kernel.name
        }
    )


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
    #: What each drifted module would now read, for the diff `noether emit --check` prints.
    regenerated: dict[Path, str] = field(default_factory=dict)
    _library: str | None = None
    #: Each checked kernel's `_Callee`, by kernel name, for the kernels that call it.
    _callees: dict[str, _Callee] = field(default_factory=dict)
    _theorems: dict[str, list[LeanTheorem]] = field(default_factory=dict)
    _built_specs: set[str] = field(default_factory=set)
    #: The Lean module each kernel was given, by kernel name and source file; and which
    #: source file each module was given to in this run.
    _modules: dict[tuple[str, str], str] = field(default_factory=dict)
    _claimed: dict[str, Path] = field(default_factory=dict)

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
        traced = self._trace(kernels)
        for i in self._order(traced):
            kernel, obligations = traced[i]
            out = self._check_kernel(kernel, emit_only=emit_only, built=obligations)
            self._record(kernel, obligations, out)
            results.extend(out)
        if self.cache is not None and self.use_cache:
            self.cache.save()
        return results

    def _trace(self, kernels: Sequence[KernelSpec]) -> list[tuple[KernelSpec, object]]:
        """Each kernel with its obligations, or the error that stopped them, traced in the
        order given (the order decides which of two same-named helpers keeps the plain
        name). A kernel that one of them calls follows, though not asked for: the caller's
        proofs rest on its theorems."""
        from .api import registry

        known = {k.name: k for k in registry()}
        traced: list[tuple[KernelSpec, object]] = []
        queue = list(kernels)
        while queue:
            kernel = queue.pop(0)
            try:
                obligations: object = kernel.build_obligations()
            except NoetherError as exc:
                obligations = exc
            traced.append((kernel, obligations))
            names = {k.name for k, _ in traced} | {k.name for k in queue}
            queue += [known[n] for n in _called_kernels(kernel, obligations) if n in known and n not in names]
        return traced

    @staticmethod
    def _order(traced: Sequence[tuple[KernelSpec, object]]) -> list[int]:
        """Indices into `traced`, each kernel after the kernels it calls."""
        by_name: dict[str, list[int]] = {}
        for i, (k, _) in enumerate(traced):
            by_name.setdefault(k.name, []).append(i)
        order: list[int] = []
        done: set[int] = set()

        def visit(i: int) -> None:
            if i in done:
                return
            done.add(i)
            for name in _called_kernels(*traced[i]):
                for j in by_name.get(name, []):
                    visit(j)
            order.append(i)

        for i in range(len(traced)):
            visit(i)
        return order

    def _opaque(self, kernel: KernelSpec, obligations) -> dict[str, str]:
        """The calls this kernel's theorems see only through the callee's proved theorems,
        as definition name -> module. Decided from the code alone, not from which proofs
        passed, so the generated module is the same with or without Lean."""
        out: dict[str, str] = {}
        for o in obligations:
            for f in o.func.all_funcs():
                if not f.kernel or f.kernel == kernel.name:
                    continue
                c = self._callees.get(f.kernel)
                if c is None or c.guarded or f.name != c.name:
                    continue
                if _shape_free(f) == c.signature:
                    out[f.name] = c.spec
        return out

    def _record(self, kernel: KernelSpec, obligations, results: Sequence[Result]) -> None:
        """Keep what callers need from this kernel: its definition and its proved theorems."""
        if isinstance(obligations, NoetherError) or not obligations:
            return
        own = _lean_name(kernel.name)
        func = next(
            (f for f in obligations[0].func.all_funcs() if f.name == own and f.kernel is None),
            None,
        )
        if func is None:
            return
        module = self._module(kernel)
        theorems = {t.name: t for t in self._theorems.get(kernel.name, [])}
        bodies = self.project.read_proof_bodies(module)
        proved: list[tuple[LeanTheorem, str]] = []
        for r in results:
            t = theorems.get(r.theorem)
            if t is not None and r.status is Status.PROVED:
                proved.append((t, default_tactic(t)))
            elif t is not None and r.status is Status.PROVED_MANUAL and t.name in bodies:
                proved.append((t, bodies[t.name]))
        self._callees[kernel.name] = _Callee(
            module=module,
            spec=self.project.spec_module(module),
            name=func.name,
            signature=_shape_free(func),
            head=emit_def(func).split("\n", 1)[0],
            guarded=is_guarded(func),
            proved=tuple(proved),
        )

    def _callee(self, spec: str) -> _Callee:
        return next(c for c in self._callees.values() if c.spec == spec)

    def _prepare(self, theorems: Sequence[LeanTheorem]) -> str | None:
        """Write and build the module of every kernel these theorems see through its proved
        theorems, and the modules those import. The reason, when one does not build."""
        for _, spec in sorted({u for t in theorems for u in t.uses}):
            if spec in self._built_specs:
                continue
            c = self._callee(spec)
            failed = self._prepare([t for t, _ in c.proved])
            if failed:
                return failed
            self.project.write_spec(c.module, emit_spec_module(spec, c.name, c.proved))
            built = self.driver.build_module(spec)
            if not built.ok:
                log = (built.stdout + built.stderr).strip().splitlines()
                return (
                    f"the proved theorems of `{c.name}` did not build as {spec}, which "
                    "this kernel's theorems import:\n" + "\n".join(log[-15:])
                )
            self._built_specs.add(spec)
        return None

    def _uses_note(self, kernel: KernelSpec, thm: LeanTheorem) -> str:
        """Which called kernels the proof saw only through their theorems, and which."""
        lines = []
        for name, spec in thm.uses:
            c = self._callee(spec)
            props = ", ".join(t.obligation.property_name for t, _ in c.proved) or "none"
            lines.append(f"`{name}` is used through its proved theorems ({props}).")
        return " ".join(lines)

    def _module(self, kernel: KernelSpec) -> str:
        """The Lean module holding a kernel's theorems: named after the function, or, when a
        kernel of the same name in another file already has that module, after the function and
        its file (`radiation/limiters.py`'s `double` is `RadiationLimitersDouble`). Private
        helpers with common names (`flux`, `step`, `_minmod`) repeat across the files of a
        solver; renaming them to suit the prover would be backwards.

        A module already holding this file's kernel keeps it, so a name does not change between
        runs, or when the other kernel is deleted."""
        mine = self._source_file(kernel)
        key = (kernel.name, str(mine))
        if key in self._modules:
            return self._modules[key]
        plain = module_name(kernel.name)
        chosen = plain
        if mine is not None:
            qualified = self._qualified_module(kernel.name, mine)
            if self._owners(qualified) == {mine}:
                chosen = qualified
            elif self._owners(plain) - {mine} and not self._owners(qualified) - {mine}:
                chosen = qualified
            self._claimed.setdefault(chosen, mine)
        self._modules[key] = chosen
        return chosen

    def _source_file(self, kernel: KernelSpec) -> Path | None:
        if kernel.source is None or kernel.source.startswith("<"):
            return None
        return Path(kernel.source.rsplit(":", 1)[0] if _has_line(kernel.source) else kernel.source).resolve()

    def _qualified_module(self, name: str, source: Path) -> str:
        """The module name of kernel `name` in file `source`: its path relative to the
        repository (or the file and its directory, outside it), then the function's name."""
        try:
            parts = source.with_suffix("").relative_to(self.source_root.resolve()).parts
        except ValueError:
            parts = source.with_suffix("").parts[-2:]
        return module_name("_".join([*parts, name]))

    def _owners(self, module: str) -> set[Path]:
        """The source files whose kernels a module holds: the ones its generated file records
        that exist in this checkout, and the one it was given to in this run."""
        out: set[Path] = set()
        if module in self._claimed:
            out.add(self._claimed[module])
        path = self.project.generated_file(module)
        if path.exists():
            for m in _SOURCE_LINE.findall(path.read_text()):
                p = Path(m.rsplit(":", 1)[0] if _has_line(m) else m)
                p = p if p.is_absolute() else self.source_root / p
                # An absolute recorded path from another checkout names a file that is not
                # there: only a recorded file that exists here is an owner.
                if p.exists():
                    out.add(p.resolve())
        return out

    def _module_clash(self, kernel: KernelSpec, module: str) -> str | None:
        """Two kernels with one name in different files would share a module, each run
        overwriting the other's theorems and appending stubs to the other's hand proofs. Each
        gets its own module (`_module`); this is the case where that failed too."""
        mine = self._source_file(kernel)
        if mine is None:
            return None
        others = sorted(str(p) for p in self._owners(module) - {mine})
        if not others:
            return None
        path = self.project.generated_file(module)
        return (
            f"the Lean module {module} already holds theorems for a kernel named "
            f"{kernel.name!r} in {others[0]}; checking this one would overwrite them and "
            f"mix stubs into {self.project.proof_file(module).name}. Rename one of the two "
            f"functions (or, if the kernel moved here, delete {path})."
        )

    def _check_kernel(
        self, kernel: KernelSpec, *, emit_only: bool, built: object = None
    ) -> list[Result]:
        module = self._module(kernel)
        try:
            obligations = kernel.build_obligations() if built is None else built
            if isinstance(obligations, NoetherError):
                raise obligations
        except NoetherError as exc:
            return [
                Result(
                    kernel=kernel.name,
                    property_name=p.describe(),
                    theorem="<not built>",
                    status=Status.ERROR,
                    detail=str(exc),
                    source=kernel.source,
                    **_declared_scope(kernel),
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
                    **_declared_scope(kernel),
                )
                for p in kernel.properties
            ]

        opaque = self._opaque(kernel, obligations)
        theorems = [build_theorem(o, opaque) for o in obligations]
        self._theorems[kernel.name] = theorems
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

        text, spans = emit_module(auto, proofs={}, source=self._relative, defs_only=hand)
        if kernel.source is not None:
            # Recorded even when every theorem is hand-proved, so `_module_clash` can tell.
            text = text.rstrip("\n") + f"\n\n-- kernel source: {self._relative(kernel.source)}\n"
        if self.frozen:
            path = self.project.generated_file(module)
            if not path.exists() or path.read_text() != text:
                self.drifted.append(path)
                self.regenerated[path] = text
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
        failed = self._prepare(theorems)
        if failed:
            return [self._result(kernel, t, Status.ERROR, failed, module) for t in theorems]
        bodies = self.project.read_proof_bodies(module)
        text, spans = emit_module(
            theorems,
            proofs={t.name: bodies.get(t.name, "sorry") for t in theorems},
            preamble=self.project.read_proof_preamble(module),
        )
        path = self.project.manual_check_file(module)
        path.write_text(text + axioms.query([t.name for t in theorems]))
        start = time.perf_counter()
        check = self.driver.check_file(path)
        per = (time.perf_counter() - start) / len(theorems)
        rests_on = axioms.read([d.message for d in check.diagnostics])
        unattributed = _unattributed(check, spans)
        results: list[Result] = []
        for thm in theorems:
            failures = _diagnostics_for(check, thm, spans.get(thm.name))
            if axioms.SORRY in rests_on.get(thm.name, ()) and not failures:
                status, detail = Status.FAILED, _RESTS_ON_SORRY
            elif not failures and not unattributed:
                status, detail = Status.PROVED_MANUAL, ""
            else:
                status = Status.FAILED
                detail = "the hand-written proof in {} does not check:\n{}".format(
                    self.project.proof_file(module),
                    _explain(failures or unattributed, thm).rsplit("\n", 1)[0],
                )
            results.append(
                self._result(
                    kernel, thm, status, detail, module, duration=per, rests_on=rests_on.get(thm.name)
                )
            )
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
                        rests_on=cached[t.name].get("axioms"),
                    )
                    for t in theorems
                ]

        failed = self._prepare(theorems)
        if failed:
            return [self._result(kernel, t, Status.ERROR, failed, module) for t in theorems]
        copy = self.project.auto_check_file(module)
        text = path.read_text()
        copy.write_text(text + axioms.query([t.name for t in theorems]))
        start = time.perf_counter()
        check = self.driver.check_file(copy)
        elapsed = time.perf_counter() - start
        per = elapsed / max(len(theorems), 1)
        rests_on = axioms.read([d.message for d in check.diagnostics])

        unattributed = _unattributed(check, spans)
        results: list[Result] = []
        for thm in theorems:
            failures = _diagnostics_for(check, thm, spans.get(thm.name))
            unfinished = axioms.SORRY in rests_on.get(thm.name, ())
            proved = not failures and not unattributed and not unfinished
            if proved and thm.name in expected:
                status = Status.XPASS
                detail = "proved, but expect_fail declares it should fail; take it out of expect_fail"
            elif proved:
                status, detail = Status.PROVED, self._uses_note(kernel, thm)
            elif rejected := _statement_error(failures, thm, text):
                # Before `expect_fail`: a claim that Lean never read has not failed.
                status, detail = Status.ERROR, _explain_rejected(rejected)
            elif broken := next(filter(_unread, unattributed), None):
                # Nor has one about a definition that Lean rejected.
                status, detail = Status.ERROR, _explain_rejected(broken.message.strip(), "a definition")
            elif thm.name in expected:
                # No residual goal and no stub: nobody is meant to prove it.
                status, detail = Status.XFAIL, "failed, as expect_fail declares"
                if isinstance(thm.obligation.conclusion, Accuracy):
                    detail += ". " + accuracy_gap(thm.obligation.conclusion)
            elif isinstance(thm.obligation.conclusion, Accuracy):
                status = Status.FAILED
                detail = accuracy_gap(thm.obligation.conclusion) + (
                    "\nA stub was written to Noether/Proofs/ -- prove it there and re-run, or "
                    "check whether the property actually holds."
                )
                self._write_stub(module, thm)
            elif unfinished and not failures and not unattributed:
                status, detail = Status.FAILED, _RESTS_ON_SORRY
            else:
                status = Status.FAILED
                detail = _explain(failures or unattributed, thm, self._residual(thm))
                if thm.uses:
                    detail += (
                        "\n" + self._uses_note(kernel, thm) + " A proof that needs more of a "
                        "called kernel needs that property proved on it first."
                    )
                self._write_stub(module, thm)
            # An error is no outcome: cached, it would come back as the failure `expect_fail` declares.
            if self.cache is not None and status is not Status.ERROR:
                entry = {"ok": proved, "axioms": rests_on.get(thm.name)}
                self.cache.put(keys[thm.name], entry)
            results.append(
                self._result(
                    kernel, thm, status, detail, module, duration=per, rests_on=rests_on.get(thm.name)
                )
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
        # A called kernel's body is not in the key, only its type and what is proved about
        # it: it is irreducible where it is used, so the proof cannot depend on more.
        specs = [self._callee(spec).fingerprint() for _, spec in thm.uses]
        return CacheKey(
            statement_hash=thm.statement_hash,
            defs_hash=hash_text(*thm.defs, *specs),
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
        rests_on: Sequence[str] | None = None,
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
            unstated_domain=o.total and is_guarded(o.func),
            statement=thm.statement,
            lean_file=str(self.project.generated_file(module)),
            witnessed=found.found,
            witness_detail=found.detail,
            idioms=o.func.idioms,
            axioms=None if rests_on is None else tuple(rests_on),
        )


def _declared_scope(kernel: KernelSpec) -> dict:
    """The scope a kernel's theorems would have, read off its declared shapes: what a result
    reports for a kernel that was refused before any theorem was built. A kernel declared at
    `(2, "n")` is not one at fixed shapes because it failed to lower."""
    from .typing import flatten_specs

    names: list[str] = []
    try:
        specs = flatten_specs(kernel.specs)
    except Exception:  # noqa: BLE001 - only a label; a spec that does not flatten has none
        return {}
    for spec in specs.values():
        for n in spec.symbolic_names:
            if n not in names:
                names.append(n)
    return {"symbolic": bool(names), "dim_vars": tuple(sorted(names))}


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


def _statement_error(failures, thm: LeanTheorem, text: str) -> str | None:
    """Lean's complaint about the statement itself, if it has one: an error above the first line
    of the proof. Lean also reports there what a proof left open and a budget it ran out of."""
    head = f"{thm.statement} := by\n"
    at = text.find(head)
    if at < 0:
        return None
    proof = text.count("\n", 0, at + len(head)) + 1
    for d in failures:
        if 0 < d.line < proof and _unread(d):
            return d.message.strip()
    return None


def _unread(d) -> bool:
    """Whether Lean gave up on the text itself, not on a proof: a goal left open or a budget that
    ran out says that it read the claim."""
    of_the_proof = ("unsolved goals", "timeout", "maximum recursion depth")
    return d.severity == "error" and not any(s in d.message for s in of_the_proof)


def _explain_rejected(message: str, what: str = "the statement") -> str:
    """For a statement or definition that does not typecheck, which no proof can help."""
    return (
        f"Lean could not read {what} that Noether generated, so nothing was tried:\n"
        + "\n".join("  " + l for l in message.splitlines()[:4])
        + "\nThis is a Noether bug, not a failed proof. Please report it with the kernel."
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

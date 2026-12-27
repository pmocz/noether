"""Running Lean and reading back what it said.

Checking is done with ``lake env lean --json`` on a single file, which
typechecks it against the built support library and reports diagnostics
per-declaration.  ``sorry`` is treated as a *failure*, not a pass: Lean reports
it as a warning, and a tool that let warnings through would turn an unfinished
proof into a green check.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ..errors import LeanNotFound, NoetherError
from .project import LeanProject, find_lake


@dataclass(frozen=True)
class Diagnostic:
    severity: str
    line: int
    column: int
    message: str
    kind: str = ""

    @property
    def is_sorry(self) -> bool:
        return self.kind == "hasSorry"


@dataclass(frozen=True)
class CheckResult:
    ok: bool
    diagnostics: tuple[Diagnostic, ...]
    stdout: str
    stderr: str

    @property
    def errors(self) -> tuple[Diagnostic, ...]:
        return tuple(d for d in self.diagnostics if d.severity == "error")

    @property
    def sorries(self) -> tuple[Diagnostic, ...]:
        return tuple(d for d in self.diagnostics if d.is_sorry)


class LeanDriver:
    def __init__(self, project: LeanProject, *, timeout: int = 900):
        self.project = project
        self.timeout = timeout
        self._built = False

    # -- availability ----------------------------------------------------

    @staticmethod
    def available() -> bool:
        try:
            find_lake()
        except LeanNotFound:
            return False
        return True

    def _run(self, args: list[str], *, timeout: int | None = None):
        lake = find_lake()
        return subprocess.run(
            [lake, *args],
            cwd=self.project.root,
            capture_output=True,
            text=True,
            timeout=timeout or self.timeout,
        )

    # -- building --------------------------------------------------------

    def build_support(self, *, force: bool = False) -> CheckResult:
        """Build the hand-written support library.  Cheap after the first run."""
        if self._built and not force:
            return CheckResult(True, (), "", "")
        proc = self._run(["build", "Noether"], timeout=max(self.timeout, 1800))
        ok = proc.returncode == 0
        self._built = ok
        if not ok:
            raise NoetherError(
                "the Noether Lean support library failed to build -- this is a "
                "library bug, not a problem with your kernel:\n"
                + (proc.stdout or "")
                + (proc.stderr or "")
            )
        return CheckResult(ok, (), proc.stdout, proc.stderr)

    # -- checking --------------------------------------------------------

    def check_file(self, path: Path) -> CheckResult:
        self.build_support()
        rel = path.relative_to(self.project.root)
        proc = self._run(["env", "lean", "--json", str(rel)])
        diags = _parse_json_diagnostics(proc.stdout)
        ok = proc.returncode == 0 and not any(
            d.severity == "error" or d.is_sorry for d in diags
        )
        return CheckResult(ok, tuple(diags), proc.stdout, proc.stderr)

    def build_module(self, module: str) -> CheckResult:
        """Build one module, and what it imports, so that other files can import it."""
        self.build_support()
        proc = self._run(["build", module])
        return CheckResult(proc.returncode == 0, (), proc.stdout, proc.stderr)

    def residual_goal(self, text: str) -> str | None:
        """Typecheck a throwaway module and return its ``trace_state`` output.

        Used only to explain a failure, so a failure *here* is not worth
        surfacing -- the caller falls back to Lean's raw diagnostic.
        """
        scratch = self.project.root / "Noether" / "Generated" / "_Explain.lean"
        try:
            scratch.parent.mkdir(parents=True, exist_ok=True)
            scratch.write_text(text)
            result = self.check_file(scratch)
        except (OSError, subprocess.TimeoutExpired, NoetherError):
            return None
        finally:
            scratch.unlink(missing_ok=True)
        goals = [
            d.message.strip()
            for d in result.diagnostics
            if d.severity not in ("error",) and "⊢" in d.message
        ]
        return goals[0] if goals else None

    def version(self) -> str:
        try:
            proc = self._run(["--version"], timeout=60)
            return proc.stdout.strip().splitlines()[0] if proc.stdout else "unknown"
        except (LeanNotFound, subprocess.TimeoutExpired, IndexError):
            return "unknown"


def _parse_json_diagnostics(stdout: str) -> list[Diagnostic]:
    out: list[Diagnostic] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        pos = obj.get("pos") or {}
        out.append(
            Diagnostic(
                severity=str(obj.get("severity", "information")),
                line=int(pos.get("line", 0)),
                column=int(pos.get("column", 0)),
                message=str(obj.get("data", "")),
                kind=str(obj.get("kind", "")),
            )
        )
    return out

"""Locating and writing the Lean project.

The layout rule that matters: **generated statements and human proofs live in
different files.**  ``Noether/Generated/`` is overwritten on every run;
``Noether/Proofs/`` never is.  Regeneration must not be able to destroy a proof
someone spent an afternoon on.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from ..errors import LeanNotFound, NoetherError

#: Marker written into proof stubs so staleness can be detected later.
STMT_MARKER = re.compile(
    r"^--\s*noether:\s*(?P<name>[A-Za-z_][A-Za-z_0-9']*)\s+"
    r"stmt-hash=(?P<hash>[0-9a-f]+)",
    re.MULTILINE,
)
#: A declaration at the left margin: where a hand-written proof's tactic block ends if a helper
#: lemma follows it before the next marker.
_TOP_LEVEL_DECL = re.compile(
    r"^(?:/--|@\[|(?:private |protected |noncomputable )*"
    r"(?:theorem|lemma|def|abbrev|instance|example|open|section|set_option)\b)",
    re.MULTILINE,
)


def module_name(stem: str) -> str:
    """A Python file/function stem to a Lean module component."""
    parts = re.split(r"[^A-Za-z0-9]+", stem)
    return "".join(p[:1].upper() + p[1:] for p in parts if p) or "Kernel"


@dataclass(frozen=True)
class LeanProject:
    root: Path

    @property
    def generated_dir(self) -> Path:
        return self.root / "Noether" / "Generated"

    @property
    def proofs_dir(self) -> Path:
        return self.root / "Noether" / "Proofs"

    def generated_file(self, module: str) -> Path:
        return self.generated_dir / f"{module}.lean"

    def proof_file(self, module: str) -> Path:
        return self.proofs_dir / f"{module}.lean"

    def ensure_dirs(self) -> None:
        self.generated_dir.mkdir(parents=True, exist_ok=True)
        self.proofs_dir.mkdir(parents=True, exist_ok=True)

    def spec_module(self, module: str) -> str:
        """The Lean module holding a kernel's proved theorems for its callers."""
        return f"Noether.Generated.Spec.{module}"

    def spec_file(self, module: str) -> Path:
        return self.generated_dir / "Spec" / f"{module}.lean"

    def write_spec(self, module: str, text: str) -> Path:
        """Write a spec module, leaving the file alone when the text is unchanged so that
        `lake` keeps its build. The directory ignores itself: each module is rebuilt from
        `Generated/` and `Proofs/` whenever a caller needs it."""
        path = self.spec_file(module)
        path.parent.mkdir(parents=True, exist_ok=True)
        ignore = path.parent / ".gitignore"
        if not ignore.exists():
            ignore.write_text("# Rebuilt by `noether check` when a caller needs it.\n*\n")
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
        return path

    def write_generated(self, module: str, text: str) -> Path:
        self.ensure_dirs()
        path = self.generated_file(module)
        path.write_text(text)
        return path

    def read_proofs(self, module: str) -> dict[str, str]:
        """Theorem name -> recorded statement hash, from the manual proof file."""
        path = self.proof_file(module)
        if not path.exists():
            return {}
        text = path.read_text()
        return {m.group("name"): m.group("hash") for m in STMT_MARKER.finditer(text)}

    def read_proof_bodies(self, module: str) -> dict[str, str]:
        """Theorem name -> the tactic block of its hand-written proof.

        The block is everything after the theorem's `:= by` up to the next marker, the next
        declaration at the left margin (a helper lemma written between two proofs), or the end
        of the namespace, re-indented so it can stand under the generated statement.
        """
        return self._read_proof_file(module)[0]

    def read_proof_preamble(self, module: str) -> str:
        """The hand-written proof file's own declarations: helper lemmas and definitions written
        before the first proof or between proofs. The check compiles them ahead of the
        theorems, so a proof can use them."""
        return self._read_proof_file(module)[1]

    def _read_proof_file(self, module: str) -> tuple[dict[str, str], str]:
        path = self.proof_file(module)
        if not path.exists():
            return {}, ""
        text = path.read_text().split("\nend Noether.Generated", 1)[0]
        marks = list(STMT_MARKER.finditer(text))
        extra: list[str] = []
        opening = text.find("namespace Noether.Generated\n")
        if opening >= 0 and marks:
            extra.append(text[opening + len("namespace Noether.Generated\n") : marks[0].start()])
        bodies: dict[str, str] = {}
        for k, m in enumerate(marks):
            end = marks[k + 1].start() if k + 1 < len(marks) else len(text)
            chunk = text[m.end() : end]
            at = chunk.find(":= by")
            if at < 0:
                continue
            rest = chunk[at + len(":= by") :]
            decl = _TOP_LEVEL_DECL.search(rest)
            if decl is not None:
                extra.append(rest[decl.start() :])
                rest = rest[: decl.start()]
            lines = [line for line in rest.splitlines() if line.strip()]
            if not lines:
                continue
            indent = min(len(line) - len(line.lstrip()) for line in lines)
            bodies[m.group("name")] = "\n  ".join(line[indent:] for line in lines)
        preamble = "\n".join(e.strip("\n") for e in extra if e.strip())
        return bodies, preamble

    def manual_check_file(self, module: str) -> Path:
        """Where a module's hand-written proofs are checked against the generated statements:
        outside the library, so a broken proof cannot break `lake build`."""
        path = self.root / ".lake" / "noether" / f"{module}Manual.lean"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def auto_check_file(self, module: str) -> Path:
        """Where a module's generated theorems are checked: a copy of the generated file, which
        also asks Lean for their axioms. The committed file has only the theorems."""
        path = self.root / ".lake" / "noether" / f"{module}.lean"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def append_stub(self, module: str, name: str, stmt_hash: str, body: str) -> Path:
        """Add a proof stub, creating the file if needed.  Never overwrites."""
        self.ensure_dirs()
        path = self.proof_file(module)
        if not path.exists():
            path.write_text(_PROOF_HEADER.format(module=module))
        with path.open("a") as fh:
            fh.write(f"\n-- noether: {name} stmt-hash={stmt_hash}\n")
            fh.write(body)
            fh.write("\n")
        return path

    def library_hash(self) -> str:
        """A hash of the support library the theorems are checked against: every `.lean`
        file under `Noether/` other than the generated statements and the hand proofs, and
        the lakefile. A change to a definition, a lemma or `noether_auto` changes it."""
        lib = self.root / "Noether"
        skip = {self.generated_dir, self.proofs_dir}
        files = [self.root / "lakefile.toml", self.root / "Noether.lean"]
        files += sorted(
            p for p in lib.rglob("*.lean") if not any(d in p.parents for d in skip)
        )
        h = hashlib.sha256()
        for f in files:
            if f.exists():
                h.update(f.relative_to(self.root).as_posix().encode())
                h.update(b"\0")
                h.update(f.read_bytes())
                h.update(b"\0")
        return h.hexdigest()[:16]

    def toolchain(self) -> str:
        f = self.root / "lean-toolchain"
        return f.read_text().strip() if f.exists() else "unknown"

    def mathlib_rev(self) -> str:
        manifest = self.root / "lake-manifest.json"
        if not manifest.exists():
            return "unknown"
        import json

        try:
            data = json.loads(manifest.read_text())
        except json.JSONDecodeError:
            return "unknown"
        for pkg in data.get("packages", []):
            if pkg.get("name") == "mathlib":
                return str(pkg.get("rev", "unknown"))[:12]
        return "unknown"


_PROOF_HEADER = """import Noether
import Noether.Generated.{module}

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated
"""


def default_root(start: Path | None = None) -> Path:
    """Find the Lean project: ``$NOETHER_LEAN_ROOT``, else a ``lean/`` directory
    at or above the working directory, else the copy shipped with the package."""
    env = os.environ.get("NOETHER_LEAN_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    here = (start or Path.cwd()).resolve()
    for d in [here, *here.parents]:
        cand = d / "lean"
        if (cand / "lakefile.toml").exists():
            return cand
    checkout = Path(__file__).resolve().parents[2] / "lean"
    if (checkout / "lakefile.toml").exists():
        return checkout  # running from a clone of noether itself
    raise NoetherError(
        "could not locate the Noether Lean project. Run `noether init` from "
        "your project root, or set NOETHER_LEAN_ROOT."
    )


def packaged_lean() -> Path:
    """The Lean project `noether init` copies: `noether/_lean` in an installed wheel, or
    `lean/` in a clone of the repository."""
    here = Path(__file__).resolve()
    for cand in (here.parents[1] / "_lean", here.parents[2] / "lean"):
        if (cand / "lakefile.toml").exists():
            return cand
    raise NoetherError(
        "this noether installation has no Lean project to copy; reinstall it from a release "
        "or a clone of the repository"
    )


#: Files at the top of the Lean project that belong to Noether's library.
LIBRARY_TOP = ("lakefile.toml", "lean-toolchain", "lake-manifest.json", "Noether.lean")
#: Directories under `Noether/` that belong to the user's project, not the library.
PROJECT_DIRS = ("Generated", "Proofs")


def library_files(root: Path) -> list[Path]:
    """Noether's Lean library inside the project at `root`, as paths relative to it: what
    `noether init` copies in and refreshes."""
    files = [Path(f) for f in LIBRARY_TOP if (root / f).exists()]
    lib = root / "Noether"
    if lib.is_dir():
        files += sorted(
            p.relative_to(root)
            for p in lib.rglob("*.lean")
            if p.relative_to(lib).parts[0] not in PROJECT_DIRS
        )
    return files


@dataclass(frozen=True)
class LibraryDiff:
    """How a project's copy of the library differs from the installed noether's."""

    changed: list[Path]
    missing: list[Path]
    extra: list[Path]

    @property
    def outdated(self) -> bool:
        return bool(self.changed or self.missing)


def diff_library(source: Path, target: Path) -> LibraryDiff:
    """Compare the library in `target` with the one in `source`. `extra` lists files only the
    target has, which may be the user's own."""
    theirs = set(library_files(source))
    ours = set(library_files(target))
    changed = sorted(
        f for f in theirs & ours if (source / f).read_bytes() != (target / f).read_bytes()
    )
    return LibraryDiff(changed, sorted(theirs - ours), sorted(ours - theirs))


def sync_library(source: Path, target: Path) -> LibraryDiff:
    """Copy every library file that differs or is missing from `source` into `target`. The
    generated statements, the hand proofs and files only the target has are left alone."""
    diff = diff_library(source, target)
    for f in diff.changed + diff.missing:
        (target / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / f, target / f)
    return diff


def outdated_library(project_root: Path) -> LibraryDiff | None:
    """The difference between the project's library and the installed noether's, or None when
    they match or the project is noether's own."""
    try:
        source = packaged_lean()
    except NoetherError:
        return None
    if source.resolve() == project_root.resolve():
        return None
    diff = diff_library(source, project_root)
    return diff if diff.outdated else None


def find_lake() -> str:
    lake = shutil.which("lake")
    if lake:
        return lake
    elan = Path.home() / ".elan" / "bin" / "lake"
    if elan.exists():
        return str(elan)
    raise LeanNotFound()

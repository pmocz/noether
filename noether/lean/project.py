"""Locating and writing the Lean project.

The layout rule that matters: **generated statements and human proofs live in
different files.**  ``Noether/Generated/`` is overwritten on every run;
``Noether/Proofs/`` never is.  Regeneration must not be able to destroy a proof
someone spent an afternoon on.
"""

from __future__ import annotations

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
    packaged = Path(__file__).resolve().parents[2] / "lean"
    if (packaged / "lakefile.toml").exists():
        return packaged
    raise NoetherError(
        "could not locate the Noether Lean project. Run `noether init` from "
        "your project root, or set NOETHER_LEAN_ROOT."
    )


def find_lake() -> str:
    lake = shutil.which("lake")
    if lake:
        return lake
    elan = Path.home() / ".elan" / "bin" / "lake"
    if elan.exists():
        return str(elan)
    raise LeanNotFound()

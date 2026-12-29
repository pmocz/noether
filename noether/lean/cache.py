"""Content-addressed proof cache.

Lean is slow; unchanged kernels should not pay for it twice.  The key includes
the toolchain, the Mathlib revision and a hash of Noether's own Lean library, so
changing any of them invalidates every entry rather than letting a stale result
survive a change in the ambient theory.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

CACHE_VERSION = 3  # entries record the axioms of each proof


@dataclass(frozen=True)
class CacheKey:
    statement_hash: str
    defs_hash: str
    proof_hash: str
    toolchain: str
    mathlib_rev: str
    library_hash: str

    def digest(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:20]


class ProofCache:
    def __init__(self, path: Path):
        self.path = path
        self._data: dict[str, Any] = {"version": CACHE_VERSION, "entries": {}}
        if path.exists():
            try:
                loaded = json.loads(path.read_text())
                if loaded.get("version") == CACHE_VERSION:
                    self._data = loaded
            except (json.JSONDecodeError, OSError):
                pass  # a corrupt cache is a slow run, not an error

    @property
    def entries(self) -> dict[str, Any]:
        return self._data.setdefault("entries", {})

    def get(self, key: CacheKey) -> dict | None:
        return self.entries.get(key.digest())

    def put(self, key: CacheKey, value: dict) -> None:
        self.entries[key.digest()] = value

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, indent=1, sort_keys=True))

    def clear(self) -> None:
        self._data["entries"] = {}


def hash_text(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode())
        h.update(b"\0")
    return h.hexdigest()[:16]

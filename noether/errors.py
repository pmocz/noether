"""Noether's exception hierarchy.

Every failure mode here is a *refusal to model something*, never a silent
approximation.  If Noether cannot faithfully translate a construct it raises,
because a theorem about the wrong program is worse than no theorem.
"""

from __future__ import annotations


class NoetherError(Exception):
    """Base class for all Noether errors."""


class UnsupportedPrimitive(NoetherError):
    """A JAX primitive has no entry in the registry."""

    def __init__(self, prim: str, hint: str | None = None, source: str | None = None):
        self.prim = prim
        msg = f"unsupported JAX primitive {prim!r}"
        if source:
            msg += f" (from {source})"
        if hint:
            msg += f"\n  hint: {hint}"
        msg += (
            "\n  Noether refuses to guess semantics. Register it with "
            "`noether.ir.registry.register(...)` or rewrite the kernel using "
            "supported ops (`noether.supported_primitives()` lists them)."
        )
        super().__init__(msg)


class UnsupportedShape(NoetherError):
    """A shape could not be represented in the symbolic dimension algebra."""


class ShapeError(NoetherError):
    """An IR term failed its shape check -- always a Noether bug."""


class SpecError(NoetherError):
    """A property specification is malformed."""


class LeanNotFound(NoetherError):
    """The Lean toolchain is unavailable."""

    def __init__(self, detail: str = ""):
        super().__init__(
            "Lean toolchain not found. Noether needs `lake` on PATH to check "
            "proofs.\n"
            "  Install:  curl https://elan.lean-lang.org/elan-init.sh -sSf | sh\n"
            "  Then run: noether init\n"
            "  Without Lean you can still run `noether emit` to inspect the "
            "generated theorems." + (f"\n  ({detail})" if detail else "")
        )


class ProofFailure(NoetherError):
    """Lean rejected a generated theorem."""

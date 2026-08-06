"""Lean 4 backend: emission, project layout, and the build driver."""

from .cache import CacheKey, ProofCache
from .driver import CheckResult, Diagnostic, LeanDriver
from .emit import emit_def, emit_defs, emit_expr, inline, lean_type
from .project import LeanProject, default_root, find_lake, module_name
from .theorem import LeanTheorem, SideCondition, build_theorem, emit_module, emit_prop

__all__ = [
    "CacheKey",
    "CheckResult",
    "Diagnostic",
    "LeanDriver",
    "LeanProject",
    "LeanTheorem",
    "ProofCache",
    "SideCondition",
    "build_theorem",
    "default_root",
    "emit_def",
    "emit_defs",
    "emit_expr",
    "emit_module",
    "emit_prop",
    "find_lake",
    "inline",
    "lean_type",
    "module_name",
]

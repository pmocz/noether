"""Noether -- prove mathematical properties of JAX code through Lean 4.

    import jax.numpy as jnp
    import noether as nth
    from noether import numpy as nnp, Real

    @nth.prove(nth.Conserves(nth.sum, of="u"))
    def fv_step(u: Real["n"], lam: Real[()]) -> Real["n"]:
        F = 0.5 * u**2
        return u - lam * (F - nnp.roll(F, 1))

Then ``noether check``.  A green result means Lean verified the property for
*every* array length and *every* input -- under one large modelling assumption:
floats are treated as real numbers.  Rounding, overflow and the summation order
of ``jnp.sum`` are outside what these theorems say.  ``noether status`` prints
the full ledger.
"""

from __future__ import annotations

import jax.numpy as _jnp

from . import numpy
from .api import KernelSpec, clear_registry, prove, registry, theorem
from .check import Checker
from .errors import (
    LeanNotFound,
    NoetherError,
    ProofFailure,
    ShapeError,
    SpecError,
    UnsupportedPrimitive,
    UnsupportedShape,
)
from .ir.from_jaxpr import supported_primitives
from .ir.registry import all_ops
from .report import Ledger, Result, Status, ledger_from, render
from .spec import (
    Accurate,
    AdjointCorrect,
    Bounded,
    CorrectDerivative,
    Dissipative,
    Equivalent,
    definition,
    InvariantRegion,
    Monotone,
    RematEquivalent,
    SelfAdjoint,
    Stage,
    SummationByParts,
    strang,
    strang5,
    Annihilates,
    ConsistentFlux,
    Distribution,
    FixedPoint,
    Homogeneous,
    Invariant,
    KeepsConstraint,
    PartitionOfUnity,
    Reversible,
    RoundTrip,
    Conserves,
    Custom,
    Equivariant,
    Idempotent,
    Linear,
    MaximumPrinciple,
    Preserves,
    Property,
    Rounded,
    ErrorBound,
    ThermoConsistent,
    and_,
    at,
    eq,
    exact,
    forall_idx,
    ge,
    gt,
    has_deriv,
    implies,
    le,
    lt,
    ne,
    nonneg,
    not_,
    or_,
    positive,
    reverse,
    shift,
)
from .tracing import trace
from .unroll import unrolled
from .typing import Bool, Int, Real
from .roundoff import error_bound
from .validate import validate

__version__ = "0.4.5"

#: Reductions usable as the ``R`` in ``Conserves(R)``.
sum = _jnp.sum
prod = _jnp.prod
mean = _jnp.mean


def supported_ops() -> list[str]:
    """Operations Noether can translate, as they appear in the IR."""
    return sorted(all_ops())


__all__ = [
    "Accurate",
    "AdjointCorrect",
    "Bounded",
    "CorrectDerivative",
    "Dissipative",
    "Equivalent",
    "definition",
    "InvariantRegion",
    "Monotone",
    "RematEquivalent",
    "SelfAdjoint",
    "Stage",
    "SummationByParts",
    "strang",
    "strang5",
    "Annihilates",
    "ConsistentFlux",
    "Distribution",
    "FixedPoint",
    "Homogeneous",
    "Invariant",
    "KeepsConstraint",
    "PartitionOfUnity",
    "Reversible",
    "RoundTrip",
    "Bool",
    "Checker",
    "Conserves",
    "Custom",
    "Equivariant",
    "Idempotent",
    "Int",
    "KernelSpec",
    "LeanNotFound",
    "Ledger",
    "Linear",
    "MaximumPrinciple",
    "NoetherError",
    "Preserves",
    "ProofFailure",
    "Property",
    "Rounded",
    "ErrorBound",
    "ThermoConsistent",
    "Real",
    "Result",
    "ShapeError",
    "SpecError",
    "Status",
    "UnsupportedPrimitive",
    "UnsupportedShape",
    "__version__",
    "and_",
    "at",
    "clear_registry",
    "eq",
    "exact",
    "forall_idx",
    "ge",
    "gt",
    "has_deriv",
    "implies",
    "le",
    "ledger_from",
    "lt",
    "mean",
    "ne",
    "nonneg",
    "not_",
    "numpy",
    "or_",
    "positive",
    "prod",
    "prove",
    "registry",
    "render",
    "reverse",
    "shift",
    "sum",
    "supported_ops",
    "supported_primitives",
    "theorem",
    "trace",
    "validate",
    "error_bound",
]

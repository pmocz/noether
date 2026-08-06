"""Recovering high-level idioms that JAX lowered away.

This module exists because faithful lowering is not sufficient.  Tracing
``jnp.roll(x, 1)`` at a symbolic length ``n`` produces

    slice[start=(mod(-1, n),), limit=(n,)] x
    slice[start=(0,),          limit=(mod(-1, n),)] x
    concatenate[dimension=0]

which is a correct description of a cyclic shift and a useless one: the
telescoping argument that makes finite-volume conservation provable is buried
under symbolic modular index arithmetic, and no tactic will dig it back out.
The theorem would be true and unprovable.

So before anything reaches the IR proper, we look for the shapes JAX's own
lowerings leave behind and rebuild the operation the author actually wrote.

**Correctness is not assumed.**  A misrecognised idiom would silently change the
meaning of the program, which is the worst failure this library could have.  Two
things guard against it: the matcher checks the full structure rather than just
a name, and :mod:`noether.validate` differentially tests the recovered IR
against JAX itself on random inputs *and random sizes* -- ``n = 1`` and ``n = 2``
being exactly where an off-by-one in a shift shows up.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: ``mod(- 1, n)`` / ``mod(2, n)`` -- how JAX writes a wrapped slice offset.
_MOD = re.compile(r"^mod\(\s*(-?)\s*(\d+)\s*,\s*[A-Za-z_][A-Za-z_0-9]*\s*\)$")


@dataclass(frozen=True)
class Rolled:
    """A recovered cyclic shift: ``roll(operand, shift)`` along ``axis``."""

    shift: int
    axis: int


def _offset_to_shift(start, length) -> int | None:
    """Recover ``k`` from a slice offset of ``roll(x, k)``.

    JAX slices at ``mod(-k, n)`` symbolically, or at the folded integer
    ``n - k`` when the length is concrete.
    """
    m = _MOD.match(str(start).replace(" ", ""))
    if m:
        sign, digits = m.group(1), m.group(2)
        value = int(digits)
        # start = mod(-k, n)  =>  k = value when the sign is negative.
        return value if sign == "-" else -value
    if isinstance(start, int) and isinstance(length, int):
        if length <= 0:
            return None
        return (length - start) % length
    return None


def match_roll(eqn, closed) -> Rolled | None:
    """Recognise the ``slice; slice; concatenate`` lowering of ``jnp.roll``.

    ``eqn`` is the enclosing call equation and ``closed`` its sub-jaxpr.  The
    name JAX gives the sub-jaxpr (``_roll_static``) is used only as a cheap
    pre-filter; recognition itself is structural, so a rename upstream costs
    performance, not correctness.
    """
    jaxpr = getattr(closed, "jaxpr", None)
    if jaxpr is None or len(jaxpr.invars) != 1 or len(jaxpr.outvars) != 1:
        return None
    eqns = list(jaxpr.eqns)
    if len(eqns) != 3:
        return None
    lo, hi, cat = eqns
    if (lo.primitive.name, hi.primitive.name, cat.primitive.name) != (
        "slice",
        "slice",
        "concatenate",
    ):
        return None

    operand = jaxpr.invars[0]
    # Both slices must read the single input, unstrided...
    if [v for v in lo.invars] != [operand] or [v for v in hi.invars] != [operand]:
        return None
    if any(s != 1 for s in lo.params.get("strides") or (1,)):
        return None
    if any(s != 1 for s in hi.params.get("strides") or (1,)):
        return None
    # ...and be concatenated back in tail-then-head order, which is what makes
    # this a rotation rather than an arbitrary reshuffle.
    if list(cat.invars) != [lo.outvars[0], hi.outvars[0]]:
        return None

    axis = int(cat.params["dimension"])
    aval = operand.aval
    if axis >= len(aval.shape):
        return None
    length = aval.shape[axis]

    starts_lo = lo.params["start_indices"]
    starts_hi = hi.params["start_indices"]
    limits_hi = hi.params["limit_indices"]
    # The head slice starts at 0 and stops where the tail slice began.
    if int_or_none(starts_hi[axis]) != 0:
        return None
    if str(limits_hi[axis]) != str(starts_lo[axis]):
        return None
    # Every other axis must be sliced in full -- otherwise this is not a plain
    # roll and we must not pretend it is.
    for ax, dim in enumerate(aval.shape):
        if ax == axis:
            continue
        if int_or_none(starts_lo[ax]) != 0 or str(
            lo.params["limit_indices"][ax]
        ) != str(dim):
            return None

    shift = _offset_to_shift(starts_lo[axis], length)
    if shift is None:
        return None
    return Rolled(shift=shift, axis=axis)


def int_or_none(x) -> int | None:
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def describe(kind: str, where: str | None = None) -> str:
    """One line for the report, so recovery is never invisible."""
    at = f" at {where}" if where else ""
    return (
        f"lifted {kind}{at} back to a single operation "
        "(`noether.numpy` keeps it atomic and skips this step)"
    )

"""Proving a kernel through the kernels it calls.

`upwind` is proved on its own. `two_steps` and `simulate` call it, and their proofs
see `upwind` only through `upwind`'s proved theorems: Lean imports those theorems and
makes `upwind` itself irreducible. A caller's proof therefore stays as small as its own
code, however large `upwind` grows. Change `upwind`'s body without changing what it
proves, and the callers' cached proofs still hold.

`two_steps_linear` shows the boundary. Two linear steps make a linear map, but `upwind`
never claims to be linear, so its caller cannot use that and the proof fails.
"""

import jax
import jax.numpy as jnp

from noether import Conserves, Equivariant, Linear, Preserves, ge, le, prove, shift, sum

SHAPES = {"u": "n", "c": ()}
CFL = [lambda c: ge(c, 0.0), lambda c: le(c, 1.0)]
STEPS = 1000


@prove(
    Conserves(sum, of="u"),
    Equivariant(under=shift(1), in_="u"),
    Preserves("nonneg", of="u"),
    shapes=SHAPES,
    assume=CFL,
)
def upwind(u, c):
    """First-order upwind advection at Courant number ``c``."""
    return (1 - c) * u + c * jnp.roll(u, 1)


@prove(
    Conserves(sum, of="u"),
    Equivariant(under=shift(1), in_="u"),
    Preserves("nonneg", of="u"),
    shapes=SHAPES,
    assume=CFL,
)
def two_steps(u, c):
    return upwind(upwind(u, c), c)


@prove(Conserves(sum, of="u"), Preserves("nonneg", of="u"), shapes=SHAPES, assume=CFL)
def upwind_loop(u, c):
    """``STEPS`` upwind steps."""
    out, _ = jax.lax.scan(lambda v, _: (upwind(v, c), None), u, None, length=STEPS)
    return out


@prove(Linear(in_="u"), shapes=SHAPES, expect_fail=["linear in u"])
def two_steps_linear(u, c):
    return upwind(upwind(u, c), c)

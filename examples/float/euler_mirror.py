"""A finite-volume Euler step is mirror-symmetric bit for bit, in every float format.

Reflect the grid and flip the momentum's sign, step, and you get the reflected, sign-flipped
result of stepping the original: not approximately, but in floats, exactly. The step is a
local Lax-Friedrichs (Rusanov) scheme for the 1-D Euler equations on a periodic grid.

On mirrored data the scheme computes every intermediate value again, in another cell, with
the momentum-odd ones negated. Each face flux reads its two cells in the other order. It
survives rounding because rounding is odd (``fl(-x) = -fl(x)``), and because rounded ``+``,
``*`` and ``max`` commute, so the two orders give the same float.

The same flux with its three terms added in another order, ``(f_l - a (u_r - u_l)) + f_r``,
is equal in the reals but not in floats: the mirrored face groups the terms differently, and
the mirror symmetry breaks in about 19 of 20 random states in float32. Lean names the
binding where it breaks.

The theorem is about the program run one operation at a time, each rounded once: what NumPy
and eager JAX compute. XLA's optimized CPU code fuses some multiply-adds into one rounding,
and not the same way in every cell, so a jitted step can break the symmetry.
"""

import jax.numpy as jnp

import noether
from noether import Equivariant, ErrorBound, Rounded

SHAPES = {"rho": "n", "mom": "n", "en": "n", "gamma": (), "dt_dx": ()}


def mirror(rho, mom, en):
    """Reflect the grid; momentum changes sign."""
    return jnp.flip(rho), -jnp.flip(mom), jnp.flip(en)


MIRROR = Equivariant(under=mirror, in_=("rho", "mom", "en"))


def _primitives(rho, mom, en, gamma):
    v = mom / rho
    p = (gamma - 1.0) * (en - 0.5 * mom * v)
    speed = jnp.abs(v) + jnp.sqrt(gamma * p / rho)
    a = jnp.maximum(speed, jnp.roll(speed, -1))
    return v, p, a


@noether.prove(Rounded(MIRROR), ErrorBound(), shapes=SHAPES)
def llf_euler_step(rho, mom, en, gamma, dt_dx):
    """One Rusanov step for (density, momentum, energy) on a periodic grid."""
    v, p, a = _primitives(rho, mom, en, gamma)

    def update(u, f):
        face = 0.5 * ((f + jnp.roll(f, -1)) - a * (jnp.roll(u, -1) - u))
        return u - dt_dx * (face - jnp.roll(face, 1))

    return update(rho, mom), update(mom, mom * v + p), update(en, (en + p) * v)


@noether.prove(
    Rounded(MIRROR),
    shapes=SHAPES,
    expect_fail=["llf_euler_step_reordered_fl_equivariant_rho_mom_en"],
)
def llf_euler_step_reordered(rho, mom, en, gamma, dt_dx):
    """The same step, its face flux summed in another order."""
    v, p, a = _primitives(rho, mom, en, gamma)

    def update(u, f):
        face = 0.5 * ((f - a * (jnp.roll(u, -1) - u)) + jnp.roll(f, -1))
        return u - dt_dx * (face - jnp.roll(face, 1))

    return update(rho, mom), update(mom, mom * v + p), update(en, (en + p) * v)

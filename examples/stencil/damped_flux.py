"""A radiation-style damping step, `R.at[1:].multiply(d)`, proved through `noether.unrolled`.

The energy row is kept and only the flux rows are multiplied: `x.at[...].multiply` is a `scatter-mul`,
which the replay now models next to `.set` and `.add`.
"""

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import noether
from noether import Custom, and_, eq

SHAPES = {"E": (), "Fx": (), "Fy": (), "d": ()}


@noether.unrolled
def damped(E, Fx, Fy, d):
    R = jnp.stack([E, Fx, Fy])
    out = R.at[1:].multiply(d)
    return out[0], out[1], out[2]


def energy_kept(f, E, Fx, Fy, d):
    return eq(f(E, Fx, Fy, d)[0], E)


def flux_scaled(f, E, Fx, Fy, d):
    _, gx, gy = f(E, Fx, Fy, d)
    return and_(eq(gx, d * Fx), eq(gy, d * Fy))


def energy_damped(f, E, Fx, Fy, d):
    return eq(f(E, Fx, Fy, d)[0], d * E)


@noether.prove(
    Custom(build=energy_kept, name="energy_kept"),
    Custom(build=flux_scaled, name="flux_scaled"),
    # False, and must stay unproved: the multiply lands on rows 1 and 2, not on the energy row.
    Custom(build=energy_damped, name="energy_damped"),
    shapes=SHAPES,
    expect_fail=["energy_damped"],
)
def damp(E, Fx, Fy, d):
    return damped(E, Fx, Fy, d)

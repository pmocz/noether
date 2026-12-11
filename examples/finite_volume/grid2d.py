"""A 2D periodic grid: rolls along either axis, for every grid size.

`jnp.roll(f, k, axis=0)` and `axis=1` lower to `Tensor.roll0` and `Tensor.roll1`. A shift along
either axis permutes the cells, so a flux-difference update keeps the total exactly, whatever the
face areas. Constrained transport updates the face-centred magnetic field by the curl of an edge
field; the discrete divergence of a discrete curl is zero, so div B is kept to the bit.
"""

import jax.numpy as jnp

import noether
from noether import Conserves, Custom, eq

GRID = ("n", "m")


@noether.prove(
    Conserves(of="F"),
    shapes={"F": GRID, "flux_x": GRID, "flux_y": GRID, "area_x": GRID, "area_y": GRID,
            "dt": ()},
)
def flux_update_2d(F, flux_x, flux_y, area_x, area_y, dt):
    ax = area_x * flux_x
    ay = area_y * flux_y
    return F + dt * (-ax + jnp.roll(ax, 1, axis=0)) + dt * (-ay + jnp.roll(ay, 1, axis=1))


def div(bx, by, dx, dy):
    return (bx - jnp.roll(bx, 1, axis=0)) / dx + (by - jnp.roll(by, 1, axis=1)) / dy


def keeps_div_b(step, bx, by, ez, dx, dy, dt):
    bx1, by1 = step(bx, by, ez, dx, dy, dt)
    return eq(div(bx1, by1, dx, dy), div(bx, by, dx, dy))


@noether.prove(
    Custom(build=keeps_div_b, name="keeps_div_b"),
    shapes={"bx": GRID, "by": GRID, "ez": GRID, "dx": (), "dy": (), "dt": ()},
)
def constrained_transport(bx, by, ez, dx, dy, dt):
    """b += dt * curl(-Ez), with Ez on the cell corners."""
    return (bx - dt * (ez - jnp.roll(ez, 1, axis=1)) / dy,
            by + dt * (ez - jnp.roll(ez, 1, axis=0)) / dx)

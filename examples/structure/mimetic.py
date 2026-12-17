"""On a staggered periodic grid, a curl has no divergence and constrained transport keeps it so.

``Annihilates``: the face-centred divergence of the edge-centred curl of any potential is zero,
at every grid size. Staggering the curl the other way breaks the cancellation.

``KeepsConstraint``: updating the face fields with the edge-centred curl of the electric field
leaves their divergence exactly as it was. A forward difference in one direction breaks it.
"""

import jax.numpy as jnp

import noether
from noether import Annihilates, KeepsConstraint

GRID = {"bx": ("n", "m"), "by": ("n", "m"), "dx": (), "dy": ()}


def curl(az, dx, dy):
    return (az - jnp.roll(az, 1, axis=1)) / dy, -(az - jnp.roll(az, 1, axis=0)) / dx


def curl_misplaced(az, dx, dy):
    return (jnp.roll(az, -1, axis=1) - az) / dy, -(az - jnp.roll(az, 1, axis=0)) / dx


@noether.prove(
    Annihilates(after=curl, into=("bx", "by"), from_={"az": ("n", "m")}),
    shapes=GRID,
)
def div(bx, by, dx, dy):
    """The divergence of face-centred fields, at cell centres."""
    return (bx - jnp.roll(bx, 1, axis=0)) / dx + (by - jnp.roll(by, 1, axis=1)) / dy


@noether.prove(
    Annihilates(after=curl_misplaced, into=("bx", "by"), from_={"az": ("n", "m")}),
    shapes=GRID,
    expect_fail=["div_again_annihilates_curl_misplaced"],
)
def div_again(bx, by, dx, dy):
    """The same divergence, against a curl staggered the wrong way."""
    return (bx - jnp.roll(bx, 1, axis=0)) / dx + (by - jnp.roll(by, 1, axis=1)) / dy


STEP = {"bx": ("n", "m"), "by": ("n", "m"), "ez": ("n", "m"), "dx": (), "dy": (), "dt": ()}


def divergence(bx, by, dx, dy):
    return (bx - jnp.roll(bx, 1, axis=0)) / dx + (by - jnp.roll(by, 1, axis=1)) / dy


@noether.prove(
    KeepsConstraint(constraint=divergence, of=("bx", "by"), name="div_b"),
    KeepsConstraint(constraint=divergence, of=("bx", "by"), unchanged=False, name="div_b"),
    shapes=STEP,
)
def ct_step(bx, by, ez, dx, dy, dt):
    """Faraday's law on the staggered grid: faces updated by the curl of the edge field."""
    return (
        bx - dt * (ez - jnp.roll(ez, 1, axis=1)) / dy,
        by + dt * (ez - jnp.roll(ez, 1, axis=0)) / dx,
    )


@noether.prove(
    KeepsConstraint(constraint=divergence, of=("bx", "by"), name="div_b"),
    shapes=STEP,
    expect_fail=["ct_step_forward_keeps_div_b"],
)
def ct_step_forward(bx, by, ez, dx, dy, dt):
    """The same update with a forward difference for ``by``."""
    return (
        bx - dt * (ez - jnp.roll(ez, 1, axis=1)) / dy,
        by + dt * (jnp.roll(ez, -1, axis=0) - ez) / dx,
    )

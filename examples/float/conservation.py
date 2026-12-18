"""Conservation in floats: how far a conservative scheme drifts when every operation rounds.

Over the reals these updates conserve their total exactly (see `examples/finite_volume/`). In
float32 they do not, and `Rounded(Conserves(...))` says by how much they can fail, for every
grid size and every binary format (binary32, binary64, bfloat16, ...):

    |sum(step(u)) - sum(u)| <= step_fl_roundoff(u)

Noether computes the bound from the kernel. It follows the sum back through the update and
gives each rounding the weight the sum sees it with. The flux rounding costs nothing: both
cells that share a face read the same rounded flux, so it cancels however it was rounded. What
is left is one unit roundoff `u` times the size of each sum the update forms. The theorem
assumes only that the input state is made of floats; neither flux nor time step needs to be.

    $ noether check examples/float/conservation.py

Not modelled: overflow, a fused multiply-add XLA might contract, flush-to-zero.
"""

import jax.numpy as jnp

from noether import Conserves, Rounded, prove, sum

GRID = ("n", "m")


@prove(
    Conserves(sum, of="u"),
    Rounded(Conserves(sum, of="u")),
    shapes={"u": "n", "c": ()},
)
def advect_rounded(u, c):
    """One upwind step of ``u_t + c u_x = 0`` on a periodic grid."""
    flux = c * u
    return u - (flux - jnp.roll(flux, 1))


@prove(
    Conserves(sum, of="F"),
    Rounded(Conserves(sum, of="F")),
    shapes={"F": GRID, "flux_x": GRID, "flux_y": GRID, "area_x": GRID, "area_y": GRID,
            "dt": ()},
)
def flux_update_rounded(F, flux_x, flux_y, area_x, area_y, dt):
    """A 2-D finite-volume update with face areas, as in adirondax's `apply_fluxes`."""
    ax = area_x * flux_x
    ay = area_y * flux_y
    return F + dt * (-ax + jnp.roll(ax, 1, axis=0)) + dt * (-ay + jnp.roll(ay, 1, axis=1))

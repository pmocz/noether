"""Symmetry in floats: a mirror symmetry survives rounding when the code is written symmetrically.

Both kernels below are the same diffusion step over the reals, and both commute with reflecting
the grid (`Equivariant(under=reverse())`). In floats the question is sharper. Rounding is a
function of the exact real result, so two programs that round the same reals in the same
nesting return the same floats. Reflection swaps the left and right neighbours:

* `(left + right) - 2u` rounds `left + right`, which is `right + left`. Mirror-symmetric in
  every binary format: proved.
* `(left - 2u) + right` becomes `(right - 2u) + left`, a different first rounding. Not
  mirror-symmetric in floats; the theorem fails, as declared.

The same mechanism breaks the x↔y symmetry of a 2-D update that adds its x flux difference
before its y difference: `(F + x) + y` against `(F + y) + x`.
`NoetherFloat.binary32_add_order` proves binary32 inputs (`F = 1`, `x = 2^-26`, `y = -1`) on
which the two orders give `0` and `2^-26`.

    $ noether check examples/float/symmetry.py
"""

import jax.numpy as jnp

from noether import Equivariant, Rounded, prove, reverse

MIRROR = Equivariant(under=reverse(), in_="u")


@prove(MIRROR, Rounded(MIRROR), shapes={"u": "n", "d": ()})
def diffuse_symmetric(u, d):
    """One explicit diffusion step, neighbours summed first."""
    return u + d * ((jnp.roll(u, -1) + jnp.roll(u, 1)) - 2.0 * u)


@prove(
    MIRROR,
    Rounded(MIRROR),
    shapes={"u": "n", "d": ()},
    expect_fail=["diffuse_lopsided_fl_equivariant_u"],
)
def diffuse_lopsided(u, d):
    """The same step, with the right neighbour added last."""
    return u + d * ((jnp.roll(u, -1) - 2.0 * u) + jnp.roll(u, 1))

"""Finite-volume kernels written with NumPy, proved conservative.

The kernels import `numpy`, not `jax.numpy`, and update arrays in place the way NumPy code
does. `numpy=True` tells Noether to trace them through `noether.numpy_code`, which first checks
on random inputs that the traced kernel computes what NumPy computes.

    $ noether check examples/numpy/upwind.py
"""

import numpy as np

from noether import Conserves, Equivariant, prove, shift, sum


@prove(
    Conserves(sum, of="u"),
    Equivariant(under=shift(1), in_="u"),
    shapes={"u": "n", "c": ()},
    numpy=True,
)
def advect_roll(u, c):
    """One upwind step on a periodic grid, for every grid size."""
    flux = c * u
    return u - (flux - np.roll(flux, 1))


@prove(Conserves(sum, of="u"), shapes={"u": 6, "c": ()}, numpy=True)
def advect_inplace(u, c):
    """The same step written with slices and in-place updates, on six cells."""
    flux = c * u
    out = u.copy()
    out[1:] -= flux[1:] - flux[:-1]
    out[0] -= flux[0] - flux[-1]
    return out


@prove(
    Conserves(sum, of="u"),
    shapes={"u": 6, "c": ()},
    numpy=True,
    expect_fail=["conserves sum(u)"],
)
def advect_outflow(u, c):
    """Without the periodic wrap at cell 0, mass leaves through the right edge."""
    flux = c * u
    out = u.copy()
    out[1:] -= flux[1:] - flux[:-1]
    out[0] -= flux[0]
    return out

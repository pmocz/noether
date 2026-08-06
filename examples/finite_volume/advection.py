"""Finite-volume advection and Burgers, proved conservative.

The kernel bodies are ordinary JAX.  No Noether types in the signatures, nothing
inside the functions that would look out of place in a solver written years
before this library existed -- the properties are declared on top, and the code
being verified stays exactly as it was.

    $ noether check examples/finite_volume/advection.py

A first-order upwind update on a periodic grid is conservative because the flux
differences telescope: every cell's flux out is its neighbour's flux in, so the
differences sum to zero.  That is what gets proved, for **every** grid size,
with no hand-written Lean.

One thing happens invisibly and is worth knowing about.  `jnp.roll` at a
symbolic length lowers to two slices and a concatenate with `mod(-1, n)` in the
shape; translated literally the telescoping structure is gone and the theorem
becomes true but unprovable.  Noether recognises that lowering and rebuilds the
shift (`noether/ir/idiom.py`), and `noether validate` differentially tests the
recovered form against JAX itself.
"""

import jax.numpy as jnp

from noether import Conserves, Equivariant, Linear, prove, shift, sum

# `shapes` says `u` is a vector of some symbolic length `n`, and the scalars are
# scalars.  Because `n` is a name rather than a number, the resulting theorems
# are quantified over every grid size; pinning it to 128 would prove a strictly
# weaker statement, and the report distinguishes the two.


@prove(
    Conserves(sum, of="u"),
    Equivariant(under=shift(1), in_="u"),
    Linear(in_="u"),
    shapes={"u": "n", "c": ()},
)
def advect(u, c):
    """One upwind step of ``u_t + c u_x = 0`` on a periodic grid.

    ``c`` absorbs the CFL factor ``dt/dx``.  The flux through the left face of
    cell *i* is ``c * u[i-1]``; the update is the difference of the fluxes
    through the two faces, so the scheme is conservative by construction.
    """
    flux = c * u
    return u - (flux - jnp.roll(flux, 1))


@prove(
    Conserves(sum, of="u"),
    Equivariant(under=shift(1), in_="u"),
    shapes={"u": "n", "lam": ()},
)
def burgers(u, lam):
    """One step of inviscid Burgers, ``u_t + (u**2/2)_x = 0``.

    Nonlinear, so linearity does not hold and is deliberately not claimed --
    conservation does not depend on it, only on the flux difference telescoping.
    """
    flux = 0.5 * u**2
    return u - lam * (flux - jnp.roll(flux, 1))


@prove(
    Conserves(sum, of="u"),
    shapes={"u": "n", "k": ()},
)
def diffuse(u, k):
    """A periodic three-point diffusion stencil.

    Written as the difference of face fluxes ``k * (u[i] - u[i-1])`` so that
    conservation is structural rather than accidental.
    """
    flux = k * (u - jnp.roll(u, 1))
    return u + (jnp.roll(flux, -1) - flux)

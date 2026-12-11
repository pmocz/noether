"""Deliberately non-conservative schemes.  Noether must **fail** on these.

A verifier that proves everything proves nothing.  These are the negative
controls: plausible-looking updates that do not have the property claimed of
them, so `noether check` on this file is expected to report failures.

Each one that must fail says so with ``expect_fail``, so `noether check` passes
on this file only while they fail. If any of them ever proves, the run fails:
`noether_auto` has become unsound, and every green checkmark the library
produces is worthless.
"""

import jax.numpy as jnp

from noether import Conserves, prove, sum


@prove(
    Conserves(sum, of="u"), shapes={"u": "n", "c": ()}, expect_fail=["conserves sum(u)"]
)
def one_sided(u, c):
    """Subtracts a flux without giving it to the neighbour.

    The classic bug: a difference that does not telescope.  Mass leaks out of
    the domain at a rate proportional to ``c``.
    """
    return u - c * u


@prove(
    Conserves(sum, of="u"), shapes={"u": "n", "lam": ()}, expect_fail=["conserves sum(u)"]
)
def wrong_sign(u, lam):
    """A sign slip in the flux difference -- ``+`` where the scheme needs ``-``.

    Numerically this still runs, still looks like a finite-volume update, and
    still produces plausible output for a few steps.
    """
    flux = 0.5 * u**2
    return u - lam * (flux + jnp.roll(flux, 1))


@prove(Conserves(sum, of="u"), shapes={"u": "n", "c": ()})
def wrong_shift(u, c):
    """Rolls by two cells where the stencil calls for one.

    Every flux is still matched by an equal and opposite one *somewhere*, so the
    sum really is preserved -- this one is expected to PASS.  It is here to show
    that Noether checks the property that was claimed, not the scheme's overall
    correctness: this is a consistency bug, not a conservation bug, and no
    conservation proof will ever catch it.
    """
    flux = c * u
    return u - (flux - jnp.roll(flux, 2))

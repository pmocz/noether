"""Conservation of a whole time loop, by induction.

A one-step conservation proof is nice.  What a PDE author actually wants is "my
simulation conserves mass for as long as I run it", and that is what `lax.scan`
plus `Noether.iterate_preserves` gives: the step lemma is proved by `simp`, and
the loop lemma follows by induction on the step count.

Proving the thousand-step version therefore costs the same as proving the
one-step version -- the induction does not care how many steps there are.  Try
changing STEPS to 10**9; the proof time does not move.
"""

import jax
import jax.numpy as jnp

from noether import Conserves, prove, sum

STEPS = 1000


def _step(u, lam):
    """One conservative Burgers update on a periodic grid."""
    flux = 0.5 * u**2
    return u - lam * (flux - jnp.roll(flux, 1))


@prove(Conserves(sum, of="u"), shapes={"u": "n", "lam": ()})
def simulate(u, lam):
    """Run ``STEPS`` conservative updates.

    Lowered to ``Noether.iterate``, whose induction principle lifts the
    one-step invariant to the whole loop.
    """
    out, _ = jax.lax.scan(lambda c, _: (_step(c, lam), None), u, None, length=STEPS)
    return out

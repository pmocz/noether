"""A Jacobi/heat smoother: linearity, conservation, equivariance, positivity.

Positivity is the interesting one.  ``u' = (1-2k)*u + k*roll(u,1) + k*roll(u,-1)``
preserves non-negativity **only** when ``k`` is small enough that the centre
weight stays non-negative -- exactly the stability condition.  That constraint is
not a property of the code, it is an assumption about the caller, so it is
declared with ``assume=`` and shows up both as a hypothesis on the generated
theorem and as a line in the trust ledger.

Widen it to ``k <= 1`` and the proof stops going through, because the property
stops being true.
"""

import jax.numpy as jnp

import noether
from noether import Conserves, Equivariant, Linear, Preserves


@noether.prove(
    Conserves(noether.sum, of="u"),
    Linear(in_="u"),
    Equivariant(under=noether.shift(1), in_="u"),
    Preserves("nonneg", of="u"),
    shapes={"u": "n", "k": ()},
    assume=[
        lambda k: noether.ge(k, 0.0),
        lambda k: noether.le(k, 0.5),  # <-- note: proof will fail, e.g. for k <= 1
    ],
)
def smooth(u, k):
    """Weighted-Jacobi smoothing sweep on a periodic grid."""
    return (1 - 2 * k) * u + k * jnp.roll(u, 1) + k * jnp.roll(u, -1)

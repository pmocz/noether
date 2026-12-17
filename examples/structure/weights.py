"""Interpolation weights sum to one, and Boltzmann weights form a distribution.

``PartitionOfUnity``: the three quadratic Lagrange weights at offset ``t`` sum to one for every
``t``, which is why the interpolant reproduces a constant. Get one weight's sign wrong and they
do not.

``Distribution``: Boltzmann weights ``exp(-e/kT) / Z`` over a non-empty set of states are
non-negative and sum to one.
"""

import jax.numpy as jnp

import noether
from noether import Distribution, PartitionOfUnity


def vector(*xs):
    """The scalars ``xs`` as one vector."""
    return jnp.concatenate([jnp.reshape(x, (1,)) for x in xs])


@noether.prove(PartitionOfUnity(), shapes={"t": ()})
def lagrange3(t):
    """Weights of the points at -1, 0 and 1 for the quadratic through them, at t."""
    return vector(t * (t - 1) / 2, 1 - t**2, t * (t + 1) / 2)


@noether.prove(
    PartitionOfUnity(),
    shapes={"t": ()},
    expect_fail=["lagrange3_sign_slip_sums_to_one"],
)
def lagrange3_sign_slip(t):
    """The same weights with the last one's sign slipped."""
    return vector(t * (t - 1) / 2, 1 - t**2, t * (t - 1) / 2)


@noether.prove(
    Distribution(),
    shapes={"e": "n+1", "kt": ()},
    assume=[lambda kt: noether.gt(kt, 0.0)],
)
def boltzmann(e, kt):
    """Occupation probabilities of states with energies e at temperature kT."""
    w = jnp.exp(-e / kt)
    return w / jnp.sum(w)

"""A variance does not see where the data sits.

``Invariant(under=g)`` says ``f(g x) = f(x)``. The variance of an array is invariant under
adding a constant to every entry; its mean square is not, and the claim that it is fails.
"""

import jax.numpy as jnp

import noether
from noether import Invariant


def add_one(x):
    return x + 1.0


@noether.prove(Invariant(under=add_one, in_="x"), shapes={"x": "n+1"})
def variance(x):
    """The population variance."""
    return jnp.mean((x - jnp.mean(x)) ** 2)


@noether.prove(
    Invariant(under=add_one, in_="x"),
    shapes={"x": "n+1"},
    expect_fail=["mean_square_invariant_x"],
)
def mean_square(x):
    """The mean square, which a shift changes."""
    return jnp.mean(x**2)

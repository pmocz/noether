"""Linear interpolation weights between two grid points, (1 - t, t) for the fractional position t.
They sum to one at every point, a statement of a tensor against a number: `w0 + w1 = 1`.
"""

import jax

jax.config.update("jax_enable_x64", True)

import noether
from noether import Custom, eq


def _sum_to_one(f, t):
    w0, w1 = f(t)
    return eq(w0 + w1, 1.0)


def _sum_off(f, t):
    w0, w1 = f(t)
    return eq(w0 + w1, 1.0 + 2.0**-10)


@noether.prove(
    Custom(name="partition_of_unity", build=_sum_to_one),
    # False, and must stay unproved: the sum is 1, not one step of 2^-10 above it.
    Custom(name="sum_is_one_plus_2_pow_minus_10", build=_sum_off),
    shapes={"t": "n"},
    expect_fail=["sum_is_one_plus_2_pow_minus_10"],
)
def linear_weights(t):
    return 1.0 - t, t

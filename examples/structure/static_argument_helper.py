"""One jitted helper called with two values of a static argument has two bodies at one type signature.
Each body needs a Lean definition of its own: under one name, the module would emit the first body
and the second call would silently mean it, so `scale(x, 2.0) = scale(x, 3.0)` would read `x = x`.
"""

from functools import partial

import jax

jax.config.update("jax_enable_x64", True)

import noether
from noether import Custom, eq


@partial(jax.jit, static_argnames="k")
def scale(x, k):
    return x * k


@noether.prove(
    Custom(name="twice_is_two_times", build=lambda f, x: eq(f(x), 2.0 * x)),
    # False, and must stay unproved: the helper at k = 3 is a different definition.
    Custom(name="twice_is_thrice", build=lambda f, x: eq(f(x), scale(x, k=3.0))),
    shapes={"x": "n"},
    expect_fail=["twice_is_thrice"],
)
def double(x):
    return scale(x, k=2.0)

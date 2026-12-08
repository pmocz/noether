"""``flax.nnx.LayerNorm``, proved for every feature size and every epsilon.

The real module, re-assembled inside the kernel with ``nnx.merge``; ``epsilon`` is installed as a
traced value, so each theorem holds for every ``eps > 0``, not one hard-coded constant.

The learned scale and bias are off (``use_scale=False, use_bias=False``): with them on,
``LayerNorm.__call__`` tests ``if self.scale``, which asks the scale Variable for its *length*
and fails at a symbolic feature size. See the README.

What comes out is the anatomy of a layer norm:

* the output always sums to zero -- the centring is exact;
* shifting every input by the same constant changes nothing, for every ``eps``;
* scaling the inputs changes nothing only when ``eps = 0`` -- with ``eps > 0`` the claim is
  false, and ``broken.py`` keeps it as a negative control that must fail;
* the output's mean square is below 1 -- ``eps`` only ever shrinks it;
* the default "fast" variance, ``E[x²] - E[x]²`` with negatives clipped to zero, is *exactly*
  the two-pass variance ``E[(x - E[x])²]`` over the reals, clip included. Any difference
  between the two settings is round-off, and nothing else.
"""

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import noether
from flax import nnx
from noether import Custom, eq, gt, le, lt


def _layer_norm(fast):
    graph = nnx.split(
        nnx.LayerNorm(1, use_scale=False, use_bias=False, use_fast_variance=fast, rngs=nnx.Rngs(0))
    )[0]

    def apply(x, eps):
        ln = nnx.merge(graph, {})
        ln.epsilon = nnx.data(eps)
        return ln(x)

    return apply


layer_norm = _layer_norm(fast=True)  # flax's default
layer_norm_two_pass = _layer_norm(fast=False)


def sums_to_zero(f, x, eps, c):
    return [gt(eps, 0.0)], eq(noether.sum(f(x, eps)), 0.0)


def shift_invariant(f, x, eps, c):
    return [gt(eps, 0.0)], eq(f(x + c, eps), f(x, eps))


def scale_invariant_without_eps(f, x, eps, c):
    return [eq(eps, 0.0), gt(c, 0.0)], eq(f(c * x, eps), f(x, eps))


def mean_square_at_most_one(f, x, eps, c):
    y = f(x, eps)
    return [gt(eps, 0.0)], le(noether.mean(y * y), 1.0)


def fast_variance_is_two_pass(f, x, eps, c):
    return [gt(eps, 0.0)], eq(f(x, eps), layer_norm_two_pass(x, eps))


_C = {"c": noether.Real[()]}


@noether.prove(
    Custom(build=sums_to_zero, name="sums_to_zero", extra_args=_C),
    Custom(build=shift_invariant, name="shift_invariant", extra_args=_C),
    Custom(build=scale_invariant_without_eps, name="scale_invariant_without_eps", extra_args=_C),
    Custom(build=mean_square_at_most_one, name="mean_square_at_most_one", extra_args=_C),
    Custom(build=fast_variance_is_two_pass, name="fast_variance_is_two_pass", extra_args=_C),
    shapes={"x": "n", "eps": ()},
)
def layernorm(x, eps):
    return layer_norm(x, eps)

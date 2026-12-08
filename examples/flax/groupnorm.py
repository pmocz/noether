"""``flax.nnx.GroupNorm`` with one group *is* ``flax.nnx.LayerNorm``, proved.

``GroupNorm``'s docstring shows a one-group GroupNorm agreeing with a LayerNorm on an example
input. This is that claim as a theorem: the two real Flax modules compute the same function,
for every feature size and every ``eps > 0``. They get there differently -- GroupNorm reshapes
the features into ``(groups, group_size)``, takes statistics per group and ``jnp.repeat``s them
back -- and Noether checks that the detour changes nothing.

GroupNorm fixes ``group_size`` from ``num_features`` when it is constructed, so it is built inside
the kernel at the traced size; it has a leading batch axis, here a batch of one. Scale and bias
are off, as in ``layernorm.py`` (their ``if self.scale`` test fails at a symbolic size on Flax
main; see google/flax#5678).
"""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

import noether
from flax import nnx
from noether import Custom, eq, gt

_LN = nnx.split(nnx.LayerNorm(1, use_scale=False, use_bias=False, rngs=nnx.Rngs(0)))[0]


def layer_norm(x, eps):
    ln = nnx.merge(_LN, {})
    ln.epsilon = nnx.data(eps)
    return ln(x)


def is_layer_norm(f, x, eps):
    return [gt(eps, 0.0)], eq(f(x, eps), layer_norm(x, eps))


@noether.prove(Custom(build=is_layer_norm, name="is_layer_norm"), shapes={"x": "n", "eps": ()})
def group_norm_one_group(x, eps):
    gn = nnx.GroupNorm(x.shape[-1], num_groups=1, use_scale=False, use_bias=False, rngs=None)
    gn.epsilon = nnx.data(eps)
    return jnp.squeeze(gn(x[None, :]), axis=0)

import jax.numpy as jnp
import noether
from flax import nnx
from noether import Custom, Real, eq


def key_bias_does_nothing(f, q, k, v, b):
    return [], eq(f(q, k + b, v), f(q, k, v))  # add b to every key


@noether.prove(
    Custom(build=key_bias_does_nothing, name="key_bias_does_nothing", extra_args={"b": Real["d"]}),
    shapes={"q": "d", "k": ("L", "d"), "v": ("L", "e")},  # any length, any head size
)
def one_head_attention(q, k, v):
    out = nnx.dot_product_attention(
        q[None, None], k[:, None], v[:, None], dropout_rate=0.1, deterministic=True
    )
    return jnp.squeeze(out, axis=(0, 1))

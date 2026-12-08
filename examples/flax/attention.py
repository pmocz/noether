"""``flax.nnx.dot_product_attention``, proved: the output never leaves the values' box.

One query attending over ``L`` keys and values, with one head, in eval mode with attention
dropout configured (``dropout_rate=0.1, deterministic=True``): the configuration in which
flax's own implementation runs. With dropout off entirely flax hands the work to
``jax.nn.dot_product_attention``, which cannot be traced at a symbolic head size
(``np.sqrt(H)`` on a symbolic dimension).

Attention's output is a softmax-weighted average of the value rows: a convex combination. So it
cannot extrapolate. If every value lies in ``[lo, hi]``, so does every output channel, for every
sequence length, every head size and every query and key.

And adding one bias vector ``b`` to every key changes nothing: each score gains ``q · b``, the
same for every key, and softmax ignores a common shift. That is why a bias on the key
projection is dead weight in attention: it cannot change what attention computes.
"""

import jax.numpy as jnp

import noether
from flax import nnx
from noether import Custom, Real, and_, at, eq, forall_idx, ge, le


def attend(q, k, v):
    """``nnx.dot_product_attention`` for one query and one head, shapes ``(d,), (L, d), (L, e)``."""
    out = nnx.dot_product_attention(
        q[None, None, :], k[:, None, :], v[:, None, :], dropout_rate=0.1, deterministic=True
    )
    return jnp.squeeze(out, axis=(0, 1))


def _in_box(x, lo, hi):
    return forall_idx(x, lambda i: and_(ge(at(x, i), lo), le(at(x, i), hi)))


def stays_in_values_box(f, q, k, v, lo, hi, b):
    return [_in_box(v, lo, hi)], _in_box(f(q, k, v), lo, hi)


def key_bias_is_irrelevant(f, q, k, v, lo, hi, b):
    return [], eq(f(q, k + b, v), f(q, k, v))


_EXTRA = {"lo": Real[()], "hi": Real[()], "b": Real["d"]}


@noether.prove(
    Custom(build=stays_in_values_box, name="output_within_values_box",
           extra_args=_EXTRA),
    Custom(build=key_bias_is_irrelevant, name="key_bias_is_irrelevant", extra_args=_EXTRA),
    shapes={"q": "d", "k": ("L+1", "d"), "v": ("L+1", "e")},
)
def attention(q, k, v):
    return attend(q, k, v)

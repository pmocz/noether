"""``flax.nnx.LoRALinear``, proved: merging the adapter into the weights is exact.

A LoRA layer computes ``x @ W + b + (x @ A) @ B``. To serve it, you fold the adapter into the
base weights, ``W' = W + A @ B``, and run a plain ``Linear``. These theorems say the fold
changes nothing, for every input size, output size and rank, and that a fresh adapter (``B``
at its zero initialisation) leaves the base layer exactly as it was.

The layers are the real Flax modules, built once and re-assembled with symbolic weights by
``nnx.merge``. Over the reals, as always: in floats, ``x @ (W + A @ B)`` rounds differently from
the two-step product.
"""

import jax.numpy as jnp

import noether
from flax import nnx
from noether import Custom, at, eq, forall_idx

_LORA = nnx.split(nnx.LoRALinear(2, 3, lora_rank=1, rngs=nnx.Rngs(0)))[0]
_LINEAR = nnx.split(nnx.Linear(2, 3, rngs=nnx.Rngs(0)))[0]


def lora_linear(w, b, a, bb):
    return nnx.merge(_LORA, {"kernel": w, "bias": b, "lora": {"lora_a": a, "lora_b": bb}})


def linear(w, b):
    return nnx.merge(_LINEAR, {"kernel": w, "bias": b})


def merge_is_exact(f, x, w, b, a, bb):
    """``LoRALinear(W, b, A, B)`` is ``Linear(W + A @ B, b)``."""
    return [], eq(f(x, w, b, a, bb), linear(w + a @ bb, b)(x))


def fresh_adapter_is_a_no_op(f, x, w, b, a, bb):
    """With ``B = 0``, as ``LoRALinear`` initialises it, the layer is the base ``Linear``."""
    return [forall_idx(bb, lambda i: eq(at(bb, i), 0.0))], eq(f(x, w, b, a, bb), linear(w, b)(x))


@noether.prove(
    Custom(build=merge_is_exact, name="merge_is_exact"),
    Custom(build=fresh_adapter_is_a_no_op, name="fresh_adapter_is_a_no_op"),
    shapes={"x": "m", "w": ("m", "n"), "b": "n", "a": ("m", "r"), "bb": ("r", "n")},
)
def lora(x, w, b, a, bb):
    return lora_linear(w, b, a, bb)(x)

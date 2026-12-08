"""``flax.nnx.softmax``, proved: a probability vector, and blind to a shift of the logits.

The softmax that flax's attention normalises its scores with. JAX computes it stably, as
``exp(x - max x) / sum(exp(x - max x))``, starting the running max from ``-inf``; Noether reads
``max(-inf, m)`` as ``m``, which is exact.

* the output sums to 1, and every entry is in ``(0, 1]``;
* adding the same constant to every logit changes nothing. That is why subtracting the max is
  allowed at all: it is a shift, and the shift is exact over the reals.

The vector has ``n + 1`` entries, so at least one. For an empty vector the sum is 0, not 1:
``broken.py`` declares the size as ``n``, and there the first theorem fails.
"""

import noether
from flax import nnx
from noether import Custom, and_, at, eq, forall_idx, gt, le


def sums_to_one(f, x, c):
    return [], eq(noether.sum(f(x)), 1.0)


def is_a_distribution(f, x, c):
    p = f(x)
    return [], forall_idx(p, lambda i: and_(gt(at(p, i), 0.0), le(at(p, i), 1.0)))


def shift_invariant(f, x, c):
    return [], eq(f(x + c), f(x))


@noether.prove(
    Custom(build=sums_to_one, name="sums_to_one", extra_args={"c": noether.Real[()]}),
    Custom(build=is_a_distribution, name="entries_in_unit_interval", extra_args={"c": noether.Real[()]}),
    Custom(build=shift_invariant, name="shift_invariant", extra_args={"c": noether.Real[()]}),
    shapes={"x": "n+1"},
)
def softmax(x):
    return nnx.softmax(x)

import jax.numpy as jnp
import noether
from flax import nnx
from noether import Custom, and_, eq


def same_as_one_big_batch(f, a, b):
    ab = jnp.concatenate([a, b])
    mean, std = f(a, b)
    return [], and_(eq(mean, jnp.mean(ab)), eq(std, jnp.std(ab)))


@noether.prove(
    Custom(build=same_as_one_big_batch, name="batch_split_invariant"),
    shapes={"a": "n", "b": "m"},  # every pair of batch sizes
)
def streaming_std(a, b):
    w = nnx.metrics.Welford()
    w.update(values=a)
    w.update(values=b)
    s = w.compute()
    return s.mean, s.standard_deviation

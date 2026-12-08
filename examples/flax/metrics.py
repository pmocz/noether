"""``flax.nnx.metrics``, proved: streaming statistics equal the statistics of all the data.

A metric is fed batches one at a time; what you want is the statistic of everything it has
seen. These theorems say the real ``nnx.metrics`` classes deliver exactly that, for every pair
of batch sizes -- the second batch may be bigger, smaller or a single example.

* ``Welford``: after ``update(a)`` then ``update(b)``, its mean is the mean of ``a ++ b`` and its
  standard deviation is ``jnp.std(a ++ b)``. This is Chan et al.'s parallel-variance merge,
  checked against the code rather than the paper.
* ``Average``: likewise, its ``compute()`` is the mean of ``a ++ b``.

Where the proofs needed help is where the code has edges. ``Welford``'s theorem only goes
through with ``n ≠ 0`` and ``m ≠ 0`` among its side conditions: ``update`` takes
``values.mean()`` and ``values.var()`` of each batch, both NaN when the batch is *empty*, and
weighting them by a count of 0 leaves NaN (NaN × 0 = NaN). One empty batch, and every later
``compute()`` is NaN. ``Average`` sums instead, needs only ``n + m ≠ 0``, and
shrugs an empty batch off. The real-number model is also blind to dtype: both metrics keep
their state in float32 even under ``jax_enable_x64``, so float64 inputs are rounded on the way
in. See the README.
"""

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import noether
from flax import nnx
from noether import Custom, eq, gt


def _all(a, b):
    return jnp.concatenate([a, b])


def welford_is_batch_statistics(f, a, b):
    mean, std = f(a, b)
    return [], noether.and_(eq(mean, jnp.mean(_all(a, b))), eq(std, jnp.std(_all(a, b))))


@noether.prove(
    Custom(build=welford_is_batch_statistics, name="streaming_equals_batch"),
    shapes={"a": "n", "b": "m"},
)
def welford(a, b):
    wf = nnx.metrics.Welford()
    wf.update(values=a)
    wf.update(values=b)
    stats = wf.compute()
    return stats.mean, stats.standard_deviation


def average_is_mean(f, a, b):
    return [], eq(f(a, b), jnp.mean(_all(a, b)))


@noether.prove(
    Custom(build=average_is_mean, name="streaming_equals_batch"),
    shapes={"a": "n", "b": "m"},
)
def average(a, b):
    avg = nnx.metrics.Average()
    avg.update(values=a)
    avg.update(values=b)
    return avg.compute()

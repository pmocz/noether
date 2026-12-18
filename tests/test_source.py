"""A kernel's source is where its function is written, even under a JAX decorator."""

import jax

from noether.tracing import source_of


def test_a_checkpointed_kernel_is_sourced_to_its_own_file():
    @jax.checkpoint
    def step(u):
        return u

    path, line = source_of(step).rsplit(":", 1)
    assert path == __file__
    assert int(line) > 0

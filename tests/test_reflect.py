"""`jnp.flip` lowers to one reflection, `Tensor.rev`, which the reflection lemmas see.

`examples/float/symmetry.py` checks that Lean proves mirror symmetry with it.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from noether import UnsupportedPrimitive
from noether.ir.interp import eval_func
from noether.lean.emit import emit_def
from noether.tracing import trace
from noether.typing import specs_from_shapes


def _lowered(fn, shape):
    return trace(fn, specs_from_shapes(fn, {"u": shape}))


def test_a_flip_is_one_reflection_not_a_helper_definition():
    text = emit_def(_lowered(lambda u: jnp.flip(u), ("n",)))
    assert "(Tensor.rev u)" in text
    assert "_flip" not in text


def test_a_flip_of_a_grid_reflects_its_rows():
    assert "(Tensor.rev0 u)" in emit_def(_lowered(lambda u: jnp.flip(u, axis=0), ("n", "m")))


def test_a_flip_along_another_axis_is_refused():
    with pytest.raises(UnsupportedPrimitive, match="flip along axes"):
        _lowered(lambda u: jnp.flip(u, axis=1), ("n", "m"))


@pytest.mark.parametrize("shape", [(5,), (3, 4)])
def test_the_reflection_matches_jax(shape):
    u = np.arange(float(np.prod(shape))).reshape(shape)
    fn = lambda u: jnp.flip(u, axis=0) + jnp.roll(u, 1, axis=0)
    out = eval_func(_lowered(fn, shape), [u], {})
    np.testing.assert_array_equal(out, np.flip(u, axis=0) + np.roll(u, 1, axis=0))

"""`jnp.roll` along either axis of a grid lowers to one shift, at symbolic and concrete sizes.

`examples/finite_volume/grid2d.py` checks that Lean proves things about it.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from noether.ir.interp import eval_func
from noether.lean.emit import emit_def
from noether.tracing import trace
from noether.typing import specs_from_shapes


def _lowered(fn, shape):
    return trace(fn, specs_from_shapes(fn, {"f": shape}))


@pytest.mark.parametrize(("axis", "shift"), [(0, 1), (0, -1), (1, 1), (1, -2)])
def test_a_grid_roll_is_one_shift(axis, shift):
    text = emit_def(_lowered(lambda f: jnp.roll(f, shift, axis=axis), ("n", "m")))
    assert f"Tensor.roll{axis} f ({shift} : ℤ)" in text
    assert "mod" not in text


@pytest.mark.parametrize(("axis", "shift"), [(0, 1), (0, -1), (1, 1), (1, -2)])
def test_a_grid_roll_at_a_fixed_size_matches_jax(axis, shift):
    # At a fixed size the shift is read back modulo the length: roll(-1) of 3 rows is roll(2).
    f = np.arange(12.0).reshape(3, 4)
    func = _lowered(lambda f: jnp.roll(f, shift, axis=axis), (3, 4))
    assert f"Tensor.roll{axis} f" in emit_def(func)
    np.testing.assert_array_equal(eval_func(func, [f], {}), np.roll(f, shift, axis=axis))


def test_a_vector_roll_keeps_its_rank_one_form():
    text = emit_def(_lowered(lambda f: jnp.roll(f, 1), ("n",)))
    assert "Tensor.roll f (1 : ℤ)" in text


def test_the_recovered_shift_matches_jax():
    f = np.arange(12.0).reshape(3, 4)
    func = _lowered(lambda f: jnp.roll(f, -1, axis=1) - jnp.roll(f, 1, axis=0), (3, 4))
    expected = np.roll(f, -1, axis=1) - np.roll(f, 1, axis=0)
    np.testing.assert_array_equal(eval_func(func, [f], {}), expected)

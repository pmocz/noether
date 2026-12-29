"""Constant indices at fixed shapes, rolled scalars, and float32 rounding in ``validate``."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from noether.ir.from_jaxpr import lower_closed_jaxpr
from noether.ir.interp import eval_func
from noether.lean.emit import emit_def
from noether.typing import coerce_spec
from noether.validate import validate


def lowered(fn, *args):
    return lower_closed_jaxpr(jax.make_jaxpr(fn)(*args), "f")


@pytest.mark.parametrize("shape, pick, lean", [
    ((2, 3), lambda u: 2.0 * u[0], "Tensor.row u ⟨0, by omega⟩"),
    ((2, 3), lambda u: 2.0 * u[-1], "Tensor.row u ⟨1, by omega⟩"),
    ((2, 3), lambda u: 2.0 * u[:, 2], "Tensor.face1 u ⟨2, by omega⟩"),
    ((2, 3), lambda u: 2.0 * u[0][1], "Tensor.row u ⟨0, by omega⟩"),
    ((2, 3), lambda u: 2.0 * u[1, 2], "Tensor.row u ⟨1, by omega⟩"),
    ((2, 3), lambda u: 2.0 * u[1, 1:], "Tensor.row u ⟨1, by omega⟩"),
    ((3, 3), lambda u: 2.0 * u[1:, 1:], "Tensor.slice0"),
    ((2, 3, 4), lambda u: 2.0 * u[1], "Tensor.row u ⟨1, by omega⟩"),
    ((1, 1), lambda u: 2.0 * u.reshape(()), "Tensor.row u ⟨0, by omega⟩"),
])
def test_a_constant_index_at_a_fixed_shape(shape, pick, lean):
    u = np.arange(1.0, 1.0 + np.prod(shape), dtype=np.float32).reshape(shape)
    func = lowered(pick, u)
    np.testing.assert_allclose(eval_func(func, [u], {}), pick(u))
    text = emit_def(func).replace(func.params[0].name + " ", "u ")
    assert "squeeze" not in text and lean in text


def test_rolling_one_number_leaves_it():
    func = lowered(lambda c: 2.0 * jnp.roll(c, 1), 3.0)
    assert "roll" not in emit_def(func) and not func.subfuncs
    assert eval_func(func, [np.float32(3.0)], {}) == 6.0


def test_validate_does_not_take_float32_rounding_for_a_wrong_lowering():
    def cancels(x):
        return jnp.sqrt(jnp.abs(jnp.exp(x) * jnp.exp(-x) - 1.0))

    specs = {"x": coerce_spec(("n",))}
    with jax.enable_x64(False):  # other tests import files that turn it on
        report = validate(cancels, specs)
    assert report.ok and "compared in float64" in report.detail


def test_validate_samples_float64_when_jax_is_in_float64():
    def strict(x):
        return jax.lax.mul(x, jnp.ones(x.shape, jnp.float64))

    with jax.enable_x64(True):
        assert validate(strict, {"x": coerce_spec(("n",))}).ok

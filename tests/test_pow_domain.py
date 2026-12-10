"""`pow` is only modelled over a positive base, and every theorem that uses it says so.

Mathlib's `Real.rpow` is total; JAX's `pow` is not. Off a positive base the two differ, so a
theorem about the Lean rendering would not be a theorem about the kernel.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import noether as nth
from noether import lean_eval
from noether.ir.registry import Guard, lookup
from noether.lean.theorem import collect_side_conditions


def _obligations(fn, *props, shapes):
    nth.clear_registry()
    nth.prove(fn, *props, shapes=shapes)
    (spec,) = nth.api.registry()
    return spec.build_obligations()


@pytest.mark.parametrize(
    ("base", "exponent"),
    [(-1.0, 0.5), (-8.0, 1.0 / 3.0), (0.0, -1.0), (0.0, -0.5)],
)
def test_jax_pow_is_not_finite_off_a_positive_base(base, exponent):
    # Where these are finite in Mathlib, JAX gives NaN or inf: the guard must exclude them.
    assert not np.isfinite(float(jnp.power(base, exponent)))


@pytest.mark.parametrize(("base", "exponent"), [(2.0, 0.5), (0.25, -1.5), (3.0, 0.0)])
def test_jax_pow_is_finite_on_a_positive_base(base, exponent):
    assert np.isfinite(float(jnp.power(base, exponent)))


def test_pow_guards_its_base():
    assert lookup("pow").guards == (Guard("pos", 0),)


def test_a_kernel_using_pow_gets_a_positive_base_hypothesis():
    def power(x, y):
        return jnp.power(x, y)

    obligations = _obligations(
        power, nth.Preserves("positive", of="x"), shapes={"x": "n", "y": "n"}
    )
    for obligation in obligations:
        conditions = collect_side_conditions(obligation)
        assert [c.lean for c in conditions] == ["∀ i, (x : Tensor [n]) i > 0"]
        assert [c.description for c in conditions] == ["pow: argument is positive"]


def test_a_computed_base_is_guarded_as_computed():
    def shifted(x, y):
        return jnp.power(x - 1.0, y)

    (obligation, *_) = _obligations(
        shifted, nth.Preserves("positive", of="x"), shapes={"x": "n", "y": "n"}
    )
    (condition,) = collect_side_conditions(obligation)
    assert (
        condition.lean == "∀ i, ((x - (Tensor.replicate (1 : ℝ))) : Tensor [n]) i > 0"
    )


def test_an_integer_power_needs_no_hypothesis():
    def square(x):
        return x**2

    obligations = _obligations(square, nth.Preserves("nonneg"), shapes={"x": "n"})
    assert all(collect_side_conditions(o) == () for o in obligations)
    assert {case.op for case in lean_eval.plan(obligations).cases} == {"integer_pow"}

"""Propositions about whole tensors become well-typed Lean, and a mask cast to floats is 0 or 1.

`examples/finite_volume/contact.py` checks that Lean proves things stated this way.
"""

import jax.numpy as jnp
import numpy as np

import noether as nth
from noether.ir.interp import eval_func
from noether.lean.emit import emit_def
from noether.lean.theorem import build_theorem
from noether.tracing import trace
from noether.typing import specs_from_shapes


def _statement(kernel, prop, shapes, assume=()):
    spec = nth.prove(prop, shapes=shapes, assume=list(assume))(kernel).__noether__
    (obligation,) = spec.build_obligations()
    return build_theorem(obligation).statement


def test_a_tensor_equation_is_typed_when_neither_side_names_an_input():
    # `u * ones` mentions no tensor input, so Lean needs the shape written out.
    def keeps_u(f, x, u):
        return nth.eq(f(x, u), u * jnp.ones_like(x))

    statement = _statement(
        lambda x, u: u * jnp.ones_like(x) + 0.0 * x,
        nth.Custom(build=keeps_u, name="keeps_u"),
        {"x": ("n",), "u": ()},
    )
    assert ": Tensor [n]) = (" in statement


def test_an_order_on_a_tensor_holds_at_every_index():
    statement = _statement(
        lambda x: 2.0 * x,
        nth.Custom(build=lambda f, x: nth.gt(f(x), 0.0), name="pos"),
        {"x": ("n",)},
        assume=[lambda x: nth.gt(x, 0.0)],
    )
    assert "(hyp0 : ∀ i, ((x : Tensor [n]) i) > (0 : ℝ))" in statement
    assert "> (0 : ℝ)" in statement.split(":\n", 1)[1]
    assert "x > (0 : ℝ)" not in statement


def test_a_scalar_order_is_left_alone():
    statement = _statement(
        lambda c: 2.0 * c,
        nth.Custom(build=lambda f, c: nth.gt(f(c), 0.0), name="pos"),
        {"c": ()},
        assume=[lambda c: nth.gt(c, 0.0)],
    )
    assert "(hyp0 : c > (0 : ℝ))" in statement


def _bump(x):
    return 1e-8 * (x == 0)


def test_a_mask_cast_to_floats_is_zero_or_one():
    assert "Tensor.ofMask" in emit_def(trace(_bump, specs_from_shapes(_bump, {"x": ("n",)})))
    func = trace(_bump, specs_from_shapes(_bump, {"x": (4,)}))
    x = np.array([0.0, 1.5, 0.0, -2.0])
    np.testing.assert_array_equal(eval_func(func, [x], {}), 1e-8 * (x == 0))

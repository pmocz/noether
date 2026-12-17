"""The analysis properties build the theorems they describe, and refuse malformed requests.

`examples/analysis/` checks that Lean proves them, and that their negative controls fail.
"""

import jax.numpy as jnp
import pytest

import noether as nth
from noether.errors import SpecError
from noether.lean.theorem import build_theorem


def _statements(kernel, prop, shapes, assume=()):
    spec = nth.prove(prop, shapes=shapes, assume=list(assume))(kernel).__noether__
    return [build_theorem(o).statement for o in spec.build_obligations()]


def _statement(kernel, prop, shapes, assume=()):
    (statement,) = _statements(kernel, prop, shapes, assume)
    return statement


def test_bounded_assumes_the_input_box_and_claims_the_output_box():
    statement = _statement(
        lambda u, lo: u - lo,
        nth.Bounded(lo=0.0, hi=None, given={"u": (lambda lo: lo, None)}),
        {"u": "n", "lo": ()},
    )
    assert "(hyp0 : ∀ i0, lo ≤ ((u : Tensor [n]) i0))" in statement
    assert "_bounded" in statement
    assert "≤ ∞" not in statement


def test_bounded_needs_a_bound():
    with pytest.raises(SpecError, match="lo=, hi="):
        _statement(lambda u: u, nth.Bounded(), {"u": "n"})


def test_bounded_names_its_bounds_by_their_parameters():
    assert nth.Bounded(lo=lambda lo: lo, hi=1.0).describe() == "bounded in [lo, 1.0]"


def test_monotone_compares_against_a_new_state():
    statement = _statement(lambda u: 2.0 * u, nth.Monotone(in_="u"), {"u": "n"})
    assert "(u_hi : Tensor [n])" in statement
    assert "_monotone_u" in statement


def test_monotone_refuses_a_kernel_with_the_comparison_name_taken():
    with pytest.raises(SpecError, match="u_hi"):
        _statement(lambda u, u_hi: u + u_hi, nth.Monotone(in_="u"), {"u": "n", "u_hi": "n"})


def test_invariant_region_assumes_the_region_of_the_inputs():
    statement = _statement(
        lambda a, b: (a * b, b),
        nth.InvariantRegion(region=lambda a, b: [nth.positive(a), nth.positive(b)], of=("a", "b")),
        {"a": "n", "b": "n"},
    )
    assert "(hyp0 : Tensor.Pos a) (hyp1 : Tensor.Pos b)" in statement


def test_invariant_region_needs_one_field_per_name():
    with pytest.raises(SpecError, match="field"):
        _statement(
            lambda a, b: a,
            nth.InvariantRegion(region=lambda a, b: [nth.positive(a)], of=("a", "b")),
            {"a": "n", "b": "n"},
        )


def test_self_adjoint_pairs_the_kernel_with_a_second_state():
    statement = _statement(
        lambda u: jnp.roll(u, 1) + jnp.roll(u, -1), nth.SelfAdjoint(of="u"), {"u": "n"}
    )
    assert "(_v : Tensor [n])" in statement
    assert "Tensor.sum" in statement


def test_self_adjoint_refuses_a_scalar():
    with pytest.raises(SpecError, match="scalar"):
        _statement(lambda u: 2.0 * u, nth.SelfAdjoint(of="u"), {"u": ()})


def test_dissipative_is_an_inequality_on_the_energy():
    statement = _statement(lambda u: -u, nth.Dissipative(of="u"), {"u": "n"})
    assert "≤ (0 : ℝ)" in statement


def test_summation_by_parts_needs_an_adjoint():
    with pytest.raises(SpecError, match="adjoint"):
        _statement(lambda u: u, nth.SummationByParts(of="u"), {"u": "n"})


def test_correct_derivative_is_a_derivative_in_the_named_parameter():
    def primal(x, a):
        return a * x**2

    statement = _statement(
        lambda x, a: 2.0 * a * x,
        nth.CorrectDerivative(of=primal, wrt="x"),
        {"x": (), "a": ()},
    )
    assert "HasDerivAt (fun x : ℝ =>" in statement
    assert "_derivative_of_primal_x" in statement


def test_correct_derivative_refuses_an_array_parameter():
    with pytest.raises(SpecError, match="scalar"):
        _statement(
            lambda x: x, nth.CorrectDerivative(of=lambda x: x, wrt="x"), {"x": "n"}
        )

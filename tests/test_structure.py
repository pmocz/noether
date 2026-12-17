"""The structural identities build the theorems they describe, and refuse malformed requests.

`examples/structure/` checks that Lean proves them, and that their negative controls fail.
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


def test_invariant_compares_the_kernel_with_itself():
    statement = _statement(
        lambda x: jnp.sum(x), nth.Invariant(under=lambda x: x + 1.0, in_="x"), {"x": "n"}
    )
    assert "_invariant_x" in statement


def test_homogeneous_scales_every_named_argument_and_states_a_positive_scale():
    statement = _statement(
        lambda a, b: a * b,
        nth.Homogeneous(degree=2, in_=("a", "b"), scale="positive"),
        {"a": (), "b": ()},
    )
    assert "(_lambda : ℝ)" in statement
    assert "_lambda > " in statement


def test_homogeneous_refuses_an_unknown_scale():
    with pytest.raises(SpecError, match="scale"):
        _statement(lambda a: a, nth.Homogeneous(scale="negative"), {"a": "n"})


def test_round_trip_passes_the_kernel_parameters_the_inverse_names():
    def inverse(en, gamma):
        return en * (gamma - 1.0)

    statement = _statement(
        lambda p, gamma: p / (gamma - 1.0),
        nth.RoundTrip(inverse=inverse, of="p"),
        {"p": (), "gamma": ()},
    )
    assert "_round_trip_p" in statement


def test_round_trip_names_a_parameter_the_kernel_lacks():
    with pytest.raises(SpecError, match="kappa"):
        _statement(
            lambda p: 2.0 * p,
            nth.RoundTrip(inverse=lambda e, kappa: e / kappa, of="p"),
            {"p": ()},
        )


def test_reversible_needs_exactly_one_way_back():
    step = lambda q, dt: q + dt  # noqa: E731
    with pytest.raises(SpecError, match="exactly one"):
        _statement(step, nth.Reversible(of="q"), {"q": (), "dt": ()})
    with pytest.raises(SpecError, match="exactly one"):
        _statement(
            step, nth.Reversible(of="q", negate="dt", flip=lambda q: -q), {"q": (), "dt": ()}
        )


def test_reversible_compares_each_field_of_a_tuple():
    statement = _statement(
        lambda q, p, dt: (q + dt * p, p),
        nth.Reversible(of=("q", "p"), negate="dt"),
        {"q": (), "p": (), "dt": ()},
    )
    assert " ∧ " in statement


def test_consistent_flux_quantifies_over_the_left_state_only():
    statement = _statement(
        lambda u_l, u_r: 0.25 * (u_l**2 + u_r**2),
        nth.ConsistentFlux(physical=lambda u: 0.5 * u**2, left=("u_l",), right=("u_r",)),
        {"u_l": (), "u_r": ()},
        assume=[lambda u_r: nth.gt(u_r, 0.0)],
    )
    assert "(u_l : ℝ)" in statement
    assert "u_r" not in statement
    # an assumption about the right state is stated about the left one
    assert "u_l > " in statement


def test_fixed_point_states_its_condition_as_a_hypothesis():
    statement = _statement(
        lambda m, a, b: m + a - b,
        nth.FixedPoint(of="m", when=[lambda a, b: nth.eq(a, b)], name="balanced"),
        {"m": (), "a": (), "b": ()},
    )
    assert "_keeps_balanced" in statement
    assert "(hyp0 : a = b)" in statement


def test_keeps_constraint_at_zero_assumes_the_constraint_holds():
    statement = _statement(
        lambda u: u,
        nth.KeepsConstraint(constraint=jnp.sum, of="u", unchanged=False, name="total"),
        {"u": "n"},
    )
    assert "_keeps_zero_total" in statement
    assert "(hyp0 :" in statement


def test_annihilates_quantifies_over_the_new_argument_instead_of_the_replaced_ones():
    statement = _statement(
        lambda bx, dx: (bx - jnp.roll(bx, 1)) / dx,
        nth.Annihilates(after=lambda a: a - a, into="bx", from_={"a": "n"}),
        {"bx": "n", "dx": ()},
    )
    assert "(a : Tensor [n])" in statement
    assert "bx" not in statement


def test_distribution_is_two_theorems():
    statements = _statements(
        lambda x: jnp.exp(x) / jnp.sum(jnp.exp(x)), nth.Distribution(), {"x": "n+1"}
    )
    assert len(statements) == 2
    assert any("Tensor.Nonneg" in s for s in statements)
    assert any("= (1" in s or "= 1" in s for s in statements)

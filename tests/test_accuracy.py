"""`Accurate` states a stencil's order of accuracy and reads the hint for its proof off the kernel.

These tests cover the statement, the proof hint and the failure message, not whether Lean
accepts the proof; `examples/accuracy/` does that.
"""

import inspect

import pytest

import noether as nth
from noether.lean.theorem import accuracy_gap, build_theorem, default_tactic

CENTRED = {"um": -1, "u": 0, "up": 1}


def _obligation(kernel, prop):
    """The single obligation of `kernel`, every parameter rank 0, claiming `prop`."""
    nth.clear_registry()
    shapes = {k: () for k in inspect.signature(kernel).parameters}
    (obligation,) = nth.prove(prop, shapes=shapes)(kernel).__noether__.build_obligations()
    return obligation


def _theorem(kernel, prop):
    return build_theorem(_obligation(kernel, prop))


def second_difference(um, u, up, h):
    return (um - 2 * u + up) / h**2


def test_the_claim_quantifies_over_every_smooth_function():
    thm = _theorem(second_difference, nth.Accurate(derivative=2, order=2, at=CENTRED))
    assert thm.name == "second_difference_order2"
    assert "(f : ℝ → ℝ) (x M : ℝ) (hf : ContDiff ℝ 4 f)" in thm.statement
    assert "(hM : ∀ y, |iteratedDeriv 4 f y| ≤ M) (hh : 0 < h)" in thm.statement
    # The samples are bound by the function applied to f, not by the theorem.
    assert "(um : ℝ)" not in thm.statement
    assert "(f (x + (-1 : ℝ) * h)) (f (x + (0 : ℝ) * h)) (f (x + (1 : ℝ) * h))" in thm.statement
    assert "- iteratedDeriv 2 f x| ≤ ((1 : ℝ) / 12) * M * h ^ 2" in thm.statement


def test_the_proof_is_given_the_weights_read_off_the_kernel():
    thm = _theorem(second_difference, nth.Accurate(derivative=2, order=2, at=CENTRED))
    assert default_tactic(thm) == (
        "noether_stencil 3 2 ![(1 / 1 : ℝ), (-2 / 1 : ℝ), (1 / 1 : ℝ)] "
        "![(-1 / 1 : ℝ), (0 / 1 : ℝ), (1 / 1 : ℝ)]"
    )


def test_half_step_offsets_stay_exact():
    def staggered(um, up, h):
        return (up - um) / h

    thm = _theorem(staggered, nth.Accurate(order=2, at={"um": -0.5, "up": 0.5}))
    assert "(f (x + ((-1 : ℝ) / 2) * h))" in thm.statement
    assert "≤ ((1 : ℝ) / 24) * M * h ^ 2" in thm.statement


def test_names_the_kernel_already_uses_are_avoided():
    def shifted(f, x, h):
        return (x - f) / h

    thm = _theorem(shifted, nth.Accurate(order=1, at={"f": 0, "x": 1}))
    assert "(f' : ℝ → ℝ) (x' M : ℝ)" in thm.statement
    assert "(f' (x' + (0 : ℝ) * h))" in thm.statement


@pytest.mark.parametrize(
    ("kernel", "at", "derivative", "order", "message"),
    [
        (lambda u, up, h: (up - u) / h, {"u": 0, "up": 1}, 1, 2,
         "leave `(1/2) h f''(x)`, so it is order 1, not 2"),
        (second_difference, CENTRED, 2, 4, "leave `(1/12) h^2 f^(4)(x)`, so it is order 2, not 4"),
        (lambda um, u, up, h: (um - 2 * u - up) / h**2, CENTRED, 2, 2,
         "leave `-2 h^-2 f(x)`, which grows as h shrinks"),
        (lambda um, up, h: (up - um) / h, {"um": -1, "up": 1}, 1, 2, "give `2 f'(x)`, not `f'(x)`"),
    ],
)
def test_a_failure_names_the_taylor_term_the_stencil_leaves(kernel, at, derivative, order, message):
    def stencil(*args):
        return kernel(*args)

    stencil.__signature__ = inspect.signature(kernel)
    obligation = _obligation(stencil, nth.Accurate(derivative=derivative, order=order, at=at))
    assert message in accuracy_gap(obligation.conclusion)


def test_parameters_other_than_samples_and_step_are_refused():
    def scaled(um, up, h, c):
        return c * (up - um) / (2 * h)

    nth.clear_registry()
    spec = nth.prove(
        nth.Accurate(order=2, at={"um": -1, "up": 1}),
        shapes={"um": (), "up": (), "h": (), "c": ()},
    )(scaled).__noether__
    with pytest.raises(nth.SpecError, match=r"\['c'\] are neither"):
        spec.build_obligations()

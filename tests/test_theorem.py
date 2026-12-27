"""`@theorem` registers its claim: a theorem that is declared is a theorem that is checked."""

import jax.numpy as jnp
import pytest

import noether as nth
from noether.errors import SpecError
from noether.lean.theorem import build_theorem


@pytest.fixture(autouse=True)
def _registry():
    nth.clear_registry()
    yield
    nth.clear_registry()


def _scale(u, c):
    return c * u


def _nonneg_sum(kernel, u, c):
    return [nth.nonneg(u)], nth.ge(jnp.sum(kernel(u, c)), 0.0)


def _statements():
    (spec,) = nth.registry()
    return {o.name: build_theorem(o).statement for o in spec.build_obligations()}


def test_a_theorem_joins_a_proved_kernel_with_its_assumptions():
    kernel = nth.prove(
        _fresh(), nth.Linear(in_="u"), shapes={"u": "n", "c": ()},
        assume=[lambda c: nth.gt(c, 0.0)],
    )
    assert nth.theorem(kernel, "nonneg_sum")(_nonneg_sum) is _nonneg_sum
    found = _statements()
    assert len(found) == 2
    assert "c > (0 : ℝ)" in found["scale_nonneg_sum"]


def test_a_theorem_alone_registers_its_kernel():
    kernel = _fresh()
    nth.theorem(kernel, "first", shapes={"u": "n", "c": ()})(_nonneg_sum)
    nth.theorem(kernel, "second")(_nonneg_sum)
    assert set(_statements()) == {"scale_first", "scale_second"}


def test_misuse_is_an_error_rather_than_an_unchecked_claim():
    with pytest.raises(SpecError, match="takes the kernel"):
        nth.theorem("nonneg_sum")
    kernel = _fresh()
    attach = nth.theorem(kernel, "t", shapes={"u": "n", "c": ()})
    attach(_nonneg_sum)
    with pytest.raises(SpecError, match="already has its shapes"):
        attach(_nonneg_sum)
    with pytest.raises(SpecError, match="already has a theorem"):
        nth.theorem(kernel, "t")(_nonneg_sum)

    def _(kernel, u, c):
        return nth.eq(u, u)

    with pytest.raises(SpecError, match="needs a name"):
        nth.theorem(kernel)(_)


def _fresh():
    """A new function each time: `prove` marks the one it is given."""

    def scale(u, c):
        return _scale(u, c)

    return scale

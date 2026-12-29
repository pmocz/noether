"""`examples/fused_euler`, and what it needs from Noether: `noether.definition`, `total=True`,
and `lax.optimization_barrier`."""

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import noether as nth
from noether import definition, gt
from noether.lean.theorem import build_theorem
from noether.report import Result, Status, ledger_from, render

HERE = Path(__file__).parents[1] / "examples" / "fused_euler"
GAMMA, LX, LY = 5.0 / 3.0, 0.08, 0.05


@pytest.fixture(scope="module")
def euler():
    before = jax.config.jax_enable_x64  # the example turns it on
    spec = importlib.util.spec_from_file_location("fused_euler", HERE / "fused_euler.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    jax.config.update("jax_enable_x64", before)
    nth.clear_registry()


def gas(n, m):
    rng = np.random.default_rng(0)
    return (rng.uniform(1, 2, (n, m)), rng.uniform(-1, 1, (n, m)), rng.uniform(-1, 1, (n, m)),
            rng.uniform(2, 3, (n, m)))


def gap(a, b):
    return max(float(jnp.abs(x - y).max()) for x, y in zip(a, b))


@pytest.mark.parametrize("shape", [(1, 1), (2, 5), (12, 9)])
def test_the_fused_step_is_the_original(euler, shape):
    dx, dy = 1 / 7, 1 / 5
    args = *gas(*shape), GAMMA, 0.01, dx, dy
    assert gap(euler.fused_step(*args), euler.adirondax_step(*args)) < 1e-13


@pytest.mark.parametrize("shape", [(3, 2), (20, 17)])
def test_blocks_are_separate_steps(euler, shape):
    state = euler.conserved(*gas(*shape), GAMMA)
    for steps, block in ((2, euler.two_step_block), (8, euler.eight_step_block)):
        separate = euler._steps(steps)(*state, GAMMA, 0.02, 0.01)
        assert gap(block(*state, GAMMA, 0.02, 0.01), separate) < 1e-12


def test_the_wrong_variants_are_wrong_by_the_amounts_proved(euler):
    args = jnp.array([1.0, 3.0]), GAMMA, LX, LY
    error = euler.one_long_step_error(*args)
    np.testing.assert_allclose(error, euler.jumps(*args), atol=1e-14)
    assert abs(error).min() > 0.02
    created = euler.stale_ghosts_error(*args)
    np.testing.assert_allclose(created, euler.mass_from_nothing(*args), atol=1e-14)
    assert created > 0.03


# -- the features --


@definition
def split(u, c):
    """Two arrays from one."""
    return u / c, u - u / c


def test_a_definition_with_two_results_keeps_its_name():
    assert split.__name__ == "split"

    @nth.prove(
        nth.Equivalent(to=unchanged, total=True), shapes={"u": ("n",), "c": ()},
        assume=[lambda c: gt(c, 0.0)],
    )
    def whole(u, c):
        a, b = split(u, c)
        return jax.lax.optimization_barrier(a) + b

    (spec,) = [k for k in nth.registry() if k.name == "whole"]
    (obligation,) = spec.build_obligations()
    theorem = build_theorem(obligation)
    assert obligation.total and not theorem.side_conditions and "hdom" not in theorem.statement
    names = {f.name for f in obligation.func.all_funcs()}
    assert {"split", "whole", "unchanged"} <= names
    u = np.arange(3.0)
    np.testing.assert_allclose(whole(u, 2.0), u)


def unchanged(u, c):
    return u


def test_the_report_and_the_ledger_say_total():
    result = Result(kernel="whole", property_name="equivalent", theorem="t", status=Status.PROVED,
                    unstated_domain=True)
    assert "total=True" in render([result])
    assert ledger_from([result]).unstated_domain == ["whole: equivalent"]
    assert "x / 0 = 0" in ledger_from([result]).render()

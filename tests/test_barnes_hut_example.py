"""`examples/barnes_hut`: gravity star by star, and the tree that its animation compares it with."""

import importlib.util
import sys
from pathlib import Path

import jax
import numpy as np
import pytest

import noether as nth

HERE = Path(__file__).parents[1] / "examples" / "barnes_hut"


@pytest.fixture(scope="module")
def simulate():
    before = jax.config.jax_enable_x64  # the script turns it on
    spec = importlib.util.spec_from_file_location("_simulate", HERE / "_simulate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    jax.config.update("jax_enable_x64", before)
    sys.path.remove(str(HERE))
    del sys.modules["barnes_hut"]
    nth.clear_registry()


def test_a_galaxy_at_rest_stays_put(simulate):
    x, v, m = simulate.galaxy(200, 0)
    m = m * np.random.default_rng(1).uniform(0.5, 2, 200)
    v = v - m @ v / m.sum()
    for _ in range(20):
        out = np.stack(simulate.exact_step(*x.T, *v.T, m, 0.1, 0.1), 1)
        x_new, v = out[:, :3], out[:, 3:]
        np.testing.assert_allclose(m @ x_new, m @ x, atol=1e-13)
        x = x_new
    np.testing.assert_allclose(m @ v, 0, atol=1e-13)


def test_a_tree_that_opens_every_cell_is_exact(simulate):
    x, _, m = simulate.galaxy(300, 0)
    exact = simulate.exact_gravity(x, m, 0.1)
    np.testing.assert_allclose(simulate.tree_gravity(x, m, 0.1, 1e-9), exact, atol=1e-11)


def test_the_tree_is_close_but_leaves_a_push(simulate):
    x, _, m = simulate.galaxy(1000, 0)
    exact = simulate.exact_gravity(x, m, 0.1)
    tree = simulate.tree_gravity(x, m, 0.1, 0.7)
    size = np.linalg.norm(exact, axis=1)
    assert np.median(np.linalg.norm(tree - exact, axis=1) / size) < 0.03
    assert np.linalg.norm(m @ exact) < 1e-14 < 1e-6 < np.linalg.norm(m @ tree)


def test_the_push_left_over_is_the_one_the_theorem_is_about(simulate):
    """One star and a pair in line, in the tree code of the animation."""
    from barnes_hut import leftover_push

    x, m = np.array([[0.0, 0, 0], [6.0, 0, 0], [6.9, 0, 0]]), np.array([2.0, 1.0, 3.0])
    a = simulate.tree_gravity(x, m, 1e-9, 0.5)
    push = float(leftover_push(2.0, 1.0, 3.0, 6.0, 6.9))
    assert push < -1e-4
    np.testing.assert_allclose((m @ a)[0], push, rtol=1e-9)
    np.testing.assert_allclose(m @ simulate.exact_gravity(x, m, 1e-9), 0, atol=1e-14)

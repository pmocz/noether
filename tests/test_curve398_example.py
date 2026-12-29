"""`examples/curve398` is about the model as published: its kernels compute what NumPy does."""

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.ndimage import zoom

import noether as nth

GRID = np.arange(28) - 13.5


@pytest.fixture(scope="module")
def example():
    x64 = jax.config.jax_enable_x64
    path = Path(__file__).parents[1] / "examples" / "curve398" / "curve398.py"
    spec = importlib.util.spec_from_file_location("curve398", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # turns 64-bit numbers on
    yield module
    jax.config.update("jax_enable_x64", x64)
    nth.clear_registry()


@pytest.fixture(scope="module")
def spline():
    """SciPy's cubic interpolation of 9 knots at 54 points, as a matrix."""
    return zoom(np.eye(9), (6, 1))


def sampled(X):
    for s in (64, 16, 4, 1, 0.25, 0.0625):
        X = (X + (X + s * np.tanh(X / (1 + s))) / (1 + s)) / 2
    return X


def drawn(p, u):
    """The image of the digit with complex knots `p`, from the sampler's 21 numbers."""
    a, h, w = u[18:]
    y, x = GRID[:, None], GRID[None, :]
    page = (x + y * (0.17 * a + 0.1)) * (1 + 0.08 * h) + 1j * y
    stroke = zoom(2.1 * p + 0.42 * (u[:9] + 1j * u[9:18]), 6)
    return np.clip(2 + w / 4 - np.abs(page[..., None] - stroke).min(-1), 0, 1)


def ours(example, spline, p, u):
    at = lambda x, y: example.decode(
        x, y, jnp.asarray(spline), p.real, p.imag, u[:9], u[9:18], u[18], u[19], u[20]
    )
    rows = jax.vmap(jax.vmap(at, (0, None)), (None, 0))
    return np.asarray(rows(jnp.asarray(GRID), jnp.asarray(GRID)))


@pytest.fixture(scope="module")
def cases():
    """Digits as the model has them, nine knots on a 9 by 10 grid, and noise."""
    rng = np.random.default_rng(0)
    knots = rng.integers(0, 9, (20, 9)) - 4 + 1j * (rng.integers(0, 10, (20, 9)) - 4.5)
    return list(zip(knots, 8 * rng.standard_normal((20, 21))))


def test_the_kernels_compute_what_numpy_does(example, spline, cases):
    for p, noise in cases:
        u = np.asarray(example.sample(jnp.asarray(noise)))
        np.testing.assert_allclose(u, sampled(noise), atol=1e-12)
        np.testing.assert_allclose(ours(example, spline, p, u), drawn(p, u), atol=1e-12)


def test_the_spline_treats_both_ends_alike(spline):
    """The hypothesis of `digit_drawn_backwards`."""
    np.testing.assert_allclose(spline[::-1], spline[:, ::-1], atol=1e-14)


def test_the_symmetries_hold_of_the_whole_model(cases):
    for p, noise in cases:
        image = drawn(p, sampled(noise))
        turned = np.concatenate([-noise[:18], noise[18:]])
        np.testing.assert_allclose(drawn(-p, sampled(turned)), image[::-1, ::-1], atol=1e-12)
        back = np.concatenate([noise[:9][::-1], noise[9:18][::-1], noise[18:]])
        np.testing.assert_allclose(drawn(p[::-1], sampled(back)), image, atol=1e-12)


def test_the_noise_picks_the_mode(cases):
    for _, noise in cases:
        assert (np.sign(sampled(noise)) == np.sign(noise)).all()


def test_the_mirror_needs_the_corrected_slant(cases):
    p, noise = cases[0]
    u = sampled(noise)
    mirrored = np.concatenate([-u[:9], u[9:]])
    mirrored[18] = -u[18] - 0.2 / 0.17
    np.testing.assert_allclose(drawn(-p.conj(), mirrored), drawn(p, u)[:, ::-1], atol=1e-12)
    mirrored[18] = -u[18]
    assert np.abs(drawn(-p.conj(), mirrored) - drawn(p, u)[:, ::-1]).max() > 0.1

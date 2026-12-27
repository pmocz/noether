"""`examples/mnist` is about the classifier as posted: its kernels compute what the NumPy does."""

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import noether as nth

WEIGHTS = np.array([*b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"]) ** np.c_[11:21]


def transform(second):
    return np.fft.irfftn(second).T[:, :3].flat[:57]


def features(X):
    return transform(X * np.gradient(np.gradient(X)))


@pytest.fixture(scope="module")
def example():
    path = Path(__file__).parents[1] / "examples" / "mnist" / "tiny_mnist.py"
    spec = importlib.util.spec_from_file_location("tiny_mnist", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    nth.clear_registry()


@pytest.fixture(scope="module")
def templates():
    """The six template images of each digit: weights and FFT, applied to one pixel at a time."""
    pixels = np.eye(6 * 28 * 28).reshape(-1, 3, 2, 28, 28)
    waves = np.stack([transform(p) for p in pixels], axis=1)
    return (WEIGHTS @ waves).reshape(10, 6, 28, 28)


@pytest.fixture
def image():
    rng = np.random.default_rng(0)
    return np.pad(rng.random((20, 20)) * (rng.random((20, 20)) > 0.6), 4)


def test_the_kernels_are_the_posted_code(example, templates, image):
    with jax.enable_x64(True):
        fields = np.stack(example.fields(jnp.asarray(image)))
        second = image * np.gradient(np.gradient(image))
        np.testing.assert_allclose(fields, second.reshape(6, 28, 28), atol=1e-15)
        posted = WEIGHTS @ features(image)
        ours = [
            float(example.tiny_mnist({f"image{i}": jnp.asarray(t[i]) for i in range(6)}, jnp.asarray(image)))
            for t in templates
        ]
    np.testing.assert_allclose(ours, posted, rtol=1e-9)


def test_the_theorems_hold_of_the_posted_code(image):
    posted = WEIGHTS @ features(image)
    for c in (-1.0, 0.01, 3.7):
        np.testing.assert_allclose(WEIGHTS @ features(c * image), c**2 * posted, rtol=1e-9)
    assert not (WEIGHTS @ features(np.full((28, 28), 0.7))).any()
    # the claim that fails: brightness changes the scores
    assert not np.allclose(WEIGHTS @ features(image + 0.3), posted, rtol=0.01)


def test_odd_features_are_three_of_the_posted_ones(example, image):
    k = 2 * np.pi * (np.arange(28) / 28)[:, None] + 2 * np.pi * np.arange(28) / 54
    ends = np.r_[1, np.full(26, 2), 1] / (6 * 28 * 54)  # irfft counts the inner columns twice
    with jax.enable_x64(True):
        args = (jnp.asarray(a) for a in (image, ends * np.cos(k), ends * np.sin(k)))
        ours = [float(v) for v in example.odd_features(*args, 3**0.5 / 2)]
    # `flat` runs over the column frequency, then the row frequency, then 2, then 3
    posted = np.fft.irfftn(image * np.gradient(np.gradient(image))).T[1, 1, 1]
    np.testing.assert_allclose(ours, posted, atol=1e-12 * abs(posted).max())
    assert abs(sum(posted)) < 1e-12 * abs(posted).max()


def test_twelve_of_the_57_features_are_redundant_on_images_with_a_blank_border():
    rng = np.random.default_rng(0)
    seen = np.stack([features(np.pad(rng.random((26, 26)), 1)) for _ in range(120)])
    size = np.linalg.svd(seen / abs(seen).max(axis=0), compute_uv=False)
    assert (size > 1e-9 * size[0]).sum() == 45


def test_one_of_the_57_characters_weighs_nothing():
    # `@` is 64 = 2**6, so its powers from the 11th up are 0 modulo 2**64
    assert [i for i, column in enumerate(WEIGHTS.T) if not column.any()] == [54]

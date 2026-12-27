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
def fft():
    """The example's `F`: the posted transform, applied to one pixel of one image at a time."""
    pixels = np.eye(6 * 28 * 28).reshape(-1, 3, 2, 28, 28)
    matrix = np.stack([transform(p) for p in pixels], axis=1).reshape(57, 6, 28, 28)
    return {f"image{i}": matrix[:, i] for i in range(6)}


@pytest.fixture(scope="module")
def images():
    rng = np.random.default_rng(0)
    return [np.pad(rng.random((20, 20)) * (rng.random((20, 20)) > 0.6), 4) for _ in range(100)]


@pytest.fixture
def image(images):
    return images[0]


def posted(X):
    return np.argmin(WEIGHTS @ features(X))


def test_the_kernel_answers_as_the_posted_code_does(example, fft, images):
    with jax.enable_x64(True):
        A, F = jnp.asarray(WEIGHTS, dtype=float), {k: jnp.asarray(f) for k, f in fft.items()}
        ours = [int(example.tiny_mnist(A, F, jnp.asarray(X))) for X in images]
        ours_57 = example.fft(F, example.fields(jnp.asarray(images[0])))
        fields = np.stack(example.fields(jnp.asarray(images[0])))
    assert ours == [posted(X) for X in images]
    np.testing.assert_allclose(ours_57, features(images[0]), atol=1e-14)
    assert len(set(ours)) > 3  # the images do not all get one digit
    second = images[0] * np.gradient(np.gradient(images[0]))
    np.testing.assert_allclose(fields, second.reshape(6, 28, 28), atol=1e-15)


def test_argmin_is_numpys_with_ties(example):
    rng = np.random.default_rng(0)
    for scores in rng.integers(0, 4, (50, 10)).astype(float):
        assert int(example.argmin(jnp.asarray(scores))) == np.argmin(scores)


def test_the_theorems_hold_of_the_posted_code(images):
    answers = [posted(X) for X in images]
    for c in (-1.0, 0.01, 3.7):
        assert [posted(c * X) for X in images] == answers
    assert posted(np.full((28, 28), 0.7)) == 0
    # the claim that fails: brightness changes the answer
    assert [posted(X + 0.3) for X in images] != answers
    # and so does the photo negative, which `sign_flip` is not
    assert [posted(1.0 - X) for X in images] != answers


def test_centered_mnist_ignores_brightness_too(example, fft, images):
    """`X-X.mean()` in place of the first `X` of the posted code."""

    def answer(X):
        G = (X - X.mean()) * np.gradient(np.gradient(X))
        return np.argmin(WEIGHTS @ transform(G))

    answers = [answer(X) for X in images]
    with jax.enable_x64(True):
        A, F = jnp.asarray(WEIGHTS, dtype=float), {k: jnp.asarray(f) for k, f in fft.items()}
        assert [int(example.centered_mnist(A, F, jnp.asarray(X))) for X in images] == answers
    for c, b in ((1.0, 0.3), (-1.0, 1.0), (0.2, 0.5), (-3.0, 0.0)):
        assert [answer(c * X + b) for X in images] == answers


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

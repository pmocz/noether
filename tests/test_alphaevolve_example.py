"""`examples/alphaevolve` multiplies 4x4 matrices of blocks, with 48 multiplications."""

import importlib.util
from collections import Counter
from pathlib import Path

import jax
import numpy as np
import pytest

import noether as nth


@pytest.fixture(scope="module")
def example():
    x64 = jax.config.jax_enable_x64
    path = Path(__file__).parents[1] / "examples" / "alphaevolve" / "alphaevolve.py"
    spec = importlib.util.spec_from_file_location("alphaevolve", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # turns 64-bit numbers on
    yield module
    jax.config.update("jax_enable_x64", x64)
    nth.clear_registry()


def blocks(rng, n, m):
    return rng.standard_normal((4, 4, n, m)) + 1j * rng.standard_normal((4, 4, n, m))


def multiply(example, A, B):
    C = np.asarray(example.multiply_4x4(A.real, A.imag, B.real, B.imag))
    return (C[:16] + 1j * C[16:]).reshape(4, 4, *C.shape[1:])


def flat(A):
    """The matrix that the blocks make up."""
    return np.block([list(row) for row in A])


@pytest.mark.parametrize("n, m, p", [(1, 1, 1), (3, 3, 3), (2, 5, 3)])
def test_it_is_the_matrix_product(example, n, m, p):
    rng = np.random.default_rng(0)
    A, B = blocks(rng, n, m), blocks(rng, m, p)
    np.testing.assert_allclose(flat(multiply(example, A, B)), flat(A) @ flat(B), atol=1e-12)


def test_it_uses_48_multiplications(example):
    """Of complex blocks: each is four products of real ones."""
    args = [np.ones((4, 4, 2, 2))] * 4
    counts = Counter(e.primitive.name for e in jax.make_jaxpr(example.multiply_4x4)(*args).eqns)
    assert len(example.PRODUCTS) == 48
    assert counts["dot_general"] == 4 * 48
    assert "mul" not in counts


def test_one_wrong_coefficient_breaks_it(example, monkeypatch):
    rng = np.random.default_rng(0)
    A, B = blocks(rng, 2, 2), blocks(rng, 2, 2)
    (u, v, w), *rest = example.PRODUCTS
    monkeypatch.setattr(example, "PRODUCTS", [([-u[0], *u[1:]], v, w), *rest])
    assert np.abs(flat(multiply(example, A, B)) - flat(A) @ flat(B)).max() > 0.1

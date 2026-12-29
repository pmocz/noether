"""`examples/strassen` multiplies 2x2 matrices of blocks, with 7 multiplications."""

import importlib.util
from collections import Counter
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import noether as nth


@pytest.fixture(scope="module")
def strassen():
    path = Path(__file__).parents[1] / "examples" / "strassen" / "strassen.py"
    spec = importlib.util.spec_from_file_location("strassen", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module.strassen
    nth.clear_registry()


def split(M):
    """A matrix as 2x2 blocks."""
    n, m = M.shape[0] // 2, M.shape[1] // 2
    return M.reshape(2, n, 2, m).swapaxes(1, 2)


def join(blocks):
    return jnp.block([[blocks[0], blocks[1]], [blocks[2], blocks[3]]])


def test_it_is_the_matrix_product(strassen):
    rng = np.random.default_rng(0)
    A, B = rng.standard_normal((6, 4)), rng.standard_normal((4, 10))
    with jax.enable_x64(True):
        C = join(strassen(split(jnp.asarray(A)), split(jnp.asarray(B))))
        np.testing.assert_allclose(C, A @ B, atol=1e-12)


def test_it_uses_7_multiplications(strassen):
    blocks = np.ones((2, 2, 3, 3), dtype=np.float32)
    counts = Counter(e.primitive.name for e in jax.make_jaxpr(strassen)(blocks, blocks).eqns)
    assert counts["dot_general"] == 7
    assert "mul" not in counts

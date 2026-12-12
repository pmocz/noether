"""NumPy kernels trace to the program NumPy runs, or are refused.

`examples/numpy/upwind.py` checks that Lean proves things about them.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from noether.lean.emit import emit_def
from noether.numpy_code import NumpyCodeError, agree, from_numpy
from noether.tracing import trace
from noether.typing import specs_from_shapes


def _agree(fn, shapes):
    return agree(fn, specs_from_shapes(fn, shapes))


def _trace(fn, shapes):
    return trace(from_numpy(fn), specs_from_shapes(fn, shapes))


def stencil(u, c):
    out = np.zeros_like(u)
    out[1:-1] = u[1:-1] + c * (u[2:] - 2 * u[1:-1] + u[:-2])
    out[0], out[-1] = u[0], u[-1]
    return out


def view_update(u):
    inner = u[1:-1]
    inner += 1.0  # writes through the view into u
    return u


def ufunc_out(u):
    out = np.empty_like(u)
    np.multiply(u, 2.0, out=out)
    np.add(out, np.sum(u), out=out)
    return out


def creation(u):
    w = np.linspace(0.0, 1.0, u.shape[0])
    return np.where(u > 0, u * w, np.maximum(u, -1.0)) + np.arange(u.shape[0])


@pytest.mark.parametrize("fn", [stencil, view_update, ufunc_out, creation])
def test_traced_kernels_compute_what_numpy_computes(fn):
    shapes = {"u": 6, "c": ()} if fn is stencil else {"u": 6}
    assert _agree(fn, shapes) > 0


def test_a_slice_write_lowers_without_scatter():
    text = emit_def(_trace(stencil, {"u": 6, "c": ()}))
    assert "scatter" not in text
    assert "++ᵗ" in text


def test_a_roll_kernel_is_proved_for_every_length():
    text = emit_def(_trace(lambda u: u - np.roll(u, 1), {"u": "n"}))
    assert "Tensor.roll u (1 : ℤ)" in text


def test_numpy_still_runs_the_original_outside_noether():
    import noether

    @noether.prove(noether.Conserves(noether.sum, of="u"), shapes={"u": 4}, numpy=True)
    def step(u):
        return u - (u - np.roll(u, 1))

    assert isinstance(step(np.arange(4.0)), np.ndarray)


def refuse_write_through_reshape(u):
    v = u.reshape(-1)
    v[0] = 1.0
    return u


def refuse_stale_view(u):
    v = u[1:]
    u[0] = 5.0
    return v + 1.0


def refuse_out_of_bounds(u):
    return u[6]


def refuse_branch(u):
    return u if u[0] > 0 else -u


def refuse_random(u):
    return u + np.random.normal(size=u.shape)


def refuse_no_return(u):
    u[0] = 0.0


@pytest.mark.parametrize(
    ("fn", "message"),
    [
        (refuse_write_through_reshape, "write through a view"),
        (refuse_stale_view, "view is read after"),
        (refuse_out_of_bounds, "out of bounds"),
        (refuse_branch, "control flow"),
        (refuse_random, "np.random"),
        (refuse_no_return, "returns None"),
    ],
)
def test_what_numpy_and_jax_disagree_on_is_refused(fn, message):
    with pytest.raises(NumpyCodeError, match=message):
        _trace(fn, {"u": 6})


def test_a_traced_index_array_is_refused():
    def gather(u, k):
        return u[k]

    with pytest.raises(NumpyCodeError, match="index array computed"):
        trace(from_numpy(gather), specs_from_shapes(gather, {"u": 6, "k": ("Int", 2)}))


def test_agree_catches_code_that_behaves_differently_when_traced():
    def sneaky(u):
        return u if isinstance(u, np.ndarray) else u + 1.0

    with pytest.raises(NumpyCodeError, match="differs between NumPy and the traced version"):
        _agree(sneaky, {"u": 5})


def test_a_view_write_matches_numpy_in_place_semantics():
    u = np.arange(5.0)
    with jax.enable_x64(True):
        got = np.asarray(from_numpy(view_update)(jnp.asarray(u)))
    np.testing.assert_array_equal(got, view_update(u.copy()))

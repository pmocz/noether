"""`noether.unrolled` replays `x.at[...].set / .add / .multiply` at concrete indices."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from noether.unroll import _eval

jax.config.update("jax_enable_x64", True)


def _replay(fn, *arrays):
    closed = jax.make_jaxpr(fn)(*arrays)
    objs = []
    for a in arrays:
        o = np.empty(a.shape, dtype=object)
        for idx in np.ndindex(a.shape):
            o[idx] = float(a[idx])
        objs.append(o)
    out = _eval(closed.jaxpr, closed.consts, objs)[0]
    return np.array(out.tolist(), dtype=np.float64).reshape(out.shape)


def damp_flux(R, d):
    """An M1-style damping: the energy row is kept, the flux rows are multiplied by d."""
    return R.at[1:].multiply(d)


def damp_columns(R, d):
    return R.at[:, 1:].multiply(d[:, None])


def add_row(R, w):
    return R.at[0].add(w)


def set_row(R, w):
    return R.at[-1].set(w)


@pytest.mark.parametrize(
    "fn, shapes",
    [
        (damp_flux, [(4, 3), (3,)]),
        (damp_columns, [(2, 4, 3), (2, 3)]),
        (add_row, [(4, 3), (3,)]),
        (set_row, [(4, 3), (3,)]),
    ],
)
def test_unrolled_scatter_matches_jax(fn, shapes):
    rng = np.random.default_rng(0)
    arrays = [jnp.asarray(rng.normal(size=s)) for s in shapes]
    np.testing.assert_allclose(_replay(fn, *arrays), np.asarray(fn(*arrays)), rtol=0, atol=0)


def test_unrolled_scatter_mul_is_symbolic():
    """The replay keeps the operands as given objects: the energy row stays, each flux entry is a product."""
    closed = jax.make_jaxpr(damp_flux)(jnp.zeros((2, 1)), jnp.zeros((1,)))
    R = np.array([["E"], ["F"]], dtype=object)
    d = np.array(["d"], dtype=object)

    class Sym(str):
        def __mul__(self, other):
            return Sym(f"({self}*{other})")

    R = np.vectorize(Sym, otypes=[object])(R)
    d = np.vectorize(Sym, otypes=[object])(d)
    out = _eval(closed.jaxpr, closed.consts, [R, d])[0]
    assert out[0, 0] == "E"
    assert out[1, 0] == "(F*d)"

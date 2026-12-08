"""``flax.nnx.GRUCell`` and ``flax.nnx.LSTMCell``, proved for every weight and every input.

The cells are the real Flax modules: built once at a toy size to get their graph, then
re-assembled inside the kernel from weights of *symbolic* shape with ``nnx.merge``. So the
theorems hold for every hidden size ``n``, every input size ``m``, every value of every weight
and every input -- including the weights your training run will produce.

The interesting part is which invariants are unconditional. A GRU's state is a convex blend of
its old state and a ``tanh``, so it stays in ``[-1, 1]`` -- *if it started there*. An LSTM's
hidden output is a sigmoid times a ``tanh``, so it is in ``(-1, 1)`` whatever the cell state,
while the cell state itself can grow, but by at most 1 per step.
"""

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import noether
from flax import nnx
from noether import Custom, at, forall_idx, ge, le, lt, gt

_GRU = nnx.split(nnx.GRUCell(1, 1, rngs=nnx.Rngs(0)))[0]
_LSTM = nnx.split(nnx.LSTMCell(1, 1, rngs=nnx.Rngs(0)))[0]


def gru_cell(wi, bi, wh):
    """The Flax GRUCell with these weights (``x @ wi + bi`` and ``h @ wh``, gates r|z|n)."""
    return nnx.merge(_GRU, {"dense_i": {"kernel": wi, "bias": bi}, "dense_h": {"kernel": wh}})


def _in_unit_box(x):
    return forall_idx(x, lambda i: noether.and_(ge(at(x, i), -1.0), le(at(x, i), 1.0)))


# --- GRU --------------------------------------------------------------------------------------

_GRU_SHAPES = {"wi": ("m", "3*n"), "bi": ("3*n",), "wh": ("n", "3*n")}


def gru_stays_in_box(f, h, x, wi, bi, wh):
    """One step: a state in [-1, 1] stays in [-1, 1], whatever the input and the weights."""
    return [_in_unit_box(h)], _in_unit_box(f(h, x, wi, bi, wh))


@noether.prove(
    Custom(build=gru_stays_in_box, name="state_stays_in_unit_box"),
    shapes={"h": "n", "x": "m", **_GRU_SHAPES},
)
def gru_step(h, x, wi, bi, wh):
    new_h, _ = gru_cell(wi, bi, wh)(h, x)
    return new_h


def gru_sequence_stays_in_box(f, h, xs, wi, bi, wh):
    """A whole sequence, of any length: the state never leaves [-1, 1]."""
    return [_in_unit_box(h)], _in_unit_box(f(h, xs, wi, bi, wh))


@noether.prove(
    Custom(build=gru_sequence_stays_in_box, name="state_stays_in_unit_box"),
    shapes={"h": "n", "xs": ("t", "m"), **_GRU_SHAPES},
)
def gru_over_sequence(h, xs, wi, bi, wh):
    cell = gru_cell(wi, bi, wh)
    out, _ = jax.lax.scan(lambda c, x: (cell(c, x)[0], None), h, xs)
    return out


# --- LSTM -------------------------------------------------------------------------------------

_LSTM_SHAPES = {
    **{f"wi{g}": ("m", "n") for g in "ifgo"},
    **{f"wh{g}": ("n", "n") for g in "ifgo"},
    **{f"bh{g}": ("n",) for g in "ifgo"},
}


def lstm_hidden_bounded(f, c, h, x, **w):
    """The hidden output is strictly inside (-1, 1): no hypothesis at all."""
    new_h = f(c, h, x, **w)[1]
    return forall_idx(new_h, lambda i: noether.and_(gt(at(new_h, i), -1.0), lt(at(new_h, i), 1.0)))


def lstm_cell_grows_slowly(f, c, h, x, **w):
    """The cell state grows by less than 1 per step: |c'| <= |c| + 1."""
    grown, bound = jnp.abs(f(c, h, x, **w)[0]), jnp.abs(c) + 1.0
    return forall_idx(grown, lambda i: le(at(grown, i), at(bound, i)))


@noether.prove(
    Custom(build=lstm_hidden_bounded, name="hidden_strictly_inside_unit_box"),
    Custom(build=lstm_cell_grows_slowly, name="cell_grows_at_most_one_per_step"),
    shapes={"c": "n", "h": "n", "x": "m", **_LSTM_SHAPES},
)
def lstm_step(c, h, x, wii, wif, wig, wio, whi, whf, whg, who, bhi, bhf, bhg, bho):
    cell = nnx.merge(_LSTM, {
        "ii": {"kernel": wii}, "if_": {"kernel": wif}, "ig": {"kernel": wig}, "io": {"kernel": wio},
        "hi": {"kernel": whi, "bias": bhi}, "hf": {"kernel": whf, "bias": bhf},
        "hg": {"kernel": whg, "bias": bhg}, "ho": {"kernel": who, "bias": bho},
    })
    (new_c, new_h), _ = cell((c, h), x)
    return new_c, new_h

"""Plausible claims about Flax that are **false**. Every one carries ``expect_fail``: it must fail.

A verifier that proves everything proves nothing. Each kernel below is the same real Flax code
as its sibling example, paired with a property one might easily assume of it. None of them hold,
and ``python examples/flax/broken.py`` prints a concrete counterexample for each one. Those
counterexamples come from the real modules, in float64, so the failures are not a weakness of
the prover: the statements are false.

* LayerNorm is scale invariant *only* when ``eps = 0`` (``layernorm.py`` proves that case).
  With ``eps > 0``, scaling a small input up changes the output.
* A GRU's state stays in ``[-1, 1]`` only if it *starts* there (``recurrent.py`` assumes it).
  One step from a large state leaves the box.
* An LSTM's cell state is *not* bounded: only its hidden output is.
* EMA warmup is a running mean only *during* warmup (``ema.py``). Past it, the rate is frozen
  at ``1 - decay``.
* A bias added to every *key* cannot change attention (``attention.py``); one added to every
  *value* shifts the output by exactly that bias.
* Softmax sums to 1 only for a non-empty vector (``softmax.py`` declares ``n + 1`` entries); an
  empty one sums to 0.
"""

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import noether
from flax import nnx
from noether import Custom, Int, Real, at, eq, forall_idx, ge, gt, le

WARMUP = 1000


def _in_unit_box(x):
    return forall_idx(x, lambda i: noether.and_(ge(at(x, i), -1.0), le(at(x, i), 1.0)))


# --- LayerNorm: scale invariance needs eps = 0 -------------------------------------------------

_LN = nnx.split(nnx.LayerNorm(1, use_scale=False, use_bias=False, rngs=nnx.Rngs(0)))[0]


def layer_norm(x, eps):
    ln = nnx.merge(_LN, {})
    ln.epsilon = nnx.data(eps)
    return ln(x)


def scale_invariant_with_eps(f, x, eps, c):
    return [gt(eps, 0.0), gt(c, 0.0)], eq(f(c * x, eps), f(x, eps))


@noether.prove(
    Custom(build=scale_invariant_with_eps, name="scale_invariant_with_eps",
           extra_args={"c": noether.Real[()]}),
    shapes={"x": "n", "eps": ()},
    expect_fail=["scale_invariant_with_eps"],
)
def broken_layernorm(x, eps):
    return layer_norm(x, eps)


# --- GRU: the box is invariant, not attracting in one step -----------------------------------

_GRU = nnx.split(nnx.GRUCell(1, 1, rngs=nnx.Rngs(0)))[0]
_GRU_SHAPES = {"wi": ("m", "3*n"), "bi": ("3*n",), "wh": ("n", "3*n")}


def gru_cell(wi, bi, wh):
    return nnx.merge(_GRU, {"dense_i": {"kernel": wi, "bias": bi}, "dense_h": {"kernel": wh}})


def lands_in_box_from_anywhere(f, h, x, wi, bi, wh):
    return [], _in_unit_box(f(h, x, wi, bi, wh))


@noether.prove(
    Custom(build=lands_in_box_from_anywhere, name="lands_in_unit_box_from_anywhere"),
    shapes={"h": "n", "x": "m", **_GRU_SHAPES},
    expect_fail=["lands_in_unit_box_from_anywhere"],
)
def broken_gru_step(h, x, wi, bi, wh):
    return gru_cell(wi, bi, wh)(h, x)[0]


# --- LSTM: the hidden output is bounded, the cell state is not -------------------------------

_LSTM = nnx.split(nnx.LSTMCell(1, 1, rngs=nnx.Rngs(0)))[0]
_LSTM_SHAPES = {
    **{f"wi{g}": ("m", "n") for g in "ifgo"},
    **{f"wh{g}": ("n", "n") for g in "ifgo"},
    **{f"bh{g}": ("n",) for g in "ifgo"},
}


def lstm_cell(w):
    # The input gates' attributes are ii, if_ (``if`` is a keyword), ig, io.
    gates = {("if_" if g == "f" else f"i{g}"): {"kernel": w[f"wi{g}"]} for g in "ifgo"}
    gates |= {f"h{g}": {"kernel": w[f"wh{g}"], "bias": w[f"bh{g}"]} for g in "ifgo"}
    return nnx.merge(_LSTM, gates)


def cell_state_bounded(f, c, h, x, **w):
    return [_in_unit_box(c)], _in_unit_box(f(c, h, x, **w))


@noether.prove(
    Custom(build=cell_state_bounded, name="cell_state_stays_in_unit_box"),
    shapes={"c": "n", "h": "n", "x": "m", **_LSTM_SHAPES},
    expect_fail=["cell_state_stays_in_unit_box"],
)
def broken_lstm_step(c, h, x, wii, wif, wig, wio, whi, whf, whg, who, bhi, bhf, bhg, bho):
    w = dict(wii=wii, wif=wif, wig=wig, wio=wio, whi=whi, whf=whf, whg=whg, who=who,
             bhi=bhi, bhf=bhf, bhg=bhg, bho=bho)
    (new_c, _), _ = lstm_cell(w)((c, h), x)
    return new_c


# --- EMA: a running mean during warmup, and not after ----------------------------------------


class Weights(nnx.Module):
    def __init__(self, w):
        self.w = nnx.Param(w)


def _ema_update(avg, param, decay, count):
    ema = nnx.EMA(Weights(avg), decay=0.5, warmup_steps=WARMUP)
    ema.decay = nnx.data(decay)
    ema.count[...] = count.astype(ema.count.dtype)
    ema.update(Weights(param))
    return ema.params["w"][...]


def running_mean_past_warmup(f, avg, param, decay, count):
    hyps = [eq(decay, noether.exact(WARMUP, WARMUP + 1)), ge(count, WARMUP)]
    return hyps, eq(f(avg, param, decay, count), ((count + 1.0) * avg + param) / (count + 2.0))


@noether.prove(
    Custom(build=running_mean_past_warmup, name="running_mean_past_warmup"),
    shapes={"avg": "n", "param": "n", "decay": (), "count": Int[()]},
    expect_fail=["running_mean_past_warmup"],
)
def broken_ema_update(avg, param, decay, count):
    return _ema_update(avg, param, decay, count)


# --- attention: the key bias is dead weight, the value bias is not ---------------------------


def attend(q, k, v):
    out = nnx.dot_product_attention(
        q[None, None, :], k[:, None, :], v[:, None, :], dropout_rate=0.1, deterministic=True
    )
    return jnp.squeeze(out, axis=(0, 1))


def value_bias_is_irrelevant(f, q, k, v, c):
    return [], eq(f(q, k, v + c), f(q, k, v))


@noether.prove(
    Custom(build=value_bias_is_irrelevant, name="value_bias_is_irrelevant",
           extra_args={"c": Real["e"]}),
    shapes={"q": "d", "k": ("L+1", "d"), "v": ("L+1", "e")},
    expect_fail=["value_bias_is_irrelevant"],
)
def broken_attention(q, k, v):
    return attend(q, k, v)


# --- softmax of possibly nothing ----------------------------------------------------------------


def sums_to_one(f, x):
    return [], eq(noether.sum(f(x)), 1.0)


@noether.prove(
    Custom(build=sums_to_one, name="sums_to_one"),
    shapes={"x": "n"},
    expect_fail=["sums_to_one"],
)
def broken_softmax(x):
    return nnx.softmax(x)


# --- the counterexamples ----------------------------------------------------------------------

if __name__ == "__main__":
    x = jnp.array([1.0, -1.0])
    print("LayerNorm, eps=1:  f(x) =", layer_norm(x, 1.0), "  f(10x) =", layer_norm(10 * x, 1.0))

    one = jnp.ones((1, 3))
    h = gru_cell(0 * one, jnp.array([0.0, 10.0, 0.0]), 0 * one)(jnp.array([5.0]), jnp.array([0.0]))[0]
    print("GRU from h=5 with z≈1:  h' =", h)

    w = {k: jnp.zeros((1, 1)) for k in _LSTM_SHAPES if not k.startswith("bh")}
    w |= {k: jnp.array([10.0]) for k in _LSTM_SHAPES if k.startswith("bh")}
    c = broken_lstm_step(jnp.array([1.0]), jnp.array([0.0]), jnp.array([0.0]), **w)
    print("LSTM from c=1, gates open:  c' =", c)

    avg, param, count = jnp.array([0.0]), jnp.array([1.0]), jnp.array(5000)
    got = _ema_update(avg, param, WARMUP / (WARMUP + 1), count)
    print("EMA at count=5000:  update =", got, "  running mean would be", 1 / (5000 + 2))

    q, k, v = jnp.ones(2), jnp.eye(2), jnp.eye(2)
    print("attention, value bias c=[5, 5]:", attend(q, k, v + 5.0), " vs ", attend(q, k, v))
    print("softmax of an empty vector sums to", float(nnx.softmax(jnp.zeros(0)).sum()))

"""``flax.nnx.EMA``, proved: the real class, traced through ``update``.

Nothing here re-implements the EMA. Each kernel builds an ``nnx.EMA`` around
the given parameter, sets its state, calls ``ema.update`` and returns the new
average, so the theorems are about the code in ``flax/nnx/training/ema.py``.

The decay is traced rather than fixed, so every theorem holds for every decay
in ``[0, 1)``; it is installed with ``nnx.data`` after construction, which
skips the constructor's range check, so that check is restated as a
hypothesis. ``warmup_steps`` must be a Python int (``EMA`` branches on it), so
the warmup theorems are for ``WARMUP`` updates, a realistic value.
"""

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import noether
from flax import nnx
from noether import Custom, Int, Real, at, eq, forall_idx, ge, le, lt

WARMUP = 1000


class Weights(nnx.Module):
    def __init__(self, w):
        self.w = nnx.Param(w)


def _update(avg, param, decay, count=None, warmup_steps=0):
    ema = nnx.EMA(Weights(avg), decay=0.5, warmup_steps=warmup_steps)
    ema.decay = nnx.data(decay)
    if count is not None:
        ema.count[...] = count.astype(ema.count.dtype)
    ema.update(Weights(param))
    return ema.params["w"][...]


def _decay_ok(decay):
    return [ge(decay, 0.0), lt(decay, 1.0)]


def _in_box(x, lo, hi):
    return forall_idx(x, lambda i: noether.and_(ge(at(x, i), lo), le(at(x, i), hi)))


# --- one update, every decay, every warmup count -------------------------------------------


def stays_in_box(f, avg, param, decay, count, lo, hi):
    """If the average and the new parameter lie in [lo, hi], so does the new average."""
    hyps = _decay_ok(decay) + [ge(count, 0), _in_box(avg, lo, hi), _in_box(param, lo, hi)]
    return hyps, _in_box(f(avg, param, decay, count), lo, hi)


def warmup_ends_on_schedule(f, avg, param, decay, count, lo, hi):
    """The docstring's claim: at the WARMUP-th update the rate is exactly 1 - decay."""
    hyps = _decay_ok(decay) + [eq(count, WARMUP - 1)]
    return hyps, eq(f(avg, param, decay, count), decay * avg + (1.0 - decay) * param)


def plain_ema_after_warmup(f, avg, param, decay, count, lo, hi):
    """...and from then on it is the plain EMA."""
    hyps = _decay_ok(decay) + [ge(count, WARMUP - 1)]
    return hyps, eq(f(avg, param, decay, count), decay * avg + (1.0 - decay) * param)


def warmup_is_running_mean(f, avg, param, decay, count, lo, hi):
    """With decay = W/(W+1), warmup's rate is 1/(count+2): during warmup the update is the
    running mean of the initial average and every parameter so far."""
    hyps = [eq(decay, noether.exact(WARMUP, WARMUP + 1)), ge(count, 0), le(count, WARMUP - 1)]
    return hyps, eq(
        f(avg, param, decay, count), ((count + 1.0) * avg + param) / (count + 2.0)
    )


_BOX = {"lo": Real[()], "hi": Real[()]}


@noether.prove(
    Custom(build=stays_in_box, name="stays_in_box", extra_args=_BOX),
    Custom(build=warmup_ends_on_schedule, name="warmup_ends_on_schedule", extra_args=_BOX),
    Custom(build=plain_ema_after_warmup, name="plain_ema_after_warmup", extra_args=_BOX),
    Custom(build=warmup_is_running_mean, name="warmup_is_running_mean", extra_args=_BOX),
    shapes={"avg": "n", "param": "n", "decay": (), "count": Int[()]},
    # An input that meets the hypotheses: the search would not land on this count.
    witness={"count": WARMUP - 1, "decay": 0.5, "n": 2},
)
def ema_warmup_update(avg, param, decay, count):
    return _update(avg, param, decay, count, warmup_steps=WARMUP)


# --- a whole training run ---------------------------------------------------------------------


def run_stays_in_box(f, avg, params, decay, lo, hi):
    """However long training runs, the average never leaves a box the parameters stay in."""
    hyps = _decay_ok(decay) + [_in_box(avg, lo, hi), _in_box(params, lo, hi)]
    return hyps, _in_box(f(avg, params, decay), lo, hi)


@noether.prove(
    Custom(build=run_stays_in_box, name="run_stays_in_box", extra_args=_BOX),
    shapes={"avg": "n", "params": ("t", "n"), "decay": ()},
)
def ema_over_training(avg, params, decay):
    """``ema.update`` once per training step, over a trajectory of ``t`` parameter vectors."""
    out, _ = jax.lax.scan(lambda a, p: (_update(a, p, decay), None), avg, params)
    return out

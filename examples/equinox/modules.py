"""Theorems about real Equinox (``equinox.Module``) models, passed directly as PyTree arguments.

Noether's general PyTree support lets an ``equinox.Module`` whose array leaves hold
``Real[...]`` specs be passed straight into ``shapes=`` — static leaves such as
activation functions (``jax.nn.tanh``, ``jax.nn.sigmoid``) stay intact across tracing.

Every theorem below quantifies over **every** layer width, grid size, and weight value.
"""

import equinox as eqx
import jax
import jax.numpy as jnp

import noether
from noether import Bounded, Conserves, Linear, Real, RematEquivalent
from noether import numpy as nnp


def _linear_spec(out_dim, in_dim, *, use_bias=True):
    """Build an ``eqx.nn.Linear`` whose weight (and optional bias) hold symbolic ``Real`` specs."""
    tmpl = eqx.nn.Linear(1, 1, use_bias=use_bias, key=jax.random.PRNGKey(0))
    if use_bias:
        return eqx.tree_at(
            lambda l: (l.weight, l.bias), tmpl, (Real[out_dim, in_dim], Real[out_dim])
        )
    return eqx.tree_at(lambda l: l.weight, tmpl, Real[out_dim, in_dim])


# ---------------------------------------------------------------------------
# 1. eqx.nn.Linear (bias-free): exact linearity for all (m, n) and all weights
# ---------------------------------------------------------------------------


@noether.prove(
    Linear(in_="x"),
    shapes={"layer": _linear_spec("m", "n", use_bias=False), "x": "n"},
)
def eqx_linear_no_bias(layer, x):
    """Real ``eqx.nn.Linear(use_bias=False)`` is linear in ``x`` for every ``(m, n)``."""
    return layer(x)


# ---------------------------------------------------------------------------
# 2. Custom eqx.Module: neural finite-volume PDE flux with exact conservation
# ---------------------------------------------------------------------------


class NeuralFlux(eqx.Module):
    """A 1D learned finite-volume flux module with a hidden ``tanh`` layer."""

    w1: jax.Array
    w2: jax.Array
    b1: jax.Array
    activation: callable = jax.nn.tanh

    def face_flux(self, u_left, u_right):
        # Local two-point stencil: hidden state from (u_left, u_right), projected to scalar flux.
        h = self.activation(self.w1 * u_left + self.w2 * u_right + self.b1)
        return jnp.tanh(h) * (u_left + u_right)


_NEURAL_FLUX_SPEC = NeuralFlux(w1=Real[()], w2=Real[()], b1=Real[()], activation=jax.nn.tanh)


@noether.prove(
    Conserves(noether.sum, of="u"),
    shapes={"model": _NEURAL_FLUX_SPEC, "u": "n", "dt": ()},
)
def eqx_neural_fv_step(model, u, dt):
    """Conservative finite-volume update driven by a real ``equinox.Module`` neural flux.

    Proves exact mass conservation for every grid size ``n`` and every weight value.
    """
    F = model.face_flux(u, nnp.roll(u, -1))
    return u - dt * (F - nnp.roll(F, 1))


@noether.prove(
    Conserves(noether.sum, of="u"),
    shapes={"model": _NEURAL_FLUX_SPEC, "u": "n", "dt": ()},
    expect_fail=["conserves sum(u)"],
)
def broken_eqx_neural_fv_step(model, u, dt):
    """Negative control: non-conservative update (missing flux difference) must not prove."""
    F = model.face_flux(u, nnp.roll(u, -1))
    return u - dt * F


# ---------------------------------------------------------------------------
# 3. Checkpointed Equinox neural PDE rollout: RematEquivalent
# ---------------------------------------------------------------------------


def _uncheckpointed_eqx_rollout(model, u, dt):
    F1 = model.face_flux(u, nnp.roll(u, -1))
    u1 = u - dt * (F1 - nnp.roll(F1, 1))
    F2 = model.face_flux(u1, nnp.roll(u1, -1))
    return u1 - dt * (F2 - nnp.roll(F2, 1))


@noether.prove(
    RematEquivalent(to=_uncheckpointed_eqx_rollout, wrt="u"),
    shapes={"model": _NEURAL_FLUX_SPEC, "u": "n", "dt": ()},
)
@eqx.filter_checkpoint
def checkpointed_eqx_rollout(model, u, dt):
    """Checkpointed 2-step Equinox neural PDE rollout: primal AND gradient match identically."""
    F1 = model.face_flux(u, nnp.roll(u, -1))
    u1 = u - dt * (F1 - nnp.roll(F1, 1))
    F2 = model.face_flux(u1, nnp.roll(u1, -1))
    return u1 - dt * (F2 - nnp.roll(F2, 1))


# ---------------------------------------------------------------------------
# 4. Bounded Equinox sigmoid gate (e.g. a learned flux limiter output head)
# ---------------------------------------------------------------------------


class SigmoidLimiterHead(eqx.Module):
    """Equinox output head mapping features through ``eqx.nn.Linear`` + ``sigmoid``."""

    linear: eqx.nn.Linear
    activation: callable = jax.nn.sigmoid

    def __call__(self, x):
        return self.activation(self.linear(x))


_LIMITER_HEAD_SPEC = SigmoidLimiterHead(
    linear=_linear_spec("m", "n", use_bias=True),
    activation=jax.nn.sigmoid,
)


@noether.prove(
    Bounded(lo=0.0, hi=1.0),
    shapes={"head": _LIMITER_HEAD_SPEC, "x": "n"},
)
def eqx_sigmoid_limiter_head(head, x):
    """Real ``eqx.nn.Linear`` + ``sigmoid`` head stays in ``[0, 1]`` for all ``(m, n)`` and weights."""
    return head(x)

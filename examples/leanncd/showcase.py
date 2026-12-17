"""LeanNCD-inspired verification showcase.

Demonstrates four capabilities end-to-end in Lean 4:

1. **Axis-polymorphic lifting, broadcasting & batched contractions** (``Tensor.broadcastAxis``,
   ``Tensor.sumAxis``, ``Tensor.batchedMatvec``).
2. **Optics / reverse-mode AD verification** (``AdjointCorrect`` on a hand-written
   ``@jax.custom_vjp``, plus ``RematEquivalent`` on ``@jax.checkpoint``).
3. **Graph-rewrite equivalence** (``Equivalent(to=ref)`` for transferring invariants from a
   clean reference kernel to a fused rewrite).
4. **Parameter-state separation (``Stage`` / ``Para``) and Strang splitting**
   (``strang(A, B)`` composing conservative stages).
"""

import jax
import jax.numpy as jnp

import noether
from noether import (
    AdjointCorrect,
    Conserves,
    Custom,
    Equivalent,
    Linear,
    RematEquivalent,
    Stage,
    strang,
)
from noether import numpy as nnp


# ---------------------------------------------------------------------------
# 1. Axis-polymorphic broadcasting, arbitrary-axis sum, and batched contractions
# ---------------------------------------------------------------------------


@noether.prove(
    Custom(
        name="broadcast_sum_invariant",
        build=lambda fn, profile, E: (
            [],
            noether.eq(
                jnp.sum(fn(profile, E)),
                jnp.sum(E) + jnp.sum(jnp.broadcast_to(profile[None, :, None], E.shape)),
            ),
        ),
    ),
    shapes={"profile": "nx", "E": ("ng", "nx", "ny")},
)
def axis_broadcast_sum(profile, E):
    """Broadcast a 1D radial profile `(nx,)` to `(ng, nx, ny)` and reduce over interior axis 1."""
    b = jnp.broadcast_to(profile[None, :, None], E.shape)
    return jnp.sum(E + b, axis=1)


@noether.prove(
    Linear(in_="x"),
    shapes={"A": ("b", "m", "n"), "x": ("b", "n")},
)
def batched_linear_layer(A, x):
    """Batched matrix-vector product via `Tensor.batchedMatvec`."""
    return jnp.einsum("bij,bj->bi", A, x)


# ---------------------------------------------------------------------------
# 2. Optics / reverse-mode AD: custom_vjp adjoint correctness & checkpointing
# ---------------------------------------------------------------------------


def kinetic_primal(v, rho):
    return 0.5 * rho * v**2


@jax.custom_vjp
def custom_vjp_kinetic(v, rho):
    return 0.5 * rho * v**2


def _kinetic_fwd(v, rho):
    return 0.5 * rho * v**2, (v, rho)


def _kinetic_bwd(res, g):
    v, rho = res
    return (rho * v * g, 0.5 * v**2 * g)


custom_vjp_kinetic.defvjp(_kinetic_fwd, _kinetic_bwd)

custom_vjp_kinetic = noether.prove(
    custom_vjp_kinetic,
    AdjointCorrect(wrt="v", against=kinetic_primal),
    shapes={"v": "n", "rho": "n"},
)


@jax.custom_vjp
def broken_custom_vjp_kinetic(v, rho):
    return 0.5 * rho * v**2


def _broken_bwd(res, g):
    v, rho = res
    return (0.5 * rho * v * g, 0.5 * v**2 * g)  # wrong factor 0.5 instead of 1


broken_custom_vjp_kinetic.defvjp(_kinetic_fwd, _broken_bwd)

broken_custom_vjp_kinetic = noether.prove(
    broken_custom_vjp_kinetic,
    AdjointCorrect(wrt="v", against=kinetic_primal),
    shapes={"v": "n", "rho": "n"},
    expect_fail=["adjoint correct wrt v"],
)


def uncheckpointed_advect(u, c):
    y = u - c * (u - nnp.roll(u, 1))
    return y - c * (y - nnp.roll(y, 1))


@noether.prove(
    RematEquivalent(to=uncheckpointed_advect, wrt="u"),
    shapes={"u": "n", "c": ()},
)
@jax.checkpoint
def checkpointed_advect(u, c):
    """Checkpointed two-step advection: primal AND reverse-mode pullback match identically."""
    y = u - c * (u - nnp.roll(u, 1))
    return y - c * (y - nnp.roll(y, 1))


# ---------------------------------------------------------------------------
# 3. Compositional graph-rewrite equivalence
# ---------------------------------------------------------------------------


@noether.prove(
    Conserves(noether.sum, of="u"),
    shapes={"u": "n", "c": (), "k": ()},
)
def ref_advect_diffuse(u, c, k):
    """Clean textbook reference: advection flux plus diffusion flux."""
    adv = c * (u - nnp.roll(u, 1))
    dif = k * (2.0 * u - nnp.roll(u, 1) - nnp.roll(u, -1))
    return u - adv - dif


@noether.prove(
    Equivalent(to=ref_advect_diffuse),
    shapes={"u": "n", "c": (), "k": ()},
)
def fused_advect_diffuse(u, c, k):
    """Fused stencil rewrite with combined weights; equivalent to `ref_advect_diffuse`."""
    return (1.0 - c - 2.0 * k) * u + (c + k) * nnp.roll(u, 1) + k * nnp.roll(u, -1)


# ---------------------------------------------------------------------------
# 4. First-class Para / Stage separation and Strang splitting
# ---------------------------------------------------------------------------


def _advect_stage(u, dt, c, k):
    flux = c * u
    return u - dt * (flux - nnp.roll(flux, 1))


def _diffuse_stage(u, dt, c, k):
    flux = k * (u - nnp.roll(u, -1))
    return u - dt * (flux - nnp.roll(flux, 1))


_strang_stage = strang(
    Stage(_advect_stage, state="u", params=("dt", "c", "k")),
    Stage(_diffuse_stage, state="u", params=("dt", "c", "k")),
    name="strang_advect_diffuse",
)


@noether.prove(
    Conserves(noether.sum, of="u"),
    shapes={"u": "n", "dt": (), "c": (), "k": ()},
)
def strang_advect_diffuse(u, dt, c, k):
    """Symmetric Strang split A(dt/2) ∘ B(dt) ∘ A(dt/2) built from `Stage`s."""
    return _strang_stage(u, dt, c, k)

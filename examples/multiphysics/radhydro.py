"""Multiphysics verification examples inspired by Adirondax.

Exercises four capabilities together:

* **PyTree / dict parameters** (``W = {"P": ...}``, ``U = {"mass": ..., "energy": ...}``)
  so real simulation kernels can be verified without unpacking state dicts.
* **3D / 4D shifts and leading-axis sums** (``roll1``, ``roll2``, ``jnp.sum(..., axis=0)``)
  for multigroup radiation fields of shape ``(ng, nx, ny)``.
* **Opaque ``lax.custom_root``**: models an implicit solve (Newton-Krylov / GMRES / CG)
  as an uninterpreted root, proving that total (gas + radiation) energy is conserved
  **even when the iterative solver stops before converging**.
* **``lax.while_loop`` induction**: lifts a one-step conservation law across an adaptive
  timestepping loop ``while t < t_target`` with a multi-part carry ``(u, t)``.
* **Non-periodic boundary flux balance**: proves ``sum(u_new) - sum(u) = dt * (F[0] - F[n])``
  from ``F[1:] - F[:-1]`` on symbolic face arrays of shape ``n + 1``.
"""

import jax
import jax.numpy as jnp
from jax import lax

import noether
from noether import Conserves, Custom, Real


# ---------------------------------------------------------------------------
# 1. Implicit multigroup FLD radiation-hydrodynamics (inexact-solver theorem)
# ---------------------------------------------------------------------------


def _fld_diffusion(E, kx, ky, dt):
    """2D periodic flux-limited diffusion divergence on a 3D multigroup field (ng, nx, ny)."""
    Fx = kx * (E - jnp.roll(E, -1, axis=1))
    Fy = ky * (E - jnp.roll(E, -1, axis=2))
    div_x = Fx - jnp.roll(Fx, 1, axis=1)
    div_y = Fy - jnp.roll(Fy, 1, axis=2)
    return dt * (div_x + div_y)


@noether.prove(
    Custom(
        name="conserves_total_energy_inexact",
        build=lambda fn, W, E, kx, ky, dt, gamma: (
            [],
            noether.eq(
                jnp.sum(fn(W, E, kx, ky, dt, gamma)[0]["P"] / (gamma - 1.0))
                + jnp.sum(fn(W, E, kx, ky, dt, gamma)[1]),
                jnp.sum(W["P"] / (gamma - 1.0)) + jnp.sum(E),
            ),
        ),
    ),
    shapes={
        "W": {"P": ("nx", "ny")},
        "E": ("ng", "nx", "ny"),
        "kx": ("ng", "nx", "ny"),
        "ky": ("ng", "nx", "ny"),
        "dt": (),
        "gamma": (),
    },
    assume=[lambda gamma: noether.gt(gamma, 1.0)],
)
def implicit_multigroup_fld_step(W, E, kx, ky, dt, gamma):
    """Implicit multigroup FLD step modelled on ``adirondax.radiation.fld2d``.

    ``lax.custom_root`` solves the implicit system for ``E_new``; the gas then
    receives ``-(E_new - E + diffused)`` summed over all frequency groups.
    Because ``custom_root`` is modelled opaquely, the proof establishes exact
    total energy conservation for **any** ``E_new`` — even an unconverged
    GMRES/CG iterate.
    """

    def residual(E_cand):
        return E_cand - E + _fld_diffusion(E_cand, kx, ky, dt)

    def solve(f, x0):
        # One damped Picard step (deliberately inexact!).
        return x0 - 0.1 * f(x0)

    def tangent_solve(g, y):
        return y

    E_new = lax.custom_root(residual, E, solve, tangent_solve)
    diffused = _fld_diffusion(E_new, kx, ky, dt)
    d_internal = -jnp.sum(E_new - E + diffused, axis=0)
    P_new = W["P"] + (gamma - 1.0) * d_internal
    return {"P": P_new}, E_new


@noether.prove(
    Custom(
        name="conserves_total_energy_inexact",
        build=lambda fn, W, E, kx, ky, dt, gamma: (
            [],
            noether.eq(
                jnp.sum(fn(W, E, kx, ky, dt, gamma)[0]["P"] / (gamma - 1.0))
                + jnp.sum(fn(W, E, kx, ky, dt, gamma)[1]),
                jnp.sum(W["P"] / (gamma - 1.0)) + jnp.sum(E),
            ),
        ),
    ),
    shapes={
        "W": {"P": ("nx", "ny")},
        "E": ("ng", "nx", "ny"),
        "kx": ("ng", "nx", "ny"),
        "ky": ("ng", "nx", "ny"),
        "dt": (),
        "gamma": (),
    },
    assume=[lambda gamma: noether.gt(gamma, 1.0)],
    expect_fail=["conserves_total_energy_inexact"],
)
def broken_fld_step(W, E, kx, ky, dt, gamma):
    """Negative control: flipped sign on gas heating must NOT prove."""

    def residual(E_cand):
        return E_cand - E + _fld_diffusion(E_cand, kx, ky, dt)

    E_new = lax.custom_root(residual, E, lambda f, x0: x0 - 0.1 * f(x0), lambda g, y: y)
    diffused = _fld_diffusion(E_new, kx, ky, dt)
    d_internal = jnp.sum(E_new - E + diffused, axis=0)  # missing minus sign
    return {"P": W["P"] + (gamma - 1.0) * d_internal}, E_new


# ---------------------------------------------------------------------------
# 2. Adaptive-timestep while_loop conservation
# ---------------------------------------------------------------------------


@noether.prove(
    Conserves(noether.sum, of="u"),
    shapes={"u": "n", "c": (), "dt": (), "t_target": ()},
)
def adaptive_advect(u, c, dt, t_target):
    """Advance periodic advection with an adaptive ``lax.while_loop`` until ``t_target``."""

    def cond(carry):
        _u, t = carry
        return t < t_target

    def body(carry):
        u_cur, t = carry
        step_dt = jnp.minimum(dt, t_target - t)
        flux = c * u_cur
        u_next = u_cur - step_dt * (flux - jnp.roll(flux, 1))
        return u_next, t + step_dt

    u_final, _ = lax.while_loop(cond, body, (u, 0.0))
    return u_final


# ---------------------------------------------------------------------------
# 3. Dict-state 2D finite-volume conservation
# ---------------------------------------------------------------------------


@noether.prove(
    Conserves(noether.sum, of="U.mass"),
    Conserves(noether.sum, of="U.energy"),
    shapes={
        "U": {"mass": ("nx", "ny"), "energy": ("nx", "ny")},
        "fx": {"mass": ("nx", "ny"), "energy": ("nx", "ny")},
        "fy": {"mass": ("nx", "ny"), "energy": ("nx", "ny")},
        "dt": (),
    },
)
def fv_dict_step(U, fx, fy, dt):
    """2D periodic finite-volume update operating directly on state dicts."""
    return {
        k: U[k]
        - dt * (fx[k] - jnp.roll(fx[k], 1, axis=0))
        - dt * (fy[k] - jnp.roll(fy[k], 1, axis=1))
        for k in ("mass", "energy")
    }


# ---------------------------------------------------------------------------
# 4. Non-periodic 1D boundary flux balance (F[1:] - F[:-1])
# ---------------------------------------------------------------------------


@noether.prove(
    Custom(
        name="boundary_flux_balance",
        build=lambda fn, u, F, dt: (
            [],
            noether.eq(
                jnp.sum(fn(u, F, dt)) - jnp.sum(u),
                dt * (F[0] - F[-1]),
            ),
        ),
    ),
    shapes={"u": "n", "F": "n + 1", "dt": ()},
)
def nonperiodic_fv_step(u, F, dt):
    """Non-periodic 1D finite-volume update: mass change equals net boundary flux."""
    return u - dt * (F[1:] - F[:-1])

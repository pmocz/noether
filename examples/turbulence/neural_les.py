"""A neural subgrid closure for Burgers turbulence that cannot blow up, whatever its weights.

Large-eddy simulation solves for the large scales and models what the unresolved ones do to
them. A learned model can fit data well and still destabilise the solver it is put in. Here the
physics is in the architecture, so the theorems hold for every weight, every hidden width and
every grid size: retraining the network cannot break them.

The equation is ``u_t + (u²/2)_x = nu u_xx + (closure)`` on a periodic grid. With
``du = u[i+1] - u[i]`` the closure is the divergence of the flux ``mixing(du) du``, an eddy
viscosity ``dx mixing(du)``. Smagorinsky's model is ``mixing = C |du|``.

* The network sees differences of velocity, never the velocity: the closure is Galilean invariant.
* It has no biases, and ``relu`` is positively homogeneous: the eddy viscosity scales as
  Smagorinsky's does, with no epsilon, normalisation or reference velocity.
* Its features are symmetric under a reflection of the stencil.
* Its output passes through ``abs``: the model only drains energy. This forbids backscatter.

The convective flux ``(l² + l r + r²) / 6`` conserves ``Σ u²`` exactly, and the time step is an
explicit midpoint step whose length is relaxed (Ketcheson 2019) so that it cannot add energy.
Together: ``Σ u²`` never grows, for any weights, any ``dt ≥ 0`` and any number of steps.

What is not proved: that the closure is accurate. ``_run_burgers_les.py`` measures that.

The kernels take ``inv_dx = 1 / dx``: a kernel that divides carries a side condition, and its
callers' proofs could then not go through its theorems alone. For the same reason each kernel
lists a built-in property first, and ``_claim`` states properties of the kernel by name.
"""

import jax
import jax.numpy as jnp
from jax import lax

jax.config.update("jax_enable_x64", True)

import noether
from noether import Conserves, Custom, Dissipative, Equivariant, Homogeneous, Real, ge
from noether.spec.trace import opaque

THETA = {"a": "h", "b": "h", "c": "h", "out": "h"}
MODEL = {"theta": THETA, "u": "n", "inv_dx": ()}
GRID = [lambda inv_dx: ge(inv_dx, 0.0)]
SIXTH = 1.0 / 6.0


def _claim(name, build, **kw):
    """A ``Custom`` property whose statement says ``kernel(...)`` and not the kernel's body."""
    return Custom(name=name, build=lambda fn, **args: ([], build(opaque(fn), **args)), **kw)


def _network(theta, du):
    """Bias-free ``3 → h → 1`` ReLU network on each face's jump and its two neighbours'."""
    left, right = jnp.roll(du, 1), jnp.roll(du, -1)
    z = (
        theta["a"][:, None] * du[None, :]
        + theta["b"][:, None] * (left + right)[None, :]
        + theta["c"][:, None] * jnp.abs(right - left)[None, :]
    )
    return theta["out"] @ jnp.maximum(z, 0.0)


@noether.prove(
    Homogeneous(degree=1, in_="du", scale="positive"),
    Equivariant(under=noether.shift(1), in_="du"),
    _claim("nonneg", lambda fn, theta, du: ge(fn(theta, du), 0.0)),
    _claim(
        "mirror", lambda fn, theta, du: noether.eq(fn(theta, jnp.flip(du)), jnp.flip(fn(theta, du)))
    ),
    shapes={"theta": THETA, "du": "n"},
)
def mixing(theta, du):
    """The learned eddy viscosity over ``dx``, on the face between cells ``i`` and ``i + 1``."""
    return jnp.abs(_network(theta, du))


NO_NET_FORCE = _claim(
    "conserves_momentum", lambda fn, **kw: noether.eq(jnp.sum(fn(*kw.values())), 0.0)
)


@noether.prove(
    Dissipative(of="u"),
    NO_NET_FORCE,
    _claim(
        "galilean_invariant",
        lambda fn, theta, u, inv_dx, boost: noether.eq(
            fn(theta, u + boost, inv_dx), fn(theta, u, inv_dx)
        ),
        extra_args={"boost": Real[()]},
    ),
    Equivariant(under=lambda u: -jnp.flip(u), in_="u"),
    Homogeneous(degree=2, in_="u", scale="positive"),
    shapes=MODEL,
    assume=GRID,
)
def closure(theta, u, inv_dx):
    """The subgrid force: the divergence of ``mixing(du) du``."""
    du = jnp.roll(u, -1) - u
    flux = mixing(theta, du) * du
    return inv_dx * (flux - jnp.roll(flux, 1))


@noether.prove(
    Dissipative(of="u"),
    NO_NET_FORCE,
    _claim(
        "galilean_covariant",
        lambda fn, theta, u, inv_dx, nu, boost: noether.eq(
            fn(theta, u + boost, inv_dx, nu),
            fn(theta, u, inv_dx, nu)
            - SIXTH * (3.0 * boost * inv_dx) * (jnp.roll(u, -1) - jnp.roll(u, 1)),
        ),
        extra_args={"boost": Real[()]},
    ),
    shapes={**MODEL, "nu": ()},
    assume=[*GRID, lambda nu: ge(nu, 0.0)],
)
def les_rhs(theta, u, inv_dx, nu):
    """``du/dt``: energy-conserving convection, molecular viscosity and the closure.

    In a moving frame it gains exactly the centred advection term, whose factor 1/2 is
    ``SIXTH * 3``: the program's 1/6 is a float, and so its advection speed is off by a rounding.
    """
    r = jnp.roll(u, -1)
    flux = SIXTH * (u**2 + u * r + r**2) - nu * inv_dx * (r - u)
    return closure(theta, u, inv_dx) - inv_dx * (flux - jnp.roll(flux, 1))


STEP = {**MODEL, "nu": (), "dt": ()}
STEP_ASSUME = [*GRID, lambda nu: ge(nu, 0.0), lambda dt: ge(dt, 0.0)]


def _proposed_relaxation(num, den):
    """``num / den``, a hair short. Noether models ``custom_root`` as returning any number."""

    def solve(residual, _):
        b = -residual(0.0)
        return (1.0 - 1.0e-5) * b / (residual(1.0) + b + 1.0e-30)

    return lax.custom_root(
        lambda g: g * den - num, jnp.zeros_like(num), solve, lambda g, y: y / (g(1.0) + 1.0e-30)
    )


def _energy_never_grows(fn, **kw):
    new = fn(*kw.values())
    new = new[0] if isinstance(new, tuple) else new
    return noether.le(jnp.sum(new * new), jnp.sum(kw["u"] * kw["u"]))


ENERGY_NEVER_GROWS = _claim("energy_never_grows", _energy_never_grows)


@noether.prove(
    ENERGY_NEVER_GROWS,
    _claim(
        "conserves_momentum",
        lambda fn, **kw: noether.eq(jnp.sum(fn(*kw.values())[0]), jnp.sum(kw["u"])),
    ),
    shapes=STEP,
    assume=STEP_ASSUME,
)
def les_step(theta, u, inv_dx, nu, dt):
    """One relaxed midpoint step; returns the new state and the time it advanced.

    The midpoint step ``u + dt k2`` changes the energy by ``2 dt <U2, k2>``, which is never
    positive, plus ``dt² (<k2, k2> - <k1, k2>)``, which may be. Shortening the step by
    ``gamma = <k1, k2> / <k2, k2> = 1 + O(dt)`` removes the second part, and advancing time by
    ``gamma dt`` keeps the method second order. The division that finds ``gamma`` is not
    trusted: the step checks its answer, and takes no step if the check fails. Stability needs
    no CFL condition, but a step far beyond it advances little or not at all: see
    ``next_length``.
    """
    k1 = les_rhs(theta, u, inv_dx, nu)
    k2 = les_rhs(theta, u + 0.5 * dt * k1, inv_dx, nu)
    k12, k22 = jnp.sum(k1 * k2), jnp.sum(k2 * k2)
    guess = _proposed_relaxation(k12, k22)
    gamma = lax.select((guess >= 0.0) & (guess * k22 <= k12), guess, jnp.zeros_like(guess))
    return u + dt * gamma * k2, dt * gamma


def next_length(h, advanced, dt):
    """Halve a step that was mostly rejected; otherwise grow back towards ``dt``.

    Without this a step too long for the closure's viscosity is rejected, leaves the state as it
    was, and is rejected again for ever: stable, and useless.
    """
    return lax.select(advanced < 0.5 * h, 0.5 * h, jnp.minimum(dt, 1.1 * h))


@noether.prove(
    Conserves(noether.sum, of="u"),
    ENERGY_NEVER_GROWS,
    shapes={**STEP, "t_end": (), "max_steps": ()},
    assume=STEP_ASSUME,
)
def les_run(theta, u, inv_dx, nu, dt, t_end, max_steps):
    """Adaptive steps of at most ``dt`` until ``t_end`` or ``max_steps``: the theorem holds after
    however many that is."""

    def cond(carry):
        _, t, _, i = carry
        return (t < t_end) & (i < max_steps)

    def body(carry):
        v, t, h, i = carry
        v, advanced = les_step(theta, v, inv_dx, nu, h)
        return v, t + advanced, next_length(h, advanced, dt), i + 1.0

    return lax.while_loop(cond, body, (u, 0.0, dt, 0.0))[0]


# ---------------------------------------------------------------------------
# Negative controls: each drops one ingredient, and the theorem with it.
# ---------------------------------------------------------------------------


@noether.prove(
    Dissipative(of="u"),
    shapes=MODEL,
    assume=GRID,
    expect_fail=["signed_closure_dissipative_u"],
)
def signed_closure(theta, u, inv_dx):
    """Without ``abs`` the network may choose a negative viscosity."""
    du = jnp.roll(u, -1) - u
    flux = _network(theta, du) * du
    return inv_dx * (flux - jnp.roll(flux, 1))


@noether.prove(
    ENERGY_NEVER_GROWS,
    shapes=STEP,
    assume=STEP_ASSUME,
    expect_fail=["energy_never_grows"],
)
def euler_les_step(theta, u, inv_dx, nu, dt):
    """The same right-hand side stepped with forward Euler, which adds ``dt² <k1, k1>``."""
    return u + dt * les_rhs(theta, u, inv_dx, nu)

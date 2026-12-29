"""Make a 2D Euler solver faster, and prove that each faster version is the same solver.

The reference is the step that adirondax (https://github.com/AdirondaxProject/adirondax) takes on
its Kelvin-Helmholtz example: second-order finite volumes (MUSCL-Hancock) with Rusanov fluxes, a
fixed time step, no slope limiter, periodic boundaries. ``_benchmark.py`` proposes and times the
candidates; here each is proved equal to the reference over the reals, for every grid size, or
proved not to be.

* ``fused_step``: one step, fused. Without a limiter the slopes are linear in the cells, so the
  cell widths cancel out of the face states; the conserved variables stay per unit volume; the
  ghost cells are copied once, and slices of one padded array replace the rolls.
* ``conserved_round_trip``: consecutive steps may hand over conserved variables and never go back
  to primitive ones, as long as the density is not zero.
* ``two_step_block``, ``eight_step_block``: fused across time. With 4 or 16 ghost cells, 2 or 8
  steps need one exchange of ghost cells and not 2 or 8.
* ``stale_ghosts`` and ``one_long_step`` are what one might also try. They are different solvers.

``lax.optimization_barrier`` returns its argument, and is modelled as that. It makes XLA store a
stage's result once instead of recomputing it in each neighbour that reads it, which is worth more
than all the algebra: see ``FUSED_EULER.md``.

Floats are modelled as reals: the versions agree to rounding, not bit for bit.
"""

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from jax.lax import optimization_barrier as store_once

import noether
from noether import Equivalent, definition, ge, gt, le
from noether import numpy as nnp

GRID = ("n", "m")
PRIMITIVE = {"rho": GRID, "vx": GRID, "vy": GRID, "p": GRID}
CONSERVED = {"rho": GRID, "mx": GRID, "my": GRID, "en": GRID}


# ---------------------------------------------------------------------------
# The reference: adirondax's hydro_euler2d_fluxes, Cartesian and periodic, line by line.
# ---------------------------------------------------------------------------


@definition
def adirondax_flux(rho_l, u_l, v_l, p_l, rho_r, u_r, v_r, p_r, gamma):
    """``get_flux_llf``; ``u`` is the velocity across the face."""
    en_l = p_l / (gamma - 1.0) + 0.5 * rho_l * (u_l**2 + v_l**2)
    en_r = p_r / (gamma - 1.0) + 0.5 * rho_r * (u_r**2 + v_r**2)
    f_rho = 0.5 * (rho_l * u_l + rho_r * u_r)
    f_mu = 0.5 * (rho_l * u_l**2 + p_l + rho_r * u_r**2 + p_r)
    f_mv = 0.5 * (rho_l * u_l * v_l + rho_r * u_r * v_r)
    f_en = 0.5 * ((en_l + p_l) * u_l + (en_r + p_r) * u_r)
    c_l = jnp.sqrt(gamma * p_l / rho_l) + jnp.abs(u_l)
    c_r = jnp.sqrt(gamma * p_r / rho_r) + jnp.abs(u_r)
    c = jnp.maximum(c_l, c_r)
    return (
        f_rho - c * 0.5 * (rho_r - rho_l),
        f_mu - c * 0.5 * (rho_r * u_r - rho_l * u_l),
        f_mv - c * 0.5 * (rho_r * v_r - rho_l * v_l),
        f_en - c * 0.5 * (en_r - en_l),
    )


def _gradient(f, h, axis):
    return (jnp.roll(f, -1, axis=axis) - jnp.roll(f, 1, axis=axis)) / (2.0 * h)


def _faces(f, slope, h, axis):
    return f + slope * h / 2.0, jnp.roll(f - slope * h / 2.0, -1, axis=axis)


def adirondax_step(rho, vx, vy, p, gamma, dt, dx, dy):
    vol = dx * dy
    mass, momx, momy = rho * vol, rho * vx * vol, rho * vy * vol
    energy = (p / (gamma - 1.0) + 0.5 * rho * (vx**2 + vy**2)) * vol

    rho_x, vx_x, vy_x, p_x = (_gradient(f, dx, 0) for f in (rho, vx, vy, p))
    rho_y, vx_y, vy_y, p_y = (_gradient(f, dy, 1) for f in (rho, vx, vy, p))

    div_v = vx_x + vy_y
    rho_h = rho - 0.5 * dt * (vx * rho_x + vy * rho_y + rho * div_v)
    vx_h = vx - 0.5 * dt * (vx * vx_x + vy * vx_y + (1.0 / rho) * p_x)
    vy_h = vy - 0.5 * dt * (vx * vy_x + vy * vy_y + (1.0 / rho) * p_y)
    p_h = p - 0.5 * dt * (gamma * p * div_v + vx * p_x + vy * p_y)

    rho_l, rho_r = _faces(rho_h, rho_x, dx, 0)
    vx_l, vx_r = _faces(vx_h, vx_x, dx, 0)
    vy_l, vy_r = _faces(vy_h, vy_x, dx, 0)
    p_l, p_r = _faces(p_h, p_x, dx, 0)
    fx = adirondax_flux(rho_l, vx_l, vy_l, p_l, rho_r, vx_r, vy_r, p_r, gamma)

    rho_l, rho_r = _faces(rho_h, rho_y, dy, 1)
    vx_l, vx_r = _faces(vx_h, vx_y, dy, 1)
    vy_l, vy_r = _faces(vy_h, vy_y, dy, 1)
    p_l, p_r = _faces(p_h, p_y, dy, 1)
    g_rho, g_my, g_mx, g_en = adirondax_flux(
        rho_l, vy_l, vx_l, p_l, rho_r, vy_r, vx_r, p_r, gamma
    )

    def update(q, f, g):
        ax, ay = dy * f, dx * g
        return q + dt * (-ax + jnp.roll(ax, 1, axis=0)) + dt * (-ay + jnp.roll(ay, 1, axis=1))

    mass = update(mass, fx[0], g_rho)
    momx = update(momx, fx[1], g_mx)
    momy = update(momy, fx[2], g_my)
    energy = update(energy, fx[3], g_en)

    rho = mass / vol
    vx = momx / rho / vol
    vy = momy / rho / vol
    return rho, vx, vy, (energy / vol - 0.5 * rho * (vx**2 + vy**2)) * (gamma - 1.0)


# ---------------------------------------------------------------------------
# The fused solver
# ---------------------------------------------------------------------------


@definition
def conserved(rho, vx, vy, p, gamma):
    """Density, momentum and energy, per unit volume."""
    return rho, rho * vx, rho * vy, p / (gamma - 1.0) + 0.5 * rho * (vx * vx + vy * vy)


@definition
def primitive(rho, mx, my, en, gamma):
    inv = 1.0 / rho
    vx, vy = mx * inv, my * inv
    return rho, vx, vy, (en - 0.5 * (mx * vx + my * vy)) * (gamma - 1.0)


@definition
def fused_flux(rho_l, u_l, v_l, p_l, rho_r, u_r, v_r, p_r, gamma):
    """The Rusanov flux with every product formed once."""
    inv = 1.0 / (gamma - 1.0)
    mu_l, mu_r, mv_l, mv_r = rho_l * u_l, rho_r * u_r, rho_l * v_l, rho_r * v_r
    en_l = p_l * inv + 0.5 * (mu_l * u_l + mv_l * v_l)
    en_r = p_r * inv + 0.5 * (mu_r * u_r + mv_r * v_r)
    c = jnp.maximum(
        jnp.sqrt(gamma * p_l / rho_l) + jnp.abs(u_l), jnp.sqrt(gamma * p_r / rho_r) + jnp.abs(u_r)
    )
    return (
        0.5 * (mu_l + mu_r - c * (rho_r - rho_l)),
        0.5 * (mu_l * u_l + p_l + mu_r * u_r + p_r - c * (mu_r - mu_l)),
        0.5 * (mu_l * v_l + mu_r * v_r - c * (mv_r - mv_l)),
        0.5 * ((en_l + p_l) * u_l + (en_r + p_r) * u_r - c * (en_r - en_l)),
    )


@definition
def advance(rho, mx, my, en, gamma, lx, ly):
    """One step on conserved variables with two ghost cells per side, which it uses up.

    ``lx = dt / dx`` and ``ly = dt / dy``. No cell width is left on its own.
    """
    w = store_once(primitive(rho, mx, my, en, gamma))
    r, u, v, p = (f[1:-1][:, 1:-1] for f in w)
    # half the change across the cell, in x and in y
    rx, ux, vx, px = (0.25 * (f[2:][:, 1:-1] - f[:-2][:, 1:-1]) for f in w)
    ry, uy, vy, py = (0.25 * (f[1:-1][:, 2:] - f[1:-1][:, :-2]) for f in w)
    inv = 1.0 / r
    r = r - (lx * (u * rx + r * ux) + ly * (v * ry + r * vy))
    p, u, v = (
        p - (lx * (gamma * p * ux + u * px) + ly * (gamma * p * vy + v * py)),
        u - (lx * (u * ux + inv * px) + ly * (v * uy)),
        v - (lx * (u * vx) + ly * (v * vy + inv * py)),
    )
    r, u, v, p, rx, ux, vx, px, ry, uy, vy, py = store_once(
        (r, u, v, p, rx, ux, vx, px, ry, uy, vy, py)
    )

    def below(f, d):
        return f[:-1][:, 1:-1] + d[:-1][:, 1:-1], f[1:][:, 1:-1] - d[1:][:, 1:-1]

    def beside(f, d):
        return f[1:-1][:, :-1] + d[1:-1][:, :-1], f[1:-1][:, 1:] - d[1:-1][:, 1:]

    (r_l, r_r), (u_l, u_r), (v_l, v_r), (p_l, p_r) = (
        below(r, rx), below(u, ux), below(v, vx), below(p, px)
    )
    f_rho, f_mx, f_my, f_en = fused_flux(r_l, u_l, v_l, p_l, r_r, u_r, v_r, p_r, gamma)
    (r_l, r_r), (u_l, u_r), (v_l, v_r), (p_l, p_r) = (
        beside(r, ry), beside(u, uy), beside(v, vy), beside(p, py)
    )
    g_rho, g_my, g_mx, g_en = fused_flux(r_l, v_l, u_l, p_l, r_r, v_r, u_r, p_r, gamma)
    f_rho, f_mx, f_my, f_en, g_rho, g_mx, g_my, g_en = store_once(
        (f_rho, f_mx, f_my, f_en, g_rho, g_mx, g_my, g_en)
    )

    def update(q, f, g):
        return q[2:-2][:, 2:-2] - (lx * (f[1:] - f[:-1]) + ly * (g[:, 1:] - g[:, :-1]))

    return update(rho, f_rho, g_rho), update(mx, f_mx, g_mx), update(my, f_my, g_my), update(
        en, f_en, g_en
    )


def with_ghosts(state, width):
    return tuple(nnp.pad(f, width, mode="wrap") for f in state)


@definition
def conserved_step(rho, mx, my, en, gamma, lx, ly):
    return advance(*with_ghosts((rho, mx, my, en), 2), gamma, lx, ly)


NUMBERS = {"gamma": (), "lx": (), "ly": ()}


@noether.prove(
    Equivalent(to=adirondax_step, total=True),
    shapes={**PRIMITIVE, "gamma": (), "dt": (), "dx": (), "dy": ()},
    assume=[lambda rho: gt(rho, 0.0), lambda gamma: gt(gamma, 1.0),
            lambda dx: gt(dx, 0.0), lambda dy: gt(dy, 0.0)],
)
def fused_step(rho, vx, vy, p, gamma, dt, dx, dy):
    state = conserved(rho, vx, vy, p, gamma)
    return primitive(*conserved_step(*state, gamma, dt / dx, dt / dy), gamma)


def _unchanged(rho, mx, my, en, gamma):
    return rho, mx, my, en


@noether.prove(
    Equivalent(to=_unchanged, total=True),
    shapes={**CONSERVED, "gamma": ()},
    assume=[lambda rho: gt(rho, 0.0), lambda gamma: gt(gamma, 1.0)],
)
def conserved_round_trip(rho, mx, my, en, gamma):
    return conserved(*primitive(rho, mx, my, en, gamma), gamma)


def _steps(k):
    def steps(rho, mx, my, en, gamma, lx, ly):
        state = rho, mx, my, en
        for _ in range(k):
            state = conserved_step(*state, gamma, lx, ly)
        return state

    steps.__name__ = f"separate_steps_{k}"
    return steps


def block(state, gamma, lx, ly, steps):
    """``steps`` steps on a state that carries ``2 * steps`` ghost cells per side."""
    for _ in range(steps):
        state = advance(*state, gamma, lx, ly)
    return state


@noether.prove(Equivalent(to=_steps(2), total=True), shapes={**CONSERVED, **NUMBERS})
def two_step_block(rho, mx, my, en, gamma, lx, ly):
    return block(with_ghosts((rho, mx, my, en), 4), gamma, lx, ly, 2)


@noether.prove(Equivalent(to=_steps(8), total=True), shapes={**CONSERVED, **NUMBERS})
def eight_step_block(rho, mx, my, en, gamma, lx, ly):
    return block(with_ghosts((rho, mx, my, en), 16), gamma, lx, ly, 8)


# ---------------------------------------------------------------------------
# Two that are not the same solver
# ---------------------------------------------------------------------------


@definition
def one_long_step(rho, mx, my, en, gamma, lx, ly):
    """One step of ``2 * dt`` in place of two of ``dt``."""
    return conserved_step(rho, mx, my, en, gamma, 2.0 * lx, 2.0 * ly)


@definition
def stale_ghosts(rho, mx, my, en, gamma, lx, ly):
    """Two steps on ghost cells copied once, but only as many as one step needs."""

    def refill(new, old):  # on a periodic grid the far ghost cells are the first cells, `2:4`
        rows = jnp.concatenate([old[:2][:, 2:-2], new, old[2:4][:, 2:-2]], axis=0)
        return jnp.concatenate([old[:, :2], rows, old[:, 2:4]], axis=1)

    padded = with_ghosts((rho, mx, my, en), 2)
    new = advance(*padded, gamma, lx, ly)
    return advance(*(refill(a, b) for a, b in zip(new, padded)), gamma, lx, ly)


# A claim that Lean fails to prove may still be true. These two are false, and by how much is a
# theorem. Take gas that moves along x at speed 1 without pressure, on a 2 x 2 grid whose density
# depends on x only. After two steps the long step has the density wrong by a multiple of the jump
# between neighbours, and stale ghosts have made mass out of nothing.

TWO_COLUMNS = {
    "shapes": {"rho": (2,), **NUMBERS},
    "assume": [lambda rho: gt(rho, 0.0), lambda lx: ge(lx, 0.0), lambda lx: le(lx, 1.0)],
}


def _density_error(candidate, rho, gamma, lx, ly):
    rho = jnp.broadcast_to(rho[:, None], (2, 2))
    state = rho, rho, 0.0 * rho, 0.5 * rho
    return candidate(*state, gamma, lx, ly)[0] - _steps(2)(*state, gamma, lx, ly)[0]


def jumps(rho, gamma, lx, ly):
    rho = jnp.broadcast_to(rho[:, None], (2, 2))
    return 2.0 * lx * lx * (jnp.roll(rho, 1, axis=0) - rho)


def mass_from_nothing(rho, gamma, lx, ly):
    return lx * lx * (3.0 - lx) * (rho[1] - rho[0])


@noether.prove(Equivalent(to=jumps, total=True), **TWO_COLUMNS)
def one_long_step_error(rho, gamma, lx, ly):
    return _density_error(one_long_step, rho, gamma, lx, ly)


@noether.prove(Equivalent(to=mass_from_nothing, total=True), **TWO_COLUMNS)
def stale_ghosts_error(rho, gamma, lx, ly):
    return jnp.sum(_density_error(stale_ghosts, rho, gamma, lx, ly))

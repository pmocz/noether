"""An HLLC Riemann solver holds a contact exactly; Lax-Friedrichs smears it.

The 1D Euler flux between a left and a right state, with Davis wave-speed estimates. Every claim
holds for every physical state (positive density and pressure, gamma above 1), through all four
branches of the solver's `jnp.where` chain:

- equal states give the physical flux (consistency);
- a density jump at rest at one pressure passes no mass and no energy, which is what the
  contact wave in HLLC is for. Local Lax-Friedrichs fails that claim, its control.
"""

import jax.numpy as jnp

import noether
from noether import Custom, and_, eq, gt

STATE = {k: () for k in ("rho_l", "u_l", "p_l", "rho_r", "u_r", "p_r", "gamma")}
PHYSICAL = [
    lambda rho_l: gt(rho_l, 0.0),
    lambda rho_r: gt(rho_r, 0.0),
    lambda p_l: gt(p_l, 0.0),
    lambda p_r: gt(p_r, 0.0),
    lambda gamma: gt(gamma, 1.0),
]


def _energy(rho, u, p, gamma):
    return p / (gamma - 1.0) + 0.5 * rho * u**2


def _flux(rho, u, p, en):
    return rho * u, rho * u**2 + p, (en + p) * u


def consistent(flux, rho_l, u_l, p_l, rho_r, u_r, p_r, gamma):
    mass, mom, energy = flux(rho_l, u_l, p_l, rho_l, u_l, p_l, gamma)
    f = _flux(rho_l, u_l, p_l, _energy(rho_l, u_l, p_l, gamma))
    return and_(eq(mass, f[0]), eq(mom, f[1]), eq(energy, f[2]))


def holds_contact(flux, rho_l, u_l, p_l, rho_r, u_r, p_r, gamma):
    mass, mom, energy = flux(rho_l, 0.0, p_l, rho_r, 0.0, p_l, gamma)
    return and_(eq(mass, 0.0), eq(mom, p_l), eq(energy, 0.0))


@noether.prove(
    Custom(build=consistent, name="is_consistent"),
    Custom(build=holds_contact, name="holds_contact"),
    shapes=STATE,
    assume=PHYSICAL,
)
def hllc(rho_l, u_l, p_l, rho_r, u_r, p_r, gamma):
    en_l, en_r = _energy(rho_l, u_l, p_l, gamma), _energy(rho_r, u_r, p_r, gamma)
    a_l = jnp.sqrt(gamma * p_l / rho_l)
    a_r = jnp.sqrt(gamma * p_r / rho_r)
    s_l = jnp.minimum(u_l - a_l, u_r - a_r)
    s_r = jnp.maximum(u_l + a_l, u_r + a_r)
    d_l, d_r = rho_l * (s_l - u_l), rho_r * (s_r - u_r)
    s_star = (p_r - p_l + d_l * u_l - d_r * u_r) / (d_l - d_r)

    def star(rho, u, p, en, s, d):
        r = rho * (s - u) / (s - s_star)
        e = r * (en / rho + (s_star - u) * (s_star + p / d))
        return tuple(f + s * (us - uk) for f, us, uk in
                     zip(_flux(rho, u, p, en), (r, r * s_star, e), (rho, rho * u, en)))

    f_l, f_r = _flux(rho_l, u_l, p_l, en_l), _flux(rho_r, u_r, p_r, en_r)
    fs_l = star(rho_l, u_l, p_l, en_l, s_l, d_l)
    fs_r = star(rho_r, u_r, p_r, en_r, s_r, d_r)
    return tuple(
        jnp.where(s_l >= 0.0, a, jnp.where(s_star >= 0.0, b, jnp.where(s_r >= 0.0, c, d)))
        for a, b, c, d in zip(f_l, fs_l, fs_r, f_r)
    )


@noether.prove(
    Custom(build=consistent, name="is_consistent"),
    Custom(build=holds_contact, name="holds_contact"),
    shapes=STATE,
    assume=PHYSICAL,
    expect_fail=["llf_holds_contact"],
)
def llf(rho_l, u_l, p_l, rho_r, u_r, p_r, gamma):
    en_l, en_r = _energy(rho_l, u_l, p_l, gamma), _energy(rho_r, u_r, p_r, gamma)
    c = jnp.maximum(jnp.sqrt(gamma * p_l / rho_l) + jnp.abs(u_l),
                    jnp.sqrt(gamma * p_r / rho_r) + jnp.abs(u_r))
    f_l, f_r = _flux(rho_l, u_l, p_l, en_l), _flux(rho_r, u_r, p_r, en_r)
    return tuple(0.5 * (a + b) - 0.5 * c * (ub - ua) for a, b, ua, ub in
                 zip(f_l, f_r, (rho_l, rho_l * u_l, en_l), (rho_r, rho_r * u_r, en_r)))

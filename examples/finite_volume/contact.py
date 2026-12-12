"""A moving contact: density varies, velocity and pressure are uniform.

Any Riemann solver that resolves a contact returns, at such a face, the mass flux m and with it
the momentum flux u m + P and the energy flux u^2 m / 2 + gamma P u / (gamma - 1). A
conservative update with those fluxes moves the density and leaves u and P exactly as they were,
in every cell of every grid: no pressure wave starts at the interface.

The theorem quantifies over the mass fluxes, so it holds whatever the solver's upwinding. Drop
the kinetic energy the mass carries and the pressure changes wherever the density does.
"""

import jax.numpy as jnp

import noether
from noether import Custom, and_, eq, gt

CELLS = ("n",)
SHAPES = {"rho": CELLS, "mass": CELLS, "u": (), "P": (), "gamma": (), "dx": (), "dt": ()}
PHYSICAL = [lambda rho: gt(rho, 0.0), lambda P: gt(P, 0.0), lambda gamma: gt(gamma, 1.0),
            lambda dx: gt(dx, 0.0), lambda dt: gt(dt, 0.0)]


def contact_flux(mass, u, P, gamma):
    return mass, u * mass + P, 0.5 * u**2 * mass + gamma / (gamma - 1.0) * P * u


def without_kinetic_energy(mass, u, P, gamma):
    return mass, u * mass + P, gamma / (gamma - 1.0) * P * u


def step(rho, mass, u, P, gamma, dx, dt, flux):
    """Conserved variables in, one conservative update, primitive variables out."""
    U = (rho, rho * u, P / (gamma - 1.0) + 0.5 * rho * u**2)
    U = [q - dt / dx * (f - jnp.roll(f, 1)) for q, f in zip(U, flux(mass, u, P, gamma))]
    rho1 = U[0]
    u1 = U[1] / rho1
    return u1, (gamma - 1.0) * (U[2] - 0.5 * rho1 * u1**2)


def keeps_u_and_p(f, rho, mass, u, P, gamma, dx, dt):
    u1, P1 = f(rho, mass, u, P, gamma, dx, dt)
    one = jnp.ones_like(rho)
    return and_(eq(u1, u * one), eq(P1, P * one))


KEEPS = Custom(build=keeps_u_and_p, name="keeps_u_and_p")


@noether.prove(KEEPS, shapes=SHAPES, assume=PHYSICAL)
def contact_update(rho, mass, u, P, gamma, dx, dt):
    return step(rho, mass, u, P, gamma, dx, dt, contact_flux)


@noether.prove(KEEPS, shapes=SHAPES, assume=PHYSICAL,
               expect_fail=["contact_update_no_ke_keeps_u_and_p"])
def contact_update_no_ke(rho, mass, u, P, gamma, dx, dt):
    return step(rho, mass, u, P, gamma, dx, dt, without_kinetic_energy)

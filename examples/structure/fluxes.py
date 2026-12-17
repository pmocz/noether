"""A numerical flux agrees with the physical one, and a balanced source keeps a fluid at rest.

``ConsistentFlux``: the Rusanov flux for Burgers' equation, given the same state on both sides,
is the physical flux ``u^2/2``. A flux that averages without the half is not.

``FixedPoint``: a momentum update whose gravity source is discretised the way its pressure
gradient is keeps a hydrostatic column at rest, ``(p_r - p_l)/dx = -g (rho_l + rho_r)/2``.
Taking the density from one side only breaks the balance, and the claim fails. The balance is
stated solved for ``p_r``, so the proof can substitute it.
"""

import jax.numpy as jnp

import noether
from noether import ConsistentFlux, FixedPoint, eq


def burgers(u):
    return 0.5 * u**2


@noether.prove(
    ConsistentFlux(physical=burgers, left=("u_l",), right=("u_r",)),
    shapes={"u_l": (), "u_r": ()},
)
def rusanov(u_l, u_r):
    speed = jnp.maximum(jnp.abs(u_l), jnp.abs(u_r))
    return 0.5 * (burgers(u_l) + burgers(u_r)) - 0.5 * speed * (u_r - u_l)


@noether.prove(
    ConsistentFlux(physical=burgers, left=("u_l",), right=("u_r",)),
    shapes={"u_l": (), "u_r": ()},
    expect_fail=["rusanov_no_half_consistent"],
)
def rusanov_no_half(u_l, u_r):
    speed = jnp.maximum(jnp.abs(u_l), jnp.abs(u_r))
    return burgers(u_l) + burgers(u_r) - 0.5 * speed * (u_r - u_l)


HYDROSTATIC = [lambda p_l, p_r, rho_l, rho_r, g, dx: eq(p_r, p_l - g * dx * (rho_l + rho_r) / 2)]
SHAPES = {k: () for k in ("m", "p_l", "p_r", "rho_l", "rho_r", "g", "dx", "dt")}


@noether.prove(
    FixedPoint(of="m", when=HYDROSTATIC, name="hydrostatic"),
    shapes=SHAPES,
    assume=[lambda dx: noether.gt(dx, 0.0)],
)
def balanced_momentum(m, p_l, p_r, rho_l, rho_r, g, dx, dt):
    """The momentum at a face, updated by its pressure gradient and gravity."""
    return m - dt * ((p_r - p_l) / dx + g * (rho_l + rho_r) / 2)


@noether.prove(
    FixedPoint(of="m", when=HYDROSTATIC, name="hydrostatic"),
    shapes=SHAPES,
    assume=[lambda dx: noether.gt(dx, 0.0)],
    expect_fail=["one_sided_momentum_keeps_hydrostatic"],
)
def one_sided_momentum(m, p_l, p_r, rho_l, rho_r, g, dx, dt):
    """The same update with the gravity source's density from the left cell only."""
    return m - dt * ((p_r - p_l) / dx + g * rho_l)

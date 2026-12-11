"""An ideal gas from its specific Helmholtz free energy, checked as derivatives.

f(rho, T) = c_v T (1 - ln T) + R T ln rho gives s = c_v ln T - R ln rho, p = rho R T and
e = c_v T. A consistent equation of state has s = -∂f/∂T, p = rho^2 ∂f/∂rho and c_v = ∂e/∂T, and
`has_deriv` states each as a `HasDerivAt` theorem over the reals, proved by `noether_deriv`.
"""

import jax.numpy as jnp

import noether
from noether import Custom, ThermoConsistent, gt, has_deriv

SHAPES = {"rho": (), "t": (), "cv": (), "r": ()}


def positive_state(rho, t, cv, r):
    return [gt(rho, 0.0), gt(t, 0.0), gt(cv, 0.0), gt(r, 0.0)]


def entropy(f, rho, t, cv, r):
    free, s, _, _ = f(rho, t, cv, r)
    return positive_state(rho, t, cv, r), has_deriv(free, "t", -s)


def pressure(f, rho, t, cv, r):
    free, _, p, _ = f(rho, t, cv, r)
    return positive_state(rho, t, cv, r), has_deriv(free, "rho", p / rho**2)


def capacity(f, rho, t, cv, r):
    _, _, _, e = f(rho, t, cv, r)
    return positive_state(rho, t, cv, r), has_deriv(e, "t", cv)


@noether.prove(
    Custom(build=entropy, name="entropy_is_minus_df_dt"),
    Custom(build=pressure, name="pressure_is_rho2_df_drho"),
    Custom(build=capacity, name="cv_is_de_dt"),
    shapes=SHAPES,
)
def ideal_gas(rho, t, cv, r):
    free = cv * t * (1.0 - jnp.log(t)) + r * t * jnp.log(rho)
    s = cv * jnp.log(t) - r * jnp.log(rho)
    return free, s, rho * r * t, free + t * s


@noether.prove(
    Custom(build=entropy, name="entropy_is_minus_df_dt"),
    shapes=SHAPES,
    expect_fail=["entropy_is_minus_df_dt"],
)
def ideal_gas_wrong_sign(rho, t, cv, r):
    """The entropy's density term has the wrong sign: must fail."""
    free = cv * t * (1.0 - jnp.log(t)) + r * t * jnp.log(rho)
    s = cv * jnp.log(t) + r * jnp.log(rho)
    return free, s, rho * r * t, free + t * s


# The same gas by its volumetric fields, checked with ThermoConsistent: c = ∂e/∂T, the energy
# equation rho^2 ∂(e/rho)/∂rho = p - T ∂p/∂T and the adiabatic c_s^2 = gamma p / rho.
VOLUMETRIC = ThermoConsistent(
    energy=lambda out: out[0],
    pressure=lambda out: out[1],
    capacity=lambda out: out[2],
    sound_speed_sq=lambda out: out[3],
)
STATE = [lambda rho: gt(rho, 0.0), lambda t: gt(t, 0.0), lambda cv: gt(cv, 0.0),
         lambda r: gt(r, 0.0)]


@noether.prove(VOLUMETRIC, shapes=SHAPES, assume=STATE)
def ideal_gas_fields(rho, t, cv, r):
    gamma = (cv + r) / cv
    return rho * cv * t, rho * r * t, rho * cv * jnp.ones_like(t), gamma * r * t


@noether.prove(
    VOLUMETRIC,
    shapes=SHAPES,
    assume=STATE,
    expect_fail=["quartic_fields_energy_equation", "quartic_fields_sound_speed"],
)
def quartic_fields(rho, t, cv, r):
    """e = cv T^4 at any density with p = (gamma - 1) e at gamma = 5/3: the energy equation and
    c_s^2 need gamma = 4/3, so those two must fail."""
    e = cv * t**4 * jnp.ones_like(rho)
    p = (2.0 / 3.0) * e
    return e, p, 4.0 * cv * t**3 * jnp.ones_like(rho), (5.0 / 3.0) * p / rho

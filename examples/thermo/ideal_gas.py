"""An ideal gas from its specific Helmholtz free energy, checked as derivatives.

f(rho, T) = c_v T (1 - ln T) + R T ln rho gives s = c_v ln T - R ln rho, p = rho R T and
e = c_v T. A consistent equation of state has s = -∂f/∂T, p = rho^2 ∂f/∂rho and c_v = ∂e/∂T, and
`has_deriv` states each as a `HasDerivAt` theorem over the reals, proved by `noether_deriv`.
"""

import jax.numpy as jnp

import noether
from noether import Custom, gt, has_deriv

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


@noether.prove(Custom(build=entropy, name="entropy_is_minus_df_dt"), shapes=SHAPES)
def ideal_gas_wrong_sign(rho, t, cv, r):
    """The entropy's density term has the wrong sign: must fail."""
    free = cv * t * (1.0 - jnp.log(t)) + r * t * jnp.log(rho)
    s = cv * jnp.log(t) + r * jnp.log(rho)
    return free, s, rho * r * t, free + t * s

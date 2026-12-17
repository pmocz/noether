"""Hand-written derivatives that are the true derivatives of what they differentiate.

A solver often codes a flux Jacobian or a stiffness by hand rather than differentiating: the
wave speed of Burgers' flux ``u²/2`` is ``u``, and the stiffness ``dp/dρ`` of a polytrope
``p = K ρ³`` is ``3 K ρ²``. ``CorrectDerivative`` proves each is ``HasDerivAt`` of its primal.
A stiffness that drops the exponent's factor is wrong, and the claim fails. The slope of
softplus ``log(1 + eˣ)`` is the logistic sigmoid.
"""

import jax
import jax.numpy as jnp

import noether
from noether import CorrectDerivative


def burgers_flux(u):
    return 0.5 * u**2


def polytrope(rho, K):
    return K * rho**3


def softplus(x):
    return jnp.log(1.0 + jnp.exp(x))


@noether.prove(CorrectDerivative(of=burgers_flux, wrt="u"), shapes={"u": ()})
def burgers_speed(u):
    return u


@noether.prove(CorrectDerivative(of=polytrope, wrt="rho"), shapes={"rho": (), "K": ()})
def polytrope_stiffness(rho, K):
    return 3.0 * K * rho**2


@noether.prove(
    CorrectDerivative(of=polytrope, wrt="rho"),
    shapes={"rho": (), "K": ()},
    expect_fail=["polytrope_stiffness_slip_derivative_of_polytrope_rho"],
)
def polytrope_stiffness_slip(rho, K):
    return K * rho**2


@noether.prove(CorrectDerivative(of=softplus, wrt="x"), shapes={"x": ()})
def softplus_slope(x):
    return jax.nn.sigmoid(x)

"""Hand-written derivatives that are the true derivatives of what they differentiate.

A solver often codes a flux Jacobian or a stiffness by hand rather than differentiating: the
wave speed of Burgers' flux ``u²/2`` is ``u``, and the stiffness ``dp/dρ`` of a polytrope
``p = K ρ³`` is ``3 K ρ²``. ``CorrectDerivative`` proves each is ``HasDerivAt`` of its primal.
A stiffness that drops the exponent's factor is wrong, and the claim fails. The slope of
softplus ``log(1 + eˣ)`` is the logistic sigmoid.

Fitting codes differentiate a model in its parameters by hand as well. Here are a sine wave in its
wavenumber and phase, a power law in its exponent, and a Moffat profile in its centre. The
wavenumber derivative that forgets the chain rule's ``x`` fails.
"""

import jax
import jax.numpy as jnp

import noether
from noether import CorrectDerivative, gt, ne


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


def wave(x, a, k, phase):
    return a * jnp.sin(k * x + phase)


def power_law(x, a, x0, alpha):
    return a * (x / x0) ** (-alpha)


def moffat(x, a, x0, gamma, alpha):
    return a * (1.0 + ((x - x0) / gamma) ** 2) ** (-alpha)


WAVE = {"x": (), "a": (), "k": (), "phase": ()}


@noether.prove(CorrectDerivative(of=wave, wrt="k"), shapes=WAVE)
def wave_in_wavenumber(x, a, k, phase):
    return a * x * jnp.cos(phase + k * x)


@noether.prove(
    CorrectDerivative(of=wave, wrt="k"),
    shapes=WAVE,
    expect_fail=["wave_in_wavenumber_slip_derivative_of_wave_k"],
)
def wave_in_wavenumber_slip(x, a, k, phase):
    return a * jnp.cos(k * x + phase)


@noether.prove(CorrectDerivative(of=wave_in_wavenumber, wrt="phase"), shapes=WAVE)
def wave_in_wavenumber_and_phase(x, a, k, phase):
    return -a * x * jnp.sin(k * x + phase)


@noether.prove(
    CorrectDerivative(of=power_law, wrt="alpha"),
    shapes={"x": (), "a": (), "x0": (), "alpha": ()},
    assume=[lambda x: gt(x, 0.0), lambda x0: gt(x0, 0.0)],
)
def power_law_in_exponent(x, a, x0, alpha):
    return -a * (x / x0) ** (-alpha) * jnp.log(x / x0)


@noether.prove(
    CorrectDerivative(of=moffat, wrt="x0"),
    shapes={"x": (), "a": (), "x0": (), "gamma": (), "alpha": ()},
    assume=[lambda gamma: ne(gamma, 0.0)],
)
def moffat_in_centre(x, a, x0, gamma, alpha):
    fac = 1.0 + (x - x0) ** 2 / gamma**2
    return 2.0 * a * alpha * (x - x0) * fac ** (-alpha) / (fac * gamma**2)

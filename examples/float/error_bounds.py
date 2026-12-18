"""Error bounds in floats: how far a kernel's float result can be from its exact one.

`ErrorBound()` proves, for every binary format (binary32, binary64, bfloat16, ...), every grid
size and every input, that each entry of the kernel's float result is within a radius of the
exact real-number result:

    |k_fl(x)[i] - k(x)[i]| <= k_fl_err(x)[i]

Noether computes the radius from the kernel. It runs the float computation again, following
each inexact value with a radius: each rounding adds `u |y| + eta` at its exact result `y`,
and the errors already in the operands are carried through each operation. The bound can be
evaluated at actual inputs with `noether.error_bound`:

    >>> import numpy as np, noether
    >>> u = np.random.rand(64).astype(np.float32)
    >>> value, radius = noether.error_bound(advect_step)(u, np.float32(0.4))

    $ noether check examples/float/error_bounds.py

Not modelled, as for every float claim: overflow, fused multiply-adds, flush-to-zero.
"""

import jax.numpy as jnp

from noether import ErrorBound, prove


@prove(ErrorBound(), shapes={"u": "n", "c": ()})
def advect_step(u, c):
    """One upwind step of ``u_t + c u_x = 0`` on a periodic grid."""
    flux = c * u
    return u - (flux - jnp.roll(flux, 1))


@prove(ErrorBound(), shapes={"u": "n", "c": ()})
def saturate(u, c):
    """``u / (c + u^2)``: the denominator is computed, so the theorem asks it to stay clear of
    zero (``saturate_fl_safe``)."""
    return u / (c + u * u)


@prove(ErrorBound(), shapes={"rho": "n", "mom": "n", "E": "n", "gamma": ()})
def gas_wave_speed(rho, mom, E, gamma):
    """Velocity, pressure and sound speed of an ideal gas, from conserved variables. Every
    division is by the input density, which both runs read alike, so no hypothesis."""
    v = mom / rho
    P = (gamma - 1.0) * (E - 0.5 * rho * v * v)
    return jnp.abs(v) + jnp.sqrt(gamma * P / rho)


@prove(ErrorBound(), shapes={"uL": "n", "uR": "n", "v": "n"})
def upwind_flux(uL, uR, v):
    """The upwind state: which side is upwind is decided on the input velocity, so both runs
    agree on it."""
    return jnp.where(v > 0, v * uL, v * uR)


@prove(ErrorBound(), shapes={"u": "n"})
def minmod_slope(u):
    """A minmod limited slope, where the sign test is on computed differences: the runs may
    disagree on it, and the radius pays for that."""
    dl = u - jnp.roll(u, 1)
    dr = jnp.roll(u, -1) - u
    return jnp.where(dl * dr > 0, jnp.sign(dl) * jnp.minimum(jnp.abs(dl), jnp.abs(dr)), 0.0)

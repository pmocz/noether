"""Positivity through exponentials, quotients and square roots.

``noether_nonneg`` decomposes a sign goal through ``+``, a scalar weight times a tensor,
``roll``, ``min``, ``max`` and ``pow``. These kernels need more. The exact solution of a decay
source multiplies by an exponential, a face diffusivity is a harmonic mean, and a sound speed is
a square root of a quotient. ``noether_step`` proves each by walking the kernel's operations in
order and applying one specification lemma per primitive, from
``lean/Noether/Lemmas/Step.lean``.

Forward Euler on the same decay source keeps the density positive only while ``k * dt < 1``.
Without that assumption the claim is false, and the proof must fail.
"""

import jax.numpy as jnp

import noether
from noether import Preserves


@noether.prove(
    Preserves("positive", of="rho"),
    shapes={"rho": "n", "k": (), "dt": ()},
)
def decay(rho, k, dt):
    """Exact integration of d(rho)/dt = -k rho over one step: positive for every k and dt."""
    return rho * jnp.exp(-k * dt)


@noether.prove(
    Preserves("positive", of="rho"),
    shapes={"rho": "n", "k": (), "dt": ()},
    expect_fail=["preserves positive(rho)"],
)
def decay_euler(rho, k, dt):
    """Forward Euler on the same source: negative once k * dt > 1."""
    return rho - k * dt * rho


@noether.prove(
    Preserves("positive", of="a"),
    shapes={"a": "n"},
)
def harmonic_face(a):
    """Diffusivity at the face between cells i - 1 and i: the harmonic mean of the two."""
    b = jnp.roll(a, 1)
    return 2 * a * b / (a + b)


@noether.prove(
    Preserves("positive", of="p"),
    shapes={"p": "n", "rho": "n", "gamma": ()},
    assume=[
        lambda gamma: noether.gt(gamma, 0.0),
        lambda rho: noether.gt(rho, 0.0),
    ],
)
def sound_speed(p, rho, gamma):
    """An ideal gas's sound speed, positive wherever the pressure and the density are."""
    return jnp.sqrt(gamma * p / rho)

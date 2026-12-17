"""Operators that are self-adjoint, dissipative, or a summation-by-parts pair.

On a periodic grid the centred second difference is self-adjoint, ``⟨L u, v⟩ = ⟨u, L v⟩``, and
dissipative, ``⟨u, L u⟩ ≤ 0``: the semi-discrete heat equation loses energy ``Σ u²``. With the
sign flipped it gains energy, and the claim fails. A one-sided difference is not self-adjoint.

A forward and a backward difference are a summation-by-parts pair, ``⟨D⁺ u, v⟩ = -⟨u, D⁻ v⟩``,
the discrete ``∫ u' v = -∫ u v'``. A forward difference is not its own adjoint in this sense,
and the centred difference is: it is skew, so ``⟨u, D⁰ u⟩ = 0`` and it is dissipative too.
"""

import jax.numpy as jnp

import noether
from noether import Dissipative, SelfAdjoint, SummationByParts, gt

DX = [lambda dx: gt(dx, 0.0)]


@noether.prove(SelfAdjoint(of="u"), Dissipative(of="u"), shapes={"u": "n", "dx": ()}, assume=DX)
def laplacian(u, dx):
    return (jnp.roll(u, -1) - 2.0 * u + jnp.roll(u, 1)) / dx**2


@noether.prove(
    Dissipative(of="u"),
    shapes={"u": "n", "dx": ()},
    assume=DX,
    expect_fail=["anti_laplacian_dissipative_u"],
)
def anti_laplacian(u, dx):
    return (2.0 * u - jnp.roll(u, -1) - jnp.roll(u, 1)) / dx**2


def backward(v, dx):
    return (v - jnp.roll(v, 1)) / dx


@noether.prove(
    SummationByParts(of="u", adjoint=backward),
    SelfAdjoint(of="u"),
    shapes={"u": "n", "dx": ()},
    assume=DX,
    expect_fail=["forward_self_adjoint_u"],
)
def forward(u, dx):
    return (jnp.roll(u, -1) - u) / dx


@noether.prove(
    SummationByParts(of="u", adjoint=lambda v, dx: (jnp.roll(v, -1) - v) / dx),
    shapes={"u": "n", "dx": ()},
    assume=DX,
    expect_fail=["forward_twice_summation_by_parts_u"],
)
def forward_twice(u, dx):
    return (jnp.roll(u, -1) - u) / dx


@noether.prove(
    SummationByParts(of="u", adjoint=lambda v, dx: (jnp.roll(v, -1) - jnp.roll(v, 1)) / (2.0 * dx)),
    Dissipative(of="u"),
    shapes={"u": "n", "dx": ()},
    assume=DX,
)
def centred_difference_op(u, dx):
    return (jnp.roll(u, -1) - jnp.roll(u, 1)) / (2.0 * dx)

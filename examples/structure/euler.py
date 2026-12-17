"""The Euler equations' flux scales with the state, and energy and pressure convert both ways.

The flux of the 1-D Euler equations is homogeneous of degree 1 in the conserved state
``(rho, m, E)``: scale the state by any ``lam > 0`` and the flux scales by ``lam``. Flux-vector
splitting (Steger-Warming) rests on this, through Euler's theorem ``F(U) = A(U) U``. Claimed
at degree 2 it fails.

Total energy from pressure and pressure from total energy are inverses for every ``gamma`` other
than 1. Drop the kinetic term's half from one of them and they stop being inverses.
"""

import noether
from noether import Homogeneous, RoundTrip, gt


def pressure_of(rho, m, en, gamma):
    return (gamma - 1.0) * (en - 0.5 * m**2 / rho)


@noether.prove(
    Homogeneous(degree=1, in_=("rho", "m", "en"), scale="positive"),
    Homogeneous(degree=2, in_=("rho", "m", "en"), scale="positive"),
    shapes={"rho": (), "m": (), "en": (), "gamma": ()},
    assume=[lambda rho: gt(rho, 0.0)],
    expect_fail=["euler_flux_homogeneous2_rho_m_en"],
)
def euler_flux(rho, m, en, gamma):
    """Mass, momentum and energy flux of the conserved state (rho, m, E)."""
    p = pressure_of(rho, m, en, gamma)
    return m, m**2 / rho + p, (en + p) * m / rho


def pressure(en, rho, v, gamma):
    return (gamma - 1.0) * (en - 0.5 * rho * v**2)


def pressure_without_half(en, rho, v, gamma):
    return (gamma - 1.0) * (en - rho * v**2)


@noether.prove(
    RoundTrip(inverse=pressure, of="p"),
    shapes={"rho": (), "v": (), "p": (), "gamma": ()},
    assume=[lambda gamma: gt(gamma, 1.0)],
)
def total_energy(rho, v, p, gamma):
    """Total energy per unit volume from the primitive variables."""
    return p / (gamma - 1.0) + 0.5 * rho * v**2


@noether.prove(
    RoundTrip(inverse=pressure_without_half, of="p"),
    shapes={"rho": (), "v": (), "p": (), "gamma": ()},
    assume=[lambda gamma: gt(gamma, 1.0)],
    expect_fail=["total_energy_again_round_trip_p"],
)
def total_energy_again(rho, v, p, gamma):
    """The same conversion, checked against an inverse that drops the half."""
    return p / (gamma - 1.0) + 0.5 * rho * v**2

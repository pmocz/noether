r"""A PINN for the Grad–Shafranov operator, with a certified error bound.

A 2→8→1 ``ReLU³`` network (weights multiples of 1/1024, measured error about 1.6e-4, or 0.08%
of the peak) solves a linear test problem built on the Grad–Shafranov operator, on
``(R, Z) ∈ [1, 2] × [-1/2, 1/2]``:

    -R ∂_RR Ψ + ∂_R Ψ - R ∂_ZZ Ψ = R · S(R, Z),    Ψ|_{∂Ω} = 0,

    S(R, Z) = 16 (R - 1)(2 - R)(1/4 - Z²)(R² + 1 + 2(1/4 - Z²)).

The source is fixed and manufactured, so this is not a tokamak equilibrium, whose right-hand
side depends on Ψ. See ``GRAD_SHAFRANOV_PINN.md``.

The result, in ``Noether.Library.GradShafranov``: Lean bounds the residual by ``R / 30`` on a
1,152-cell affine-arithmetic grid, proves a maximum principle for the operator, and concludes
``|Ψ_θ - Ψ_true| ≤ (1/60)(1/4 - Z²) ≤ 1/240`` for every exact solution
(``gsPinn_true_solution_error_bound``). The grid checks use ``native_decide``.

The kernels below state, about the JAX code:
1. ``Ψ_θ = 0`` on the four walls and ``Ψ_θ(R, -Z) = Ψ_θ(R, Z)``, both by construction.
2. ``0 ≤ Ψ_θ ≤ 1/4`` on the box, and the network's own outboard–inboard gap.
3. The residual bound above.
4. Negative control: a network missing the ``(2 - R)`` factor fails ``bc_R2``.
"""

import jax.numpy as jnp

import noether
from noether import Custom

# Exact dyadic-rational trained weights (k / 1024), identical to Noether.Library.GradShafranov.
_SCALE = 1024.0
WR = tuple(k / _SCALE for k in (284, -520, -203, 179, 1540, 1554, -252, -738))
WZ = tuple(k / _SCALE for k in (133, -79, -918, -164, -137, -97, -35, -730))
B1 = tuple(k / _SCALE for k in (1913, 1618, -151, 1385, 401, -215, -112, -201))
W2 = tuple(k / _SCALE for k in (-309, -608, -532, 711, -490, -635, 66, 159))
B2 = 5868 / _SCALE


def _core(sr, sz):
    out = B2
    for wr, wz, b1, w2 in zip(WR, WZ, B1, W2):
        r = jnp.maximum(wr * sr + wz * sz + b1, 0.0)
        out = out + w2 * (r**3)
    return out


def _core_dsr(sr, sz):
    out = 0.0
    for wr, wz, b1, w2 in zip(WR, WZ, B1, W2):
        r = jnp.maximum(wr * sr + wz * sz + b1, 0.0)
        out = out + 3.0 * (w2 * (wr * (r**2)))
    return out


def _core_dsz(sr, sz):
    out = 0.0
    for wr, wz, b1, w2 in zip(WR, WZ, B1, W2):
        r = jnp.maximum(wr * sr + wz * sz + b1, 0.0)
        out = out + 3.0 * (w2 * (wz * (r**2)))
    return out


def _core_dsrr(sr, sz):
    out = 0.0
    for wr, wz, b1, w2 in zip(WR, WZ, B1, W2):
        r = jnp.maximum(wr * sr + wz * sz + b1, 0.0)
        out = out + 6.0 * (w2 * (wr * (wr * r)))
    return out


def _core_dszz(sr, sz):
    out = 0.0
    for wr, wz, b1, w2 in zip(WR, WZ, B1, W2):
        r = jnp.maximum(wr * sr + wz * sz + b1, 0.0)
        out = out + 6.0 * (w2 * (wz * (wz * r)))
    return out


# ---------------------------------------------------------------------------
# 1. Exact 4-wall BCs, up-down symmetry, flux bounds, & outward Shafranov shift
# ---------------------------------------------------------------------------


@noether.prove(
    Custom(name="bc_R1", build=lambda fn, R, Z: ([], noether.eq(fn(1.0, Z), 0.0))),
    Custom(name="bc_R2", build=lambda fn, R, Z: ([], noether.eq(fn(2.0, Z), 0.0))),
    Custom(name="bc_Zlo", build=lambda fn, R, Z: ([], noether.eq(fn(R, -0.5), 0.0))),
    Custom(name="bc_Zhi", build=lambda fn, R, Z: ([], noether.eq(fn(R, 0.5), 0.0))),
    Custom(name="symm_Z", build=lambda fn, R, Z: ([], noether.eq(fn(R, -Z), fn(R, Z)))),
    Custom(name="nonnegative", build=lambda fn, R, Z: ([], noether.ge(fn(R, Z), 0.0))),
    Custom(name="upper_bound", build=lambda fn, R, Z: ([], noether.le(fn(R, Z), noether.exact(1, 4)))),
    Custom(
        name="shafranov_shift",
        build=lambda fn, R, Z: ([], noether.gt(fn(1.625, 0.0), fn(1.375, 0.0))),
    ),
    shapes={"R": (), "Z": ()},
    assume=[
        lambda R: noether.ge(R, 1.0),
        lambda R: noether.le(R, 2.0),
        lambda Z: noether.ge(Z, -0.5),
        lambda Z: noether.le(Z, 0.5),
    ],
)
def grad_shafranov_pinn(R, Z):
    """Trained 2→8→1 ReLU³ PINN for the 2D toroidal Grad–Shafranov PDE."""
    sr = R - 1.5
    sz = 4.0 * (Z**2)
    return ((R - 1.0) * (2.0 - R)) * (0.25 - Z**2) * _core(sr, sz)


# ---------------------------------------------------------------------------
# 2. Certified Global 2D Grad–Shafranov Residual Bound (=> |Ψ_θ - Ψ_true| ≤ 1/240)
# ---------------------------------------------------------------------------


@noether.prove(
    Custom(
        name="pde_residual_bound",
        build=lambda fn, R, Z: ([], noether.le(30.0 * jnp.abs(fn(R, Z)), R)),
    ),
    shapes={"R": (), "Z": ()},
    assume=[
        lambda R: noether.ge(R, 1.0),
        lambda R: noether.le(R, 2.0),
        lambda Z: noether.ge(Z, -0.5),
        lambda Z: noether.le(Z, 0.5),
    ],
)
def grad_shafranov_pinn_residual(R, Z):
    """Exact R-weighted toroidal Grad–Shafranov residual ``-R Ψ_RR + Ψ_R - R Ψ_ZZ - R S``."""
    sr = R - 1.5
    sz = 4.0 * (Z**2)
    pr = (R - 1.0) * (2.0 - R)
    pz = 0.25 - Z**2
    dpr = 3.0 - 2.0 * R
    N = _core(sr, sz)
    Nsr = _core_dsr(sr, sz)
    Nsz = _core_dsz(sr, sz)
    Nsrr = _core_dsrr(sr, sz)
    Nszz = _core_dszz(sr, sz)
    Psi_R = pz * (dpr * N + pr * Nsr)
    Psi_RR = pz * (-2.0 * N + 2.0 * dpr * Nsr + pr * Nsrr)
    Psi_ZZ = pr * (-2.0 * N - 8.0 * sz * Nsz + pz * (8.0 * Nsz + 16.0 * sz * Nszz))
    S = 16.0 * pr * pz * (R**2 + 1.0 + 2.0 * pz)
    return -R * Psi_RR + Psi_R - R * Psi_ZZ - R * S


# ---------------------------------------------------------------------------
# 3. Negative Control: broken outboard-wall BC must fail
# ---------------------------------------------------------------------------


@noether.prove(
    Custom(name="bc_R2", build=lambda fn, R, Z: ([], noether.eq(fn(2.0, Z), 0.0))),
    shapes={"R": (), "Z": ()},
    assume=[
        lambda R: noether.ge(R, 1.0),
        lambda R: noether.le(R, 2.0),
        lambda Z: noether.ge(Z, -0.5),
        lambda Z: noether.le(Z, 0.5),
    ],
    expect_fail=["bc_R2"],
)
def broken_grad_shafranov_pinn(R, Z):
    """Negative control: missing (2 - R) factor breaks conducting wall Ψ(2, Z) = 0."""
    sr = R - 1.5
    sz = 4.0 * (Z**2)
    return (R - 1.0) * (0.25 - Z**2) * _core(sr, sz)

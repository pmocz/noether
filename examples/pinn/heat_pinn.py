"""Certified Physics-Informed Neural Network (PINN) for the 1D Heat Equation.

Trains and formally verifies a real 2→6→1 ``ReLU³`` PINN (4 of 6 neurons
switching active/inactive across spacetime, quantized to exact dyadic rationals
``k / 1024``) solving:

    ∂_t u(x, t) = (1/10) ∂_xx u(x, t),    (x, t) ∈ [0, 1] × [0, 1/2]
    u(x, 0)     = (16/5) (x - 2x³ + x⁴)
    u(0, t)     = u(1, t) = 0

Verified in Lean 4 with zero ``sorry``s via ``Noether.Library.Pinn``:
1. Exact initial condition, Dirichlet boundary conditions, and reflection symmetry.
2. Global physical maximum principle: ``0 ≤ u_θ(x, t) ≤ 1`` everywhere on ``[0, 1] × [0, 1/2]``.
3. Global continuous PDE residual bound: ``|∂_t u_θ - (1/10) ∂_xx u_θ| ≤ 1/10``
   everywhere on ``[0, 1] × [0, 1/2]``, certified by verified 2D rational interval
   arithmetic (512 cells) — which, combined with the machine-checked 1D Parabolic
   Maximum Principle (``Noether.Library.Pinn.heatPinn_true_solution_error_bound``),
   guarantees ``|u_θ(x, t) - u_true(x, t)| ≤ (1/10) t ≤ 0.05`` against *every*
   true ``C^{2,1}`` solution of the heat equation.
4. Negative control: a PINN missing the boundary factor fails ``bc_right``.
"""

import jax.numpy as jnp

import noether
from noether import Custom

# Exact dyadic-rational trained weights (k / 1024), identical to Noether.Library.Pinn.
_SCALE = 1024.0
WX = tuple(k / _SCALE for k in (924, -336, 262, 39, 770, -652))
WT = tuple(k / _SCALE for k in (-2385, 878, 72, -299, -2411, 1101))
B1 = tuple(k / _SCALE for k in (204, 119, 1339, 1313, 294, -549))
W2 = tuple(k / _SCALE for k in (988, -88, 438, -1130, -1276, -151))
B2 = -2561 / _SCALE


def _u0(x):
    return (16.0 * (x - 2.0 * x**3 + x**4)) / 5.0


def _pinn_core(s, t):
    out = B2
    for wx, wt, b1, w2 in zip(WX, WT, B1, W2):
        r = jnp.maximum(wx * s + wt * t + b1, 0.0)
        out = out + w2 * (r**3)
    return out


def _pinn_core_dt(s, t):
    out = 0.0
    for wx, wt, b1, w2 in zip(WX, WT, B1, W2):
        r = jnp.maximum(wx * s + wt * t + b1, 0.0)
        out = out + 3.0 * (w2 * (wt * (r**2)))
    return out


def _pinn_core_ds(s, t):
    out = 0.0
    for wx, wt, b1, w2 in zip(WX, WT, B1, W2):
        r = jnp.maximum(wx * s + wt * t + b1, 0.0)
        out = out + 3.0 * (w2 * (wx * (r**2)))
    return out


def _pinn_core_dss(s, t):
    out = 0.0
    for wx, wt, b1, w2 in zip(WX, WT, B1, W2):
        r = jnp.maximum(wx * s + wt * t + b1, 0.0)
        out = out + 6.0 * (w2 * (wx * (wx * r)))
    return out


# ---------------------------------------------------------------------------
# 1. Exact IC/BC/Symmetry + Certified Global Maximum Principle (0 ≤ u_θ ≤ 1)
# ---------------------------------------------------------------------------


@noether.prove(
    Custom(
        name="initial_condition",
        build=lambda fn, x, t: (
            [],
            noether.eq(fn(x, 0.0), _u0(x)),
        ),
    ),
    Custom(
        name="bc_left",
        build=lambda fn, x, t: ([], noether.eq(fn(0.0, t), 0.0)),
    ),
    Custom(
        name="bc_right",
        build=lambda fn, x, t: ([], noether.eq(fn(1.0, t), 0.0)),
    ),
    Custom(
        name="reflection_symmetry",
        build=lambda fn, x, t: ([], noether.eq(fn(1.0 - x, t), fn(x, t))),
    ),
    Custom(
        name="nonnegative",
        build=lambda fn, x, t: ([], noether.ge(fn(x, t), 0.0)),
    ),
    Custom(
        name="max_principle_ceiling",
        build=lambda fn, x, t: ([], noether.le(fn(x, t), 1.0)),
    ),
    shapes={"x": (), "t": ()},
    assume=[
        lambda x: noether.ge(x, 0.0),
        lambda x: noether.le(x, 1.0),
        lambda t: noether.ge(t, 0.0),
        lambda t: noether.le(t, 0.5),
    ],
)
def heat_pinn(x, t):
    """Trained 2→6→1 ReLU³ PINN for the 1D heat equation."""
    s = (2.0 * x - 1.0) ** 2
    return _u0(x) + t * x * (1.0 - x) * _pinn_core(s, t)


# ---------------------------------------------------------------------------
# 2. Certified Global Continuous PDE Residual Bound (=> |u_θ - u_true| ≤ 0.05)
# ---------------------------------------------------------------------------


@noether.prove(
    Custom(
        name="pde_residual_bound",
        build=lambda fn, x, t: ([], noether.le(jnp.abs(fn(x, t)), noether.exact(1, 10))),
    ),
    shapes={"x": (), "t": ()},
    assume=[
        lambda x: noether.ge(x, 0.0),
        lambda x: noether.le(x, 1.0),
        lambda t: noether.ge(t, 0.0),
        lambda t: noether.le(t, 0.5),
    ],
)
def heat_pinn_residual(x, t):
    """Exact heat-equation PDE residual ``∂_t u_θ - (1/10) ∂_xx u_θ``."""
    s = (2.0 * x - 1.0) ** 2
    N = _pinn_core(s, t)
    Nt = _pinn_core_dt(s, t)
    Ns = _pinn_core_ds(s, t)
    Nss = _pinn_core_dss(s, t)
    u_t = x * (1.0 - x) * (N + t * Nt)
    u_xx = (-192.0 * (x * (1.0 - x))) / 5.0 + t * (
        -2.0 * N
        + 2.0 * (1.0 - 2.0 * x) * (4.0 * (2.0 * x - 1.0) * Ns)
        + x * (1.0 - x) * (8.0 * Ns + 16.0 * s * Nss)
    )
    return u_t - u_xx / 10.0


# ---------------------------------------------------------------------------
# 3. Negative Control: broken boundary condition must fail verification
# ---------------------------------------------------------------------------


@noether.prove(
    Custom(
        name="bc_right",
        build=lambda fn, x, t: ([], noether.eq(fn(1.0, t), 0.0)),
    ),
    shapes={"x": (), "t": ()},
    assume=[
        lambda x: noether.ge(x, 0.0),
        lambda x: noether.le(x, 1.0),
        lambda t: noether.ge(t, 0.0),
        lambda t: noether.le(t, 0.5),
    ],
    expect_fail=["bc_right"],
)
def broken_heat_pinn(x, t):
    """Negative control: missing (1 - x) boundary factor breaks u(1, t) = 0."""
    s = (2.0 * x - 1.0) ** 2
    return _u0(x) + t * x * _pinn_core(s, t)

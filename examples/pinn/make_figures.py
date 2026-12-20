"""Generate publication-quality figures for examples/pinn/HEAT_PINN.md."""

from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from heat_pinn import B1, B2, W2, WT, WX  # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(OUT_DIR, exist_ok=True)

ALPHA = 0.1
T_MAX = 0.5

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.8,
        "figure.dpi": 220,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def u0_np(x: np.ndarray) -> np.ndarray:
    return (16.0 / 5.0) * (x - 2.0 * x**3 + x**4)


def pinn_eval(x: np.ndarray, t: np.ndarray):
    s = (2.0 * x - 1.0) ** 2
    N = np.full_like(s, B2, dtype=np.float64)
    Nt = np.zeros_like(s, dtype=np.float64)
    Ns = np.zeros_like(s, dtype=np.float64)
    Nss = np.zeros_like(s, dtype=np.float64)
    for wx, wt, b1, w2 in zip(WX, WT, B1, W2):
        r = np.maximum(wx * s + wt * t + b1, 0.0)
        N = N + w2 * r**3
        Nt = Nt + 3.0 * w2 * wt * r**2
        Ns = Ns + 3.0 * w2 * wx * r**2
        Nss = Nss + 6.0 * w2 * wx * wx * r
    u = u0_np(x) + t * x * (1.0 - x) * N
    u_t = x * (1.0 - x) * (N + t * Nt)
    u_xx = -(192.0 / 5.0) * x * (1.0 - x) + t * (
        -2.0 * N
        + 2.0 * (1.0 - 2.0 * x) * (4.0 * (2.0 * x - 1.0) * Ns)
        + x * (1.0 - x) * (8.0 * Ns + 16.0 * s * Nss)
    )
    res = u_t - ALPHA * u_xx
    return u, res


def u_exact_fourier(x: np.ndarray, t: np.ndarray, n_modes: int = 40) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float64)
    for k in range(1, 2 * n_modes, 2):
        ak = (16.0 / 5.0) * 96.0 / ((k * np.pi) ** 5)
        out += ak * np.sin(k * np.pi * x) * np.exp(-ALPHA * (k * np.pi) ** 2 * t)
    return out


# Interval arithmetic (identical to Noether.Library.Pinn.evalResidualIv)
def _iadd(a, b):
    return (a[0] + b[0], a[1] + b[1])


def _isub(a, b):
    return (a[0] - b[1], a[1] - b[0])


def _iscale(c, a):
    return (c * a[0], c * a[1]) if c >= 0 else (c * a[1], c * a[0])


def _imul(a, b):
    ps = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return (min(ps), max(ps))


def _irelu1(a):
    return (max(a[0], 0.0), max(a[1], 0.0))


def _irelu2(a):
    r = _irelu1(a)
    return (r[0] ** 2, r[1] ** 2)


def _irelu3(a):
    r = _irelu1(a)
    return (r[0] ** 3, r[1] ** 3)


def eval_residual_iv(x_iv, t_iv):
    y_iv = (2.0 * x_iv[0] - 1.0, 2.0 * x_iv[1] - 1.0)
    s_iv = (y_iv[1] ** 2, y_iv[0] ** 2)
    p_iv = (x_iv[0] * (1.0 - x_iv[0]), x_iv[1] * (1.0 - x_iv[1]))
    dp_iv = (1.0 - 2.0 * x_iv[1], 1.0 - 2.0 * x_iv[0])
    N_iv = (B2, B2)
    Nt_iv = (0.0, 0.0)
    Ns_iv = (0.0, 0.0)
    Nss_iv = (0.0, 0.0)
    for wx, wt, b1, w2 in zip(WX, WT, B1, W2):
        z_iv = _iadd(_iadd(_iscale(wx, s_iv), _iscale(wt, t_iv)), (b1, b1))
        N_iv = _iadd(N_iv, _iscale(w2, _irelu3(z_iv)))
        Nt_iv = _iadd(Nt_iv, _iscale(3.0 * w2 * wt, _irelu2(z_iv)))
        Ns_iv = _iadd(Ns_iv, _iscale(3.0 * w2 * wx, _irelu2(z_iv)))
        Nss_iv = _iadd(Nss_iv, _iscale(6.0 * w2 * wx * wx, _irelu1(z_iv)))
    Nx_iv = _imul(_iscale(4.0, y_iv), Ns_iv)
    Nxx_iv = _iadd(_iscale(8.0, Ns_iv), _imul(_iscale(16.0, s_iv), Nss_iv))
    inner_p = _iadd(_iadd(N_iv, (96.0 / 25.0, 96.0 / 25.0)), _imul(t_iv, _isub(Nt_iv, _iscale(0.1, Nxx_iv))))
    term1 = _imul(p_iv, inner_p)
    term2 = _imul(_iscale(0.2, t_iv), _isub(N_iv, _imul(dp_iv, Nx_iv)))
    return _iadd(term1, term2)


def make_solution_figure():
    xs = np.linspace(0.0, 1.0, 201)
    ts = np.linspace(0.0, T_MAX, 101)
    XX, TT = np.meshgrid(xs, ts, indexing="ij")
    u_nn, _ = pinn_eval(XX, TT)
    u_ex = u_exact_fourier(XX, TT)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.2))

    # Panel 1: Spacetime heatmap + switching ReLU³ neuron kink curves
    im = ax1.imshow(u_nn.T, origin="lower", extent=[0, 1, 0, T_MAX], aspect="auto", cmap="inferno", vmin=0, vmax=1)
    s_line = (2.0 * xs - 1.0) ** 2
    labeled = False
    for wx, wt, b1 in zip(WX, WT, B1):
        if abs(wt) > 1e-6:
            t_kink = -(wx * s_line + b1) / wt
            mask = (t_kink >= 0.0) & (t_kink <= T_MAX)
            if np.any(mask):
                ax1.plot(
                    xs[mask], t_kink[mask], "--", color="#38bdf8", lw=1.35, alpha=0.9,
                    label="ReLU³ switching boundaries" if not labeled else None,
                )
                labeled = True
    ax1.set_xlabel("Space $x$")
    ax1.set_ylabel("Time $t$")
    ax1.set_title(r"Trained ReLU³ PINN $u_\theta(x, t)$")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.88)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label(r"$u_\theta(x, t)$")

    # Panel 2: Time slices vs exact Fourier solution
    colors = ["#1d4ed8", "#0f766e", "#d97706", "#dc2626"]
    for t_val, col in zip([0.0, 0.1, 0.25, 0.5], colors):
        u_s, _ = pinn_eval(xs, np.full_like(xs, t_val))
        u_e = u_exact_fourier(xs, np.full_like(xs, t_val))
        ax2.plot(xs, u_e, "-", color=col, lw=2.3, alpha=0.45)
        ax2.plot(xs, u_s, "--", color=col, lw=1.6, label=f"$t = {t_val:.2f}$")
    ax2.axhspan(0.0, 1.0, color="#f0fdf4", alpha=0.6, zorder=0)
    ax2.axhline(0.0, color="#16a34a", ls=":", lw=1.1)
    ax2.axhline(1.0, color="#16a34a", ls=":", lw=1.1)
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(-0.05, 1.08)
    ax2.set_xlabel("Space $x$")
    ax2.set_ylabel("Temperature $u(x, t)$")
    ax2.set_title(r"PINN (dashed) vs. Exact Fourier (solid)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, title="Time slice")
    ax2.text(0.5, 0.04, r"Lean-certified $0 \leq u_\theta(x, t) \leq 1$", ha="center", va="bottom",
             fontsize=8.6, color="#166534", fontweight="bold")
    ax2.grid(True, alpha=0.22)

    # Panel 3: True L∞ error vs Lean-certified Parabolic Maximum Principle bound
    max_err_t = np.max(np.abs(u_nn - u_ex), axis=0)
    cert_bound_t = 0.1 * ts
    ax3.fill_between(ts, 0.0, cert_bound_t, color="#fef3c7", alpha=0.75,
                     label=r"Lean-certified envelope: $\varepsilon t = 0.1\,t$")
    ax3.plot(ts, cert_bound_t, "-", color="#b45309", lw=2.0)
    ax3.plot(ts, max_err_t, "-", color="#dc2626", lw=2.2,
             label=f"True max error (peak {np.max(max_err_t):.2e})")
    ax3.set_yscale("log")
    ax3.set_xlim(0.0, T_MAX)
    ax3.set_ylim(1e-5, 0.12)
    ax3.set_xlabel("Time $t$")
    ax3.set_ylabel(r"$\max_{x \in [0, 1]} |u_\theta(x, t) - u_{\mathrm{true}}(x, t)|$")
    ax3.set_title("Certified Global $L^\\infty$ Error Bound")
    ax3.legend(loc="lower right", frameon=True, framealpha=0.94)
    ax3.grid(True, which="major", alpha=0.25)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "pinn_solution.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_residual_grid_figure():
    xs = np.linspace(0.0, 1.0, 201)
    ts = np.linspace(0.0, T_MAX, 101)
    XX, TT = np.meshgrid(xs, ts, indexing="ij")
    _, res = pinn_eval(XX, TT)

    nx, nt = 32, 16
    cell_bounds = np.zeros((nx, nt))
    for ix in range(nx):
        x_iv = (0.5 * ix / nx, 0.5 * (ix + 1) / nx)
        for it in range(nt):
            t_iv = (T_MAX * it / nt, T_MAX * (it + 1) / nt)
            r_iv = eval_residual_iv(x_iv, t_iv)
            cell_bounds[ix, it] = max(abs(r_iv[0]), abs(r_iv[1]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.1))

    # Left: Actual continuous PDE residual |u_t - 0.1 u_xx|
    im1 = ax1.imshow(np.abs(res).T, origin="lower", extent=[0, 1, 0, T_MAX], aspect="auto", cmap="magma")
    ax1.axvline(0.5, color="#38bdf8", ls="--", lw=1.4, label="Exact symmetry axis $x = 1/2$")
    ax1.set_xlabel("Space $x$")
    ax1.set_ylabel("Time $t$")
    ax1.set_title(r"Pointwise PDE Residual $|\partial_t u_\theta - 0.1\,\partial_{xx} u_\theta|$")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.9)
    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.set_label("Residual magnitude")

    # Right: Lean-certified 32x16 rational interval upper bound per cell on [0, 1/2] x [0, 1/2]
    im2 = ax2.imshow(cell_bounds.T, origin="lower", extent=[0, 0.5, 0, T_MAX], aspect="auto",
                     cmap="viridis", vmin=0.0, vmax=0.10)
    for ix in range(1, nx):
        ax2.axvline(0.5 * ix / nx, color="white", lw=0.25, alpha=0.4)
    for it in range(1, nt):
        ax2.axhline(T_MAX * it / nt, color="white", lw=0.25, alpha=0.4)
    ax2.set_xlabel("Space $x \\in [0, 1/2]$ (symmetric)")
    ax2.set_ylabel("Time $t \\in [0, 1/2]$")
    ax2.set_title(f"Lean 32×16 Interval Certificate (max {np.max(cell_bounds):.4f} < 0.10)")
    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cbar2.set_label(r"Certified cell bound $\max(|r_{\mathrm{lo}}|, |r_{\mathrm{hi}}|)$")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "pinn_residual_grid.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make_solution_figure()
    make_residual_grid_figure()
    print("Generated 2 PINN figures in", OUT_DIR)

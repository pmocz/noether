"""Generate publication-quality figures for examples/multiphysics/NEURAL_FLD.md."""

from __future__ import annotations

import os
import sys
import types

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

# Load the certified neural limiter weights directly from examples/multiphysics/neural_fld.py
sys.path.insert(0, os.path.dirname(__file__))
from neural_fld import B1, B2, W1, W2  # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 9.2,
        "figure.dpi": 200,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def h_theta(z: np.ndarray) -> np.ndarray:
    out = np.full_like(z, B2, dtype=np.float64)
    for w1, b1, w2 in zip(W1, B1, W2):
        out = out + w2 * np.maximum(w1 * z + b1, 0.0)
    return out


def lam_exact_fn(R: np.ndarray) -> np.ndarray:
    small = R < 1e-2
    Rs = np.where(small, 1.0, R)
    return np.where(
        small,
        1.0 / 3.0 - R**2 / 45.0 + 2.0 * R**4 / 945.0,
        (1.0 / np.tanh(Rs) - 1.0 / Rs) / Rs,
    )


def make_limiter_accuracy():
    R = np.geomspace(1e-2, 1e3, 2000)
    z = R / (1.0 + R)
    lam_ex = lam_exact_fn(R)
    lam_nn = 1.0 / (np.sqrt(9.0 + R**2) * (1.0 + h_theta(z)))
    lam_larsen = 1.0 / np.sqrt(9.0 + R**2)
    lam_pade = (2.0 + R) / (6.0 + 3.0 * R + R**2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # Left: flux limiter curves + physical bounds
    ax1.fill_between(R, 0, np.minimum(1.0 / 3.0, 1.0 / R), color="#e8f4f8", alpha=0.75,
                     label=r"Certified physical region ($\lambda \leq \min(1/3, 1/R)$)")
    ax1.plot(R, lam_ex, "k-", lw=2.4, label=r"Exact LP: $(\coth R - 1/R)/R$")
    ax1.plot(R, lam_nn, "--", color="#d62728", lw=2.0, label=r"Certified Neural $\lambda_\theta(R)$ (1→8→1 ReLU)")
    ax1.plot(R, lam_larsen, ":", color="#1f77b4", lw=1.7, label=r"Larsen ($n=2$): $(9 + R^2)^{-1/2}$")
    ax1.plot(R, lam_pade, "-.", color="#2ca02c", lw=1.5, label=r"Rational LP: $(2+R)/(6+3R+R^2)$")
    ax1.set_xscale("log")
    ax1.set_ylim(0, 0.37)
    ax1.set_xlabel(r"Dimensionless gradient $R = |\nabla E| / (\sigma E)$")
    ax1.set_ylabel(r"Flux limiter $\lambda(R)$")
    ax1.set_title("Flux Limiter vs. Exact Chapman–Enskog Solution")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)
    ax1.grid(True, which="major", alpha=0.25)

    # Right: absolute error
    ax2.plot(R, np.abs(lam_pade - lam_ex), "-.", color="#2ca02c", lw=1.6,
             label=f"Rational LP (max {np.max(np.abs(lam_pade - lam_ex)):.4f})")
    ax2.plot(R, np.abs(lam_larsen - lam_ex), ":", color="#1f77b4", lw=1.8,
             label=f"Larsen n=2 (max {np.max(np.abs(lam_larsen - lam_ex)):.4f})")
    ax2.plot(R, np.abs(lam_nn - lam_ex), "-", color="#d62728", lw=2.2,
             label=f"Certified Neural (max {np.max(np.abs(lam_nn - lam_ex)):.4f}, 28× better)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-6, 5e-2)
    ax2.set_xlabel(r"Dimensionless gradient $R = |\nabla E| / (\sigma E)$")
    ax2.set_ylabel(r"Absolute error $|\lambda(R) - \lambda_{\mathrm{exact}}(R)|$")
    ax2.set_title("Approximation Error Across All Regimes")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax2.grid(True, which="major", alpha=0.25)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "limiter_accuracy.png"), bbox_inches="tight")
    plt.close(fig)


def make_crown_certificate():
    z = np.linspace(0.0, 1.0, 2001)
    R = np.where(z < 1.0 - 1e-6, z / np.maximum(1.0 - z, 1e-6), 1e6)
    lam_ex = lam_exact_fn(R)
    h_star = np.where(z >= 1.0 - 1e-6, 0.0, (1.0 / lam_ex) / np.sqrt(9.0 + R**2) - 1.0)
    h_nn = h_theta(z)

    knots = sorted([0.0, 1.0] + [float(-b / w) for w, b in zip(W1, B1) if 0.0 < -b / w < 1.0])
    h_knots = h_theta(np.array(knots))

    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    # Shade alternating CROWN affine subintervals
    for i in range(len(knots) - 1):
        if i % 2 == 0:
            ax.axvspan(knots[i], knots[i + 1], color="#f0f4fa", alpha=0.85)
    for k in knots[1:-1]:
        ax.axvline(k, color="#9aa7b8", ls="--", lw=0.9, alpha=0.8)

    ax.axhline(0.0, color="#333333", lw=1.2)
    ax.fill_between(z, 0.0, h_nn, color="#d62728", alpha=0.12)
    ax.plot(z, h_star, "k-", lw=2.0, alpha=0.75, label=r"Exact target $h^*(z) = (\lambda_{\mathrm{exact}}\sqrt{9+R^2})^{-1} - 1$")
    ax.plot(z, h_nn, "-", color="#d62728", lw=2.2, label=r"Trained 1→8→1 ReLU MLP $h_\theta(z)$ (exact dyadic $k/1024$)")
    ax.scatter(knots, h_knots, color="#d62728", edgecolor="white", s=38, zorder=5,
               label="Exact ReLU knots (9 affine CROWN cells)")

    ax.annotate(
        r"Lean 4 CROWN certificate: $\forall z \in [0, 1],\; h_\theta(z) \geq 3.19 \times 10^{-4} > 0$"
        "\n"
        r"$\Longrightarrow\; 0 < \lambda_\theta(R) \leq \frac{1}{3}$ and $|F| < cE$ for all $R \in [0, \infty)$",
        xy=(0.0, h_knots[0]),
        xytext=(0.06, 0.052),
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.45", fc="#fff8e6", ec="#d4a017", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#b37f00", lw=1.2),
    )

    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.005, 0.088)
    ax.set_xlabel(r"Compactified variable $z = R / (1 + R) = g / (\sigma + g) \in [0, 1]$")
    ax.set_ylabel(r"MLP correction $h_\theta(z)$")
    ax.set_title("Piecewise-Linear CROWN Positivity Certificate in Lean 4 (Noether.Library.Crown)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.93)
    ax.grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "crown_certificate.png"), bbox_inches="tight")
    plt.close(fig)


def make_adirondax_sim():
    sys.path.insert(0, "/Users/pmocz/TMP/adirondax")
    pkg = types.ModuleType("adirondax")
    pkg.__path__ = ["/Users/pmocz/TMP/adirondax/adirondax"]
    sys.modules["adirondax"] = pkg
    from adirondax.hydro.geometry import get_geometry
    from adirondax.radiation.fld2d import radiation_fld2d_step

    nx, ny = 32, 32
    geom = get_geometry("cartesian", [1.0, 1.0], [nx, ny])
    x = (np.arange(nx) + 0.5) / nx
    y = (np.arange(ny) + 0.5) / ny
    X, Y = np.meshgrid(x, y, indexing="ij")
    r2 = (X - 0.5) ** 2 + (Y - 0.5) ** 2

    gamma = 5.0 / 3.0
    W0 = {
        "rho": jnp.ones((nx, ny)),
        "vx": jnp.zeros((nx, ny)),
        "vy": jnp.zeros((nx, ny)),
        "P": jnp.ones((nx, ny)),
    }
    pulse = 1.0 + 12.0 * np.exp(-r2 / 0.015)
    E0 = jnp.stack([jnp.asarray(pulse, dtype=jnp.float32), jnp.asarray(0.5 * pulse, dtype=jnp.float32)])
    op = {"sigma_s": 0.2, "sigma_a": 1.5, "sigma_p": 1.5}

    import jax

    def run(limiter, n_steps=30, dt=0.005):
        step_fn = jax.jit(
            lambda W, E: radiation_fld2d_step(
                W, E, geom, dt, opacity=op, group_edges=(1.0,), c=10.0, a_r=1.0,
                gas_constant=1.0, gamma=gamma, flux_limiter=limiter, static=True,
            )
        )
        W, E = W0, E0
        e0 = float(jnp.sum(W["P"] / (gamma - 1.0)) + jnp.sum(E))
        drifts = [0.0]
        for _ in range(n_steps):
            W, E = step_fn(W, E)
            et = float(jnp.sum(W["P"] / (gamma - 1.0)) + jnp.sum(E))
            drifts.append(abs(et - e0) / e0)
        return W, E, np.array(drifts)

    W_nn, E_nn, drift_nn = run("neural")
    _, _, drift_lp = run("levermore_pomraning")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 3.9))

    im1 = ax1.imshow(np.asarray(E_nn[0]).T, origin="lower", extent=[0, 1, 0, 1], cmap="inferno")
    ax1.set_title(r"2D Multigroup FLD: $E_{r,0}(x, y)$ (Neural)")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    im2 = ax2.imshow(np.asarray(W_nn["P"]).T, origin="lower", extent=[0, 1, 0, 1], cmap="viridis")
    ax2.set_title(r"Heated Gas Pressure $P(x, y)$ (Neural)")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    steps = np.arange(len(drift_nn))
    ax3.semilogy(steps[1:], np.maximum(drift_nn[1:], 1e-9), "o-", color="#d62728", ms=3.5, lw=1.8,
                 label='flux_limiter="neural"')
    ax3.semilogy(steps[1:], np.maximum(drift_lp[1:], 1e-9), "s--", color="#1f77b4", ms=3.0, lw=1.5,
                 label='flux_limiter="levermore_pomraning"')
    ax3.axhline(2.0**-24, color="#555555", ls=":", lw=1.2, label=r"IEEE-754 float32 $u = 2^{-24}$")
    ax3.set_ylim(1e-8, 1e-4)
    ax3.set_xlabel("Implicit FLD step")
    ax3.set_ylabel(r"Relative total energy drift $|\Delta E_{\mathrm{tot}}| / E_0$")
    ax3.set_title("Total (Gas + Radiation) Energy Conservation")
    ax3.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax3.grid(True, which="major", alpha=0.25)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "adirondax_sim.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_limiter_accuracy()
    make_crown_certificate()
    make_adirondax_sim()
    print("Generated 3 figures in", OUT_DIR)

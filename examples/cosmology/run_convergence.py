"""Multi-Resolution Scale-Invariance & Convergence Study for Certified Neural-P3M.

Applies the EXACT same Lean-certified neural short-range kernel g_theta(s) (zero retraining)
across base PM mesh resolutions N_g in {16, 32, 64, 128} using analytical 2D gravity scaling:
  r_cut ~ 1.78 / N_g,   amp_sr ~ 1 / r_cut^2 ~ N_g^2.

Generates:
  examples/cosmology/figures/neural_nbody_convergence.png
"""

from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.dirname(__file__))
from run_cosmo_sim import cic_deposit, make_zeldovich_ics, radial_power_spectrum, run_sim  # noqa: E402

OUT_PATH = os.path.join(os.path.dirname(__file__), "figures", "neural_nbody_convergence.png")

plt.rcParams.update(
    {
        "font.size": 9.8,
        "axes.titlesize": 10.4,
        "axes.labelsize": 9.8,
        "legend.fontsize": 8.4,
        "figure.dpi": 220,
    }
)


def main():
    x0, y0, vx0, vy0, m = make_zeldovich_ics(n_side=64, seed=42)
    print(f"Running multi-resolution convergence study (N={len(x0)} particles, 70 DKD steps)...")

    st_hi, _, dp_hi = run_sim("highres", x0, y0, vx0, vy0, m, base_ng=32)
    rho_hi = np.asarray(cic_deposit(st_hi[0], st_hi[1], m, 128))
    kc, pk_hi = radial_power_spectrum(rho_hi)
    k_cyc = kc / (2.0 * np.pi)
    vis_hi = gaussian_filter(rho_hi, sigma=1.35, mode="wrap")

    resolutions = [16, 32, 64, 128]
    results = {}
    for ng in resolutions:
        st_co, _, dp_co = run_sim("coarse", x0, y0, vx0, vy0, m, base_ng=ng)
        st_nn, _, dp_nn = run_sim("neural_p3m", x0, y0, vx0, vy0, m, base_ng=ng)
        rho_co = np.asarray(cic_deposit(st_co[0], st_co[1], m, 128))
        rho_nn = np.asarray(cic_deposit(st_nn[0], st_nn[1], m, 128))
        _, pk_co = radial_power_spectrum(rho_co)
        _, pk_nn = radial_power_spectrum(rho_nn)
        err_co = 100.0 * float(np.mean(np.abs(pk_co - pk_hi) / pk_hi))
        err_nn = 100.0 * float(np.mean(np.abs(pk_nn - pk_hi) / pk_hi))
        vis_nn = gaussian_filter(rho_nn, sigma=1.35, mode="wrap")
        results[ng] = {
            "pk_co": pk_co,
            "pk_nn": pk_nn,
            "err_co": err_co,
            "err_nn": err_nn,
            "vis_nn": vis_nn,
            "dp_nn": dp_nn,
        }
        print(
            f"  N_g={ng:3d}^2: Coarse err={err_co:5.1f}% -> Neural-P3M err={err_nn:4.1f}% "
            f"({err_co / err_nn:.1f}x better)  |dP|={dp_nn:.2e}"
        )

    # ------------------------------------------------------------------
    # Build 2-row figure:
    #   Top row:    4 density maps (16^2, 32^2, 64^2 Neural-P3M + 1024^2 Ref)
    #   Bottom row: Power spectra P(k) (left) + Resolution convergence (right)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(14.4, 7.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1.0])

    vmin, vmax = -0.45, 1.15
    panels = [
        (results[16]["vis_nn"], f"1a. Neural-P³M ($16^2 + g_\\theta$)\n$P(k)$ err: {results[16]['err_nn']:.1f}% (Coarse: {results[16]['err_co']:.1f}%)"),
        (results[32]["vis_nn"], f"1b. Neural-P³M ($32^2 + g_\\theta$)\n$P(k)$ err: {results[32]['err_nn']:.1f}% (Coarse: {results[32]['err_co']:.1f}%)"),
        (results[64]["vis_nn"], f"1c. Neural-P³M ($64^2 + g_\\theta$)\n$P(k)$ err: {results[64]['err_nn']:.1f}% (Coarse: {results[64]['err_co']:.1f}%)"),
        (vis_hi, "1d. High-Res Reference ($1024^2$)\nground truth"),
    ]
    for col, (vis, title) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col])
        im = ax.imshow(
            np.log10(np.maximum(vis, 0.1)).T,
            origin="lower",
            extent=[0, 1, 0, 1],
            cmap="inferno",
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(title, fontsize=9.8)
        ax.set_xlabel("$x / L$")
        if col == 0:
            ax.set_ylabel("$y / L$")
        if col == 3:
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cb.set_label("$\\log_{10}(\\rho / \\bar{\\rho})$")

    # Bottom-left (spans 2 cols): Multi-resolution Power Spectra P(k)
    ax_p = fig.add_subplot(gs[1, 0:2])
    colors = {16: "#9333ea", 32: "#f97316", 64: "#0ea5e9"}
    ax_p.loglog(k_cyc, pk_hi, "k-", lw=2.5, label="High-Res Reference ($1024^2$)", zorder=5)
    for ng in [16, 32, 64]:
        c = colors[ng]
        ax_p.loglog(k_cyc, results[ng]["pk_nn"], "-", color=c, lw=1.9, label=f"Neural-P³M (${ng}^2 + g_\\theta$)")
        ax_p.loglog(k_cyc, results[ng]["pk_co"], ":", color=c, lw=1.5, alpha=0.85, label=f"Coarse PM (${ng}^2$)")
    ax_p.set_title("2. Matter Power Spectra $P(k)$ Across Base Resolutions (Zero Retraining)")
    ax_p.set_xlabel("Wavenumber $k / 2\\pi$")
    ax_p.set_ylabel("$P(k)$")
    ax_p.legend(loc="lower left", ncol=2, fontsize=8.0)
    ax_p.grid(alpha=0.25, which="both")

    # Bottom-right (spans 2 cols): Log-log Resolution Convergence
    ax_c = fig.add_subplot(gs[1, 2:4])
    ngs = np.array(resolutions, dtype=float)
    errs_co = np.array([results[ng]["err_co"] for ng in resolutions])
    errs_nn = np.array([results[ng]["err_nn"] for ng in resolutions])

    # Fit empirical convergence slopes
    slope_nn = -float(np.polyfit(np.log(ngs), np.log(errs_nn), 1)[0])
    slope_co = -float(np.polyfit(np.log(ngs), np.log(errs_co), 1)[0])

    ax_c.loglog(
        ngs,
        errs_co,
        "o--",
        color="#3b82f6",
        lw=2.0,
        ms=7.0,
        label=f"Coarse PM ($\\propto N_g^{{-{slope_co:.2f}}}$)",
    )
    ax_c.loglog(
        ngs,
        errs_nn,
        "s-",
        color="#f97316",
        lw=2.4,
        ms=7.5,
        label=f"Certified Neural-P³M ($\\propto N_g^{{-{slope_nn:.2f}}}$)",
    )
    for ng, eco, enn in zip(resolutions, errs_co, errs_nn):
        ax_c.annotate(
            f"{eco:.1f}%",
            (ng, eco),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.3,
            color="#1d4ed8",
        )
        ax_c.annotate(
            f"{enn:.1f}%",
            (ng, enn),
            textcoords="offset points",
            xytext=(0, -14),
            ha="center",
            fontsize=8.3,
            fontweight="bold",
            color="#c2410c",
        )

    ax_c.set_xticks(resolutions)
    ax_c.set_xticklabels([f"${ng}^2$" for ng in resolutions])
    ax_c.minorticks_off()
    ax_c.set_ylim(0.5, 160)
    ax_c.set_title("3. Scale-Invariant Resolution Convergence (Same Lean-Certified $g_\\theta$)")
    ax_c.set_xlabel("Base PM Mesh Resolution $N_g^2$")
    ax_c.set_ylabel("Mean Relative $P(k)$ Error (%)")
    ax_c.legend(loc="upper right")
    ax_c.grid(alpha=0.25, which="both")

    fig.suptitle(
        "Scale-Invariant Resolution Convergence of Lean-Certified Neural-P³M (Zero Retraining)",
        fontsize=12.4,
        fontweight="bold",
    )
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, dpi=220)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()

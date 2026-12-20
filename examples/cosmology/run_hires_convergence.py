"""High-Resolution Scale-Invariance & Convergence Study (Ground Truth = 2048^2).

Applies the EXACT same Lean-certified neural short-range kernel g_theta(s) (zero retraining)
to base PM mesh resolutions N_g in {128, 256, 512, 1024} against a 2048^2 reference,
using N = 128^2 = 16,384 particles and analytical 2D gravity scaling:
  r_cut ~ 1.78 / N_g,   amp_sr ~ 1 / r_cut^2 ~ N_g^2.

Generates:
  examples/cosmology/figures/neural_nbody_hires_2048.png
"""

from __future__ import annotations

import os
import sys
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.dirname(__file__))
from run_cosmo_sim import cic_deposit, cic_interp, pm_accel, radial_power_spectrum, sr_neural_accel  # noqa: E402

OUT_PATH = os.path.join(os.path.dirname(__file__), "figures", "neural_nbody_hires_2048.png")

plt.rcParams.update(
    {
        "font.size": 9.8,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.8,
        "legend.fontsize": 8.0,
        "figure.dpi": 220,
    }
)


def make_hires_ics(n_side: int = 128, seed: int = 42):
    """High-resolution 2D Zel'dovich Gaussian random field ICs with small-scale power."""
    rng = np.random.default_rng(seed)
    ng = 512
    k1 = 2.0 * np.pi * np.fft.fftfreq(ng, d=1.0 / ng)
    kx, ky = np.meshgrid(k1, k1, indexing="ij")
    k = np.sqrt(kx**2 + ky**2)
    k_safe = np.where(k == 0.0, 1.0, k)
    # Cosmological power law with high-k power extending to k/2pi ~ 180
    Pk = (k_safe ** (-1.05)) * np.exp(-0.5 * (k / (2.0 * np.pi * 160.0)) ** 2)
    Pk[0, 0] = 0.0
    delta_k = np.fft.fft2(rng.normal(size=(ng, ng))) * np.sqrt(Pk)
    delta_r = np.real(np.fft.ifft2(delta_k))
    delta_k = delta_k * (0.34 / np.std(delta_r))
    psi_x_g = np.real(np.fft.ifft2(1j * kx * delta_k / (k_safe**2)))
    psi_y_g = np.real(np.fft.ifft2(1j * ky * delta_k / (k_safe**2)))

    q1 = (np.arange(n_side) + 0.5) / n_side
    qx, qy = np.meshgrid(q1, q1, indexing="ij")
    qx, qy = qx.ravel(), qy.ravel()
    px = np.asarray(cic_interp(jnp.array(psi_x_g), jnp.array(qx), jnp.array(qy), ng))
    py = np.asarray(cic_interp(jnp.array(psi_y_g), jnp.array(qx), jnp.array(qy), ng))
    x0 = (qx + px) % 1.0
    y0 = (qy + py) % 1.0
    vx0 = px * 0.65
    vy0 = py * 0.65
    vx0 -= vx0.mean()
    vy0 -= vy0.mean()
    m = np.full_like(x0, 1.0 / len(x0))
    return jnp.array(x0), jnp.array(y0), jnp.array(vx0), jnp.array(vy0), jnp.array(m)


def run_hires_sim(mode: str, x0, y0, vx0, vy0, m, base_ng: int, n_steps: int = 85, dt: float = 0.009):
    """Run DKD symplectic N-body evolution against 2048^2 ground truth."""
    G_eff = 1.0
    nc_sr = max(4, round(18 * base_ng / 32))
    # Cell capacity scaled generously for collapsed high-res halo cores
    max_per_cell = {128: 96, 256: 64, 512: 40, 1024: 28}.get(base_ng, 64)
    amp_sr = 11000.0 * (nc_sr / 18.0) ** 2

    @jax.jit
    def step(st):
        x, y, vx, vy = st
        x_m = (x + 0.5 * dt * vx) % 1.0
        y_m = (y + 0.5 * dt * vy) % 1.0
        max_occ = jnp.array(0, dtype=jnp.int32)
        if mode == "highres":
            ax, ay = pm_accel(x_m, y_m, m, ng=2048, G_eff=G_eff, smooth=1.5 / 2048.0)
        elif mode == "coarse":
            ax, ay = pm_accel(x_m, y_m, m, ng=base_ng, G_eff=G_eff, smooth=1.2 / base_ng)
        elif mode == "neural_p3m":
            ax_pm, ay_pm = pm_accel(
                x_m, y_m, m, ng=base_ng, G_eff=G_eff, smooth=0.65 / base_ng, deconvolve=True
            )
            ax_sr, ay_sr, max_occ = sr_neural_accel(
                x_m, y_m, m, nc=nc_sr, amp=amp_sr, max_per_cell=max_per_cell
            )
            ax, ay = ax_pm + ax_sr, ay_pm + ay_sr
        else:
            raise ValueError(mode)
        vx_n = vx + dt * ax
        vy_n = vy + dt * ay
        x_n = (x_m + 0.5 * dt * vx_n) % 1.0
        y_n = (y_m + 0.5 * dt * vy_n) % 1.0
        return (x_n, y_n, vx_n, vy_n), max_occ

    # Warmup JIT
    st = (x0, y0, vx0, vy0)
    st, _ = step(st)
    jax.block_until_ready(st[0])

    # Timed run
    st = (x0, y0, vx0, vy0)
    p0 = (float(jnp.sum(m * vx0)), float(jnp.sum(m * vy0)))
    peak_occ = 0
    t0 = time.perf_counter()
    for _ in range(n_steps):
        st, occ = step(st)
        if mode == "neural_p3m":
            peak_occ = max(peak_occ, int(occ))
    jax.block_until_ready(st[0])
    elapsed = time.perf_counter() - t0
    if mode == "neural_p3m" and peak_occ > max_per_cell:
        raise RuntimeError(f"Cell capacity exceeded for base_ng={base_ng}: peak_occ={peak_occ} > {max_per_cell}")
    pf = (float(jnp.sum(m * st[2])), float(jnp.sum(m * st[3])))
    dp = float(np.hypot(pf[0] - p0[0], pf[1] - p0[1]))
    return st, elapsed, dp, peak_occ


def main():
    x0, y0, vx0, vy0, m = make_hires_ics(n_side=128, seed=42)
    print(f"Running high-res 2048^2 convergence study (N={len(x0)} particles, 85 DKD steps)...")

    st_hi, t_hi, dp_hi, _ = run_hires_sim("highres", x0, y0, vx0, vy0, m, base_ng=2048)
    print(f"  Reference PM (2048^2): {t_hi*1e3:6.1f} ms  |dP|={dp_hi:.2e}")

    # Deposit onto 1024^2 diagnostic grid to probe k/2pi up to ~450
    rho_hi = np.asarray(cic_deposit(st_hi[0], st_hi[1], m, 1024))
    kc, pk_hi = radial_power_spectrum(rho_hi, n_bins=36)
    k_cyc = kc / (2.0 * np.pi)
    vis_hi = gaussian_filter(rho_hi, sigma=4.2, mode="wrap")

    resolutions = [128, 256, 512, 1024]
    results = {}
    for ng in resolutions:
        st_co, t_co, dp_co, _ = run_hires_sim("coarse", x0, y0, vx0, vy0, m, base_ng=ng)
        st_nn, t_nn, dp_nn, occ = run_hires_sim("neural_p3m", x0, y0, vx0, vy0, m, base_ng=ng)
        rho_co = np.asarray(cic_deposit(st_co[0], st_co[1], m, 1024))
        rho_nn = np.asarray(cic_deposit(st_nn[0], st_nn[1], m, 1024))
        _, pk_co = radial_power_spectrum(rho_co, n_bins=36)
        _, pk_nn = radial_power_spectrum(rho_nn, n_bins=36)
        err_co = 100.0 * float(np.mean(np.abs(pk_co - pk_hi) / pk_hi))
        err_nn = 100.0 * float(np.mean(np.abs(pk_nn - pk_hi) / pk_hi))
        results[ng] = {
            "pk_co": pk_co,
            "pk_nn": pk_nn,
            "err_co": err_co,
            "err_nn": err_nn,
            "vis_co": gaussian_filter(rho_co, sigma=4.2, mode="wrap"),
            "vis_nn": gaussian_filter(rho_nn, sigma=4.2, mode="wrap"),
            "t_co": t_co,
            "t_nn": t_nn,
            "dp_nn": dp_nn,
            "occ": occ,
        }
        print(
            f"  N_g={ng:4d}^2 (occ={occ:2d}): Coarse={err_co:5.2f}% -> Neural-P3M={err_nn:5.2f}% "
            f"({err_co / max(err_nn, 1e-6):.1f}x better) | t_nn={t_nn*1e3:5.1f} ms | |dP|={dp_nn:.2e}"
        )

    # ------------------------------------------------------------------
    # Build 2-row figure:
    #   Top row:    4 zoomed [0.25, 0.75]^2 density maps showing subhalos
    #               (128^2 Coarse, 128^2 Neural-P3M, 256^2 Neural-P3M, 2048^2 Ref)
    #   Bottom row: Power spectra P(k) (left) + Resolution convergence (right)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(14.4, 7.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1.0])

    # Zoomed crop [0.25, 0.75] x [0.25, 0.75] on the 1024^2 density grid -> indices [256:768]
    sl = slice(256, 768)
    vmin, vmax = -0.35, 1.35
    panels = [
        (results[128]["vis_co"][sl, sl], f"1a. Coarse PM ($128^2$, zoom)\n$P(k)$ err: {results[128]['err_co']:.1f}%"),
        (results[128]["vis_nn"][sl, sl], f"1b. Neural-P³M ($128^2 + g_\\theta$, zoom)\n$P(k)$ err: {results[128]['err_nn']:.1f}% ({results[128]['err_co']/results[128]['err_nn']:.1f}× better)"),
        (results[256]["vis_nn"][sl, sl], f"1c. Neural-P³M ($256^2 + g_\\theta$, zoom)\n$P(k)$ err: {results[256]['err_nn']:.1f}% (Coarse: {results[256]['err_co']:.1f}%)"),
        (vis_hi[sl, sl], "1d. High-Res Reference ($2048^2$, zoom)\nground truth"),
    ]
    for col, (vis, title) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col])
        im = ax.imshow(
            np.log10(np.maximum(vis, 0.1)).T,
            origin="lower",
            extent=[0.25, 0.75, 0.25, 0.75],
            cmap="inferno",
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(title, fontsize=9.6)
        ax.set_xlabel("$x / L$")
        if col == 0:
            ax.set_ylabel("$y / L$")
        if col == 3:
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cb.set_label("$\\log_{10}(\\rho / \\bar{\\rho})$")

    # Bottom-left: Power Spectra P(k) across 128, 256, 512, 1024 vs 2048
    ax_p = fig.add_subplot(gs[1, 0:2])
    colors = {128: "#9333ea", 256: "#f97316", 512: "#0ea5e9", 1024: "#10b981"}
    ax_p.loglog(k_cyc, pk_hi, "k-", lw=2.5, label="Reference PM ($2048^2$)", zorder=6)
    for ng in resolutions:
        c = colors[ng]
        ax_p.loglog(k_cyc, results[ng]["pk_nn"], "-", color=c, lw=1.8, label=f"Neural-P³M (${ng}^2 + g_\\theta$)")
        ax_p.loglog(k_cyc, results[ng]["pk_co"], ":", color=c, lw=1.5, alpha=0.85, label=f"Coarse PM (${ng}^2$)")
    ax_p.set_title("2. Matter Power Spectra $P(k)$ vs. $2048^2$ Reference (Zero Retraining)")
    ax_p.set_xlabel("Wavenumber $k / 2\\pi$")
    ax_p.set_ylabel("$P(k)$")
    ax_p.legend(loc="lower left", ncol=2, fontsize=7.6)
    ax_p.grid(alpha=0.25, which="both")

    # Bottom-right: Log-log Resolution Convergence
    ax_c = fig.add_subplot(gs[1, 2:4])
    ngs = np.array(resolutions, dtype=float)
    errs_co = np.array([results[ng]["err_co"] for ng in resolutions])
    errs_nn = np.array([results[ng]["err_nn"] for ng in resolutions])

    slope_co = -float(np.polyfit(np.log(ngs), np.log(np.maximum(errs_co, 1e-3)), 1)[0])
    slope_nn = -float(np.polyfit(np.log(ngs), np.log(np.maximum(errs_nn, 1e-3)), 1)[0])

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
    ax_c.set_ylim(max(0.05, min(errs_nn.min(), errs_co.min()) * 0.4), max(errs_co.max() * 2.2, 50))
    ax_c.set_title("3. High-Res Convergence vs. $2048^2$ Ground Truth (Same Lean-Certified $g_\\theta$)")
    ax_c.set_xlabel("Base PM Mesh Resolution $N_g^2$")
    ax_c.set_ylabel("Mean Relative $P(k)$ Error (%)")
    ax_c.legend(loc="upper right")
    ax_c.grid(alpha=0.25, which="both")

    fig.suptitle(
        "High-Resolution Convergence ($128^2 \\to 1024^2$ vs. $2048^2$ Ground Truth, Same Lean-Certified $g_\\theta$)",
        fontsize=12.2,
        fontweight="bold",
    )
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, dpi=220)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()

"""3D Cosmological Structure-Formation N-Body Benchmark:
Coarse PM vs. Certified Neural-P3M (same Lean-certified g_theta, zero retraining)
across base resolutions 16^3, 32^3, 64^3 against a 256^3 High-Res PM ground truth.

Uses exact analytical 3D gravity scaling:
  r_cut ~ 1.78 / N_g,   amp_sr = 75.0 * G / r_cut^3 ~ N_g^3.

Generates:
  examples/cosmology/figures/neural_nbody_3d.png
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
from neural_nbody import _sr_kernel  # noqa: E402

OUT_PATH = os.path.join(os.path.dirname(__file__), "figures", "neural_nbody_3d.png")

plt.rcParams.update(
    {
        "font.size": 9.8,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.8,
        "legend.fontsize": 8.0,
        "figure.dpi": 220,
    }
)


# ---------------------------------------------------------------------------
# 1. 3D Periodic CIC Particle-Mesh (PM) Poisson Solver in JAX (rfftn)
# ---------------------------------------------------------------------------


def cic_deposit_3d(x, y, z, m, ng: int):
    """3D Cloud-in-Cell mass deposit onto an (ng, ng, ng) periodic mesh."""
    gx = (x % 1.0) * ng
    gy = (y % 1.0) * ng
    gz = (z % 1.0) * ng
    ix = jnp.floor(gx).astype(jnp.int32) % ng
    iy = jnp.floor(gy).astype(jnp.int32) % ng
    iz = jnp.floor(gz).astype(jnp.int32) % ng
    fx = gx - jnp.floor(gx)
    fy = gy - jnp.floor(gy)
    fz = gz - jnp.floor(gz)
    ix1 = (ix + 1) % ng
    iy1 = (iy + 1) % ng
    iz1 = (iz + 1) % ng

    rho = jnp.zeros((ng, ng, ng), dtype=x.dtype)
    for dx, wx in ((ix, 1.0 - fx), (ix1, fx)):
        for dy, wy in ((iy, 1.0 - fy), (iy1, fy)):
            for dz, wz in ((iz, 1.0 - fz), (iz1, fz)):
                rho = rho.at[dx, dy, dz].add(m * wx * wy * wz)
    return rho * (ng**3)


def cic_interp_3d(field, x, y, z, ng: int):
    """3D Trilinear CIC interpolation from (ng, ng, ng) mesh to particles."""
    gx = (x % 1.0) * ng
    gy = (y % 1.0) * ng
    gz = (z % 1.0) * ng
    ix = jnp.floor(gx).astype(jnp.int32) % ng
    iy = jnp.floor(gy).astype(jnp.int32) % ng
    iz = jnp.floor(gz).astype(jnp.int32) % ng
    fx = gx - jnp.floor(gx)
    fy = gy - jnp.floor(gy)
    fz = gz - jnp.floor(gz)
    ix1 = (ix + 1) % ng
    iy1 = (iy + 1) % ng
    iz1 = (iz + 1) % ng

    out = jnp.zeros_like(x)
    for dx, wx in ((ix, 1.0 - fx), (ix1, fx)):
        for dy, wy in ((iy, 1.0 - fy), (iy1, fy)):
            for dz, wz in ((iz, 1.0 - fz), (iz1, fz)):
                out = out + field[dx, dy, dz] * wx * wy * wz
    return out


def pm_accel_3d(x, y, z, m, ng: int, G_eff: float = 1.0, smooth: float = 0.0, deconvolve: bool = False):
    """Solve periodic 3D Poisson nabla^2 Phi = 4 pi G (rho - rho_bar) via real FFT."""
    rho = cic_deposit_3d(x, y, z, m, ng)
    delta = rho - jnp.mean(rho)
    k1 = 2.0 * jnp.pi * jnp.fft.fftfreq(ng, d=1.0 / ng)
    kr = 2.0 * jnp.pi * jnp.fft.rfftfreq(ng, d=1.0 / ng)
    kx, ky, kz = jnp.meshgrid(k1, k1, kr, indexing="ij")
    k2 = kx**2 + ky**2 + kz**2
    k2_safe = jnp.where(k2 == 0.0, 1.0, k2)
    win = jnp.exp(-0.5 * (smooth**2) * k2) if smooth > 0.0 else 1.0
    if deconvolve:
        wx = jnp.sinc(kx / (2.0 * jnp.pi * ng))
        wy = jnp.sinc(ky / (2.0 * jnp.pi * ng))
        wz = jnp.sinc(kz / (2.0 * jnp.pi * ng))
        win = win / jnp.maximum((wx * wy * wz) ** 4, 0.25)
    phi_k = -(4.0 * jnp.pi * G_eff) * jnp.fft.rfftn(delta) * win / k2_safe
    phi_k = phi_k.at[0, 0, 0].set(0.0)
    ax_g = jnp.fft.irfftn(-1j * kx * phi_k, s=(ng, ng, ng))
    ay_g = jnp.fft.irfftn(-1j * ky * phi_k, s=(ng, ng, ng))
    az_g = jnp.fft.irfftn(-1j * kz * phi_k, s=(ng, ng, ng))
    return (
        cic_interp_3d(ax_g, x, y, z, ng),
        cic_interp_3d(ay_g, x, y, z, ng),
        cic_interp_3d(az_g, x, y, z, ng),
    )


# 27 periodic neighbor cell offsets in 3D
_NB3 = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=np.int32)
_NB3_DX = jnp.array(_NB3[:, 0])
_NB3_DY = jnp.array(_NB3[:, 1])
_NB3_DZ = jnp.array(_NB3[:, 2])


def sr_neural_accel_3d(x, y, z, m, nc: int, amp: float, max_per_cell: int):
    """Exact 3D cell-list short-range acceleration with our Lean-certified g_theta(s)."""
    n = x.shape[0]
    r_cut = 1.0 / nc
    cx = jnp.floor((x % 1.0) * nc).astype(jnp.int32) % nc
    cy = jnp.floor((y % 1.0) * nc).astype(jnp.int32) % nc
    cz = jnp.floor((z % 1.0) * nc).astype(jnp.int32) % nc
    cid = (cx * nc + cy) * nc + cz
    order = jnp.argsort(cid)
    cid_s = cid[order]
    xs, ys, zs, ms = x[order], y[order], z[order], m[order]
    counts = jnp.bincount(cid_s, length=nc**3)
    starts = jnp.cumsum(counts) - counts
    slot = jnp.minimum(jnp.arange(n) - starts[cid_s], max_per_cell - 1)
    max_occ = jnp.max(counts)

    cell_x = jnp.zeros((nc**3, max_per_cell), dtype=x.dtype).at[cid_s, slot].set(xs)
    cell_y = jnp.zeros((nc**3, max_per_cell), dtype=y.dtype).at[cid_s, slot].set(ys)
    cell_z = jnp.zeros((nc**3, max_per_cell), dtype=z.dtype).at[cid_s, slot].set(zs)
    cell_m = jnp.zeros((nc**3, max_per_cell), dtype=m.dtype).at[cid_s, slot].set(ms)

    ncx = (cx[:, None] + _NB3_DX[None, :]) % nc
    ncy = (cy[:, None] + _NB3_DY[None, :]) % nc
    ncz = (cz[:, None] + _NB3_DZ[None, :]) % nc
    ncid = (ncx * nc + ncy) * nc + ncz

    nx = cell_x[ncid].reshape(n, 27 * max_per_cell)
    ny = cell_y[ncid].reshape(n, 27 * max_per_cell)
    nz = cell_z[ncid].reshape(n, 27 * max_per_cell)
    nm = cell_m[ncid].reshape(n, 27 * max_per_cell)

    dx = x[:, None] - nx
    dy = y[:, None] - ny
    dz = z[:, None] - nz
    dx = dx - jnp.round(dx)
    dy = dy - jnp.round(dy)
    dz = dz - jnp.round(dz)
    s = (dx**2 + dy**2 + dz**2) / (r_cut**2)
    g = jnp.where(s < 1.0, _sr_kernel(jnp.minimum(s, 1.0)), 0.0)
    w = nm * g
    return (
        -amp * jnp.sum(w * dx, axis=1),
        -amp * jnp.sum(w * dy, axis=1),
        -amp * jnp.sum(w * dz, axis=1),
        max_occ,
    )


def make_zeldovich_ics_3d(n_side: int = 24, seed: int = 42):
    """3D cosmological Zel'dovich Gaussian random field initial conditions."""
    rng = np.random.default_rng(seed)
    ng = 64
    k1 = 2.0 * np.pi * np.fft.fftfreq(ng, d=1.0 / ng)
    kx, ky, kz = np.meshgrid(k1, k1, k1, indexing="ij")
    k = np.sqrt(kx**2 + ky**2 + kz**2)
    ks = np.where(k == 0.0, 1.0, k)
    Pk = (ks ** (-1.5)) * np.exp(-0.5 * (k / (2.0 * np.pi * 18.0)) ** 2)
    Pk[0, 0, 0] = 0.0
    dk = np.fft.fftn(rng.normal(size=(ng, ng, ng))) * np.sqrt(Pk)
    dk *= 0.35 / np.std(np.real(np.fft.ifftn(dk)))
    px_g = np.real(np.fft.ifftn(1j * kx * dk / (ks**2)))
    py_g = np.real(np.fft.ifftn(1j * ky * dk / (ks**2)))
    pz_g = np.real(np.fft.ifftn(1j * kz * dk / (ks**2)))

    q1 = (np.arange(n_side) + 0.5) / n_side
    qx, qy, qz = [a.ravel() for a in np.meshgrid(q1, q1, q1, indexing="ij")]
    px = np.asarray(cic_interp_3d(jnp.array(px_g), jnp.array(qx), jnp.array(qy), jnp.array(qz), ng))
    py = np.asarray(cic_interp_3d(jnp.array(py_g), jnp.array(qx), jnp.array(qy), jnp.array(qz), ng))
    pz = np.asarray(cic_interp_3d(jnp.array(pz_g), jnp.array(qx), jnp.array(qy), jnp.array(qz), ng))
    x0 = (qx + px) % 1.0
    y0 = (qy + py) % 1.0
    z0 = (qz + pz) % 1.0
    vx0 = px * 0.6
    vy0 = py * 0.6
    vz0 = pz * 0.6
    vx0 -= vx0.mean()
    vy0 -= vy0.mean()
    vz0 -= vz0.mean()
    m = np.full_like(x0, 1.0 / len(x0))
    return (
        jnp.array(x0),
        jnp.array(y0),
        jnp.array(z0),
        jnp.array(vx0),
        jnp.array(vy0),
        jnp.array(vz0),
        jnp.array(m),
    )


def radial_pk_3d(rho, n_bins: int = 24):
    """Isotropically averaged 3D matter power spectrum P(k)."""
    ng = rho.shape[0]
    delta = rho / np.mean(rho) - 1.0
    dk = np.fft.rfftn(delta) / (ng**3)
    p3d = np.abs(dk) ** 2
    k1 = 2.0 * np.pi * np.fft.fftfreq(ng, d=1.0 / ng)
    kr = 2.0 * np.pi * np.fft.rfftfreq(ng, d=1.0 / ng)
    kx, ky, kz = np.meshgrid(k1, k1, kr, indexing="ij")
    kmag = np.sqrt(kx**2 + ky**2 + kz**2)
    k_edges = np.geomspace(2.0 * np.pi * 1.0, 2.0 * np.pi * (ng / 2.2), n_bins + 1)
    kc, pk = [], []
    for i in range(n_bins):
        mask = (kmag >= k_edges[i]) & (kmag < k_edges[i + 1])
        if np.any(mask):
            kc.append(float(np.mean(kmag[mask])))
            pk.append(float(np.mean(p3d[mask])))
    return np.array(kc), np.array(pk)


def run_sim_3d(mode: str, x0, y0, z0, vx0, vy0, vz0, m, base_ng: int = 32, n_steps: int = 45, dt: float = 0.015):
    """Run 3D symplectic DKD N-body evolution for mode in {'highres', 'coarse', 'neural_p3m'}."""
    G_eff = 1.0
    nc_sr = max(4, round(18 * base_ng / 32))
    # Analytical 3D Newtonian scaling: F ~ G m / r^3 * r => amp ~ G / r_cut^3 ~ nc_sr^3
    amp_sr = 75.0 * (nc_sr**3)
    max_per_cell = {16: 260, 32: 100, 64: 56}.get(base_ng, 96)

    @jax.jit
    def step(st):
        x, y, z, vx, vy, vz = st
        xm = (x + 0.5 * dt * vx) % 1.0
        ym = (y + 0.5 * dt * vy) % 1.0
        zm = (z + 0.5 * dt * vz) % 1.0
        occ = jnp.array(0, dtype=jnp.int32)
        if mode == "highres":
            ax, ay, az = pm_accel_3d(xm, ym, zm, m, ng=256, G_eff=G_eff, smooth=1.5 / 256.0)
        elif mode == "coarse":
            ax, ay, az = pm_accel_3d(xm, ym, zm, m, ng=base_ng, G_eff=G_eff, smooth=1.2 / base_ng)
        elif mode == "neural_p3m":
            ax1, ay1, az1 = pm_accel_3d(
                xm, ym, zm, m, ng=base_ng, G_eff=G_eff, smooth=0.65 / base_ng, deconvolve=True
            )
            ax2, ay2, az2, occ = sr_neural_accel_3d(
                xm, ym, zm, m, nc=nc_sr, amp=amp_sr, max_per_cell=max_per_cell
            )
            ax, ay, az = ax1 + ax2, ay1 + ay2, az1 + az2
        else:
            raise ValueError(mode)
        vxn = vx + dt * ax
        vyn = vy + dt * ay
        vzn = vz + dt * az
        xn = (xm + 0.5 * dt * vxn) % 1.0
        yn = (ym + 0.5 * dt * vyn) % 1.0
        zn = (zm + 0.5 * dt * vzn) % 1.0
        return (xn, yn, zn, vxn, vyn, vzn), occ

    # Warmup JIT
    st = (x0, y0, z0, vx0, vy0, vz0)
    st, _ = step(st)
    jax.block_until_ready(st[0])

    # Timed run
    st = (x0, y0, z0, vx0, vy0, vz0)
    p0 = np.array([float(jnp.sum(m * vx0)), float(jnp.sum(m * vy0)), float(jnp.sum(m * vz0))])
    peak_occ = 0
    t0 = time.perf_counter()
    for _ in range(n_steps):
        st, occ = step(st)
        if mode == "neural_p3m":
            peak_occ = max(peak_occ, int(occ))
    jax.block_until_ready(st[0])
    elapsed = time.perf_counter() - t0
    if mode == "neural_p3m" and peak_occ > max_per_cell:
        raise RuntimeError(f"3D cell capacity exceeded for base_ng={base_ng}: peak_occ={peak_occ} > {max_per_cell}")
    pf = np.array([float(jnp.sum(m * st[3])), float(jnp.sum(m * st[4])), float(jnp.sum(m * st[5]))])
    dp = float(np.linalg.norm(pf - p0))
    return st, elapsed, dp, peak_occ


def project_slab(rho_3d):
    """Project a 30%-box-thick slab along z for smooth, continuous 3D cosmic-web rendering."""
    ng = rho_3d.shape[2]
    slab = np.mean(rho_3d[:, :, int(0.20 * ng) : int(0.50 * ng)], axis=2)
    return gaussian_filter(slab, sigma=1.5, mode="wrap")


def main():
    x0, y0, z0, vx0, vy0, vz0, m = make_zeldovich_ics_3d(n_side=32, seed=42)
    print(f"Running 3D cosmological N-body (N={len(x0)} = 32^3 particles, 45 DKD steps, ref=256^3)...")

    st_hi, t_hi, dp_hi, _ = run_sim_3d("highres", x0, y0, z0, vx0, vy0, vz0, m, base_ng=256)
    print(f"  High-Res PM (256^3):   {t_hi*1e3:6.1f} ms  |dP|={dp_hi:.2e}")
    rho_hi = np.asarray(cic_deposit_3d(st_hi[0], st_hi[1], st_hi[2], m, 96))
    kc, pk_hi = radial_pk_3d(rho_hi)
    k_cyc = kc / (2.0 * np.pi)
    vis_hi = project_slab(rho_hi)

    resolutions = [16, 32, 64]
    results = {}
    for ng in resolutions:
        st_co, t_co, dp_co, _ = run_sim_3d("coarse", x0, y0, z0, vx0, vy0, vz0, m, base_ng=ng)
        st_nn, t_nn, dp_nn, occ = run_sim_3d("neural_p3m", x0, y0, z0, vx0, vy0, vz0, m, base_ng=ng)
        rho_co = np.asarray(cic_deposit_3d(st_co[0], st_co[1], st_co[2], m, 96))
        rho_nn = np.asarray(cic_deposit_3d(st_nn[0], st_nn[1], st_nn[2], m, 96))
        _, pk_co = radial_pk_3d(rho_co)
        _, pk_nn = radial_pk_3d(rho_nn)
        err_co = 100.0 * float(np.mean(np.abs(pk_co - pk_hi) / pk_hi))
        err_nn = 100.0 * float(np.mean(np.abs(pk_nn - pk_hi) / pk_hi))
        results[ng] = {
            "pk_co": pk_co,
            "pk_nn": pk_nn,
            "err_co": err_co,
            "err_nn": err_nn,
            "vis_co": project_slab(rho_co),
            "vis_nn": project_slab(rho_nn),
            "t_co": t_co,
            "t_nn": t_nn,
            "dp_nn": dp_nn,
            "occ": occ,
        }
        print(
            f"  N_g={ng:2d}^3 (occ={occ:3d}): Coarse={err_co:5.1f}% -> Neural-P3M={err_nn:5.1f}% "
            f"({err_co/err_nn:.1f}x better) | t_nn={t_nn*1e3:5.1f} ms ({t_hi/t_nn:.1f}x faster vs 256^3) | |dP|={dp_nn:.2e}"
        )

    # ------------------------------------------------------------------
    # Build 2-row 3D figure:
    #   Top row:    4 projected 3D cosmic-web slabs (32^3 Coarse, 32^3 Neural, 64^3 Neural, 256^3 Ref)
    #   Bottom row: 3D Power spectra P(k) (left) + 3D Convergence & Speedup (right)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(14.4, 7.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1.0])

    vmin, vmax = -0.35, 1.15
    panels = [
        (
            results[32]["vis_co"],
            f"1a. 3D Coarse PM ($32^3$)\n{results[32]['t_co']*1e3:.0f} ms — $P(k)$ err: {results[32]['err_co']:.1f}%",
        ),
        (
            results[32]["vis_nn"],
            f"1b. 3D Neural-P³M ($32^3 + g_\\theta$)\n{results[32]['t_nn']*1e3:.0f} ms, 512× fewer cells ($P(k)$: {results[32]['err_nn']:.1f}%)",
        ),
        (
            results[64]["vis_nn"],
            f"1c. 3D Neural-P³M ($64^3 + g_\\theta$)\n{results[64]['t_nn']*1e3:.0f} ms, 64× fewer cells ($P(k)$: {results[64]['err_nn']:.1f}%)",
        ),
        (vis_hi, f"1d. 3D High-Res Reference ($256^3$)\n{t_hi*1e3:.0f} ms — ground truth"),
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
        ax.set_title(title, fontsize=9.3)
        ax.set_xlabel("$x / L$")
        if col == 0:
            ax.set_ylabel("$y / L$  (projected $\\Delta z = 0.30L$)")
        if col == 3:
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cb.set_label("$\\log_{10}(\\rho / \\bar{\\rho})$")

    # Bottom-left: 3D Power Spectra P(k)
    ax_p = fig.add_subplot(gs[1, 0:2])
    colors = {16: "#9333ea", 32: "#f97316", 64: "#0ea5e9"}
    ax_p.loglog(k_cyc, pk_hi, "k-", lw=2.5, label="3D Reference PM ($256^3$)", zorder=6)
    for ng in resolutions:
        c = colors[ng]
        ax_p.loglog(k_cyc, results[ng]["pk_nn"], "-", color=c, lw=1.9, label=f"3D Neural-P³M (${ng}^3 + g_\\theta$)")
        ax_p.loglog(k_cyc, results[ng]["pk_co"], ":", color=c, lw=1.5, alpha=0.85, label=f"3D Coarse PM (${ng}^3$)")
    ax_p.set_title("2. 3D Matter Power Spectra $P(k)$ vs. $256^3$ Reference (Same Lean-Certified $g_\\theta$)")
    ax_p.set_xlabel("Wavenumber $k / 2\\pi$")
    ax_p.set_ylabel("$P(k)$")
    ax_p.legend(loc="lower left", ncol=2, fontsize=7.8)
    ax_p.grid(alpha=0.25, which="both")

    # Bottom-right: 3D Resolution Convergence & Speedup
    ax_c = fig.add_subplot(gs[1, 2:4])
    ngs = np.array(resolutions, dtype=float)
    errs_co = np.array([results[ng]["err_co"] for ng in resolutions])
    errs_nn = np.array([results[ng]["err_nn"] for ng in resolutions])

    ax_c.loglog(ngs, errs_co, "o--", color="#3b82f6", lw=2.0, ms=7.0, label="3D Coarse PM")
    ax_c.loglog(ngs, errs_nn, "s-", color="#f97316", lw=2.4, ms=7.5, label="3D Certified Neural-P³M (zero retraining)")
    for ng, eco, enn in zip(resolutions, errs_co, errs_nn):
        sp = t_hi / results[ng]["t_nn"]
        ax_c.annotate(
            f"{eco:.1f}%",
            (ng, eco),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.3,
            color="#1d4ed8",
        )
        lbl = f"{enn:.1f}%\n({eco / enn:.1f}× better)"
        ax_c.annotate(
            lbl,
            (ng, enn),
            textcoords="offset points",
            xytext=(0, -24),
            ha="center",
            fontsize=8.0,
            fontweight="bold",
            color="#c2410c",
        )

    ax_c.set_xticks(resolutions)
    ax_c.set_xticklabels([f"${ng}^3$" for ng in resolutions])
    ax_c.minorticks_off()
    ax_c.set_xlim(13.5, 76)
    ax_c.set_ylim(1.0, 180)
    ax_c.set_title("3. 3D Scale-Invariant Convergence & Runtime vs. $256^3$ Ground Truth")
    ax_c.set_xlabel("Base 3D PM Mesh Resolution $N_g^3$")
    ax_c.set_ylabel("Mean Relative 3D $P(k)$ Error (%)")
    ax_c.legend(loc="upper right")
    ax_c.grid(alpha=0.25, which="both")
    ax_c.text(
        0.03,
        0.06,
        f"45 DKD steps ($N=32^3$):  $64^3+g_\\theta$ = {results[64]['t_nn']*1e3:.0f} ms  vs.  $256^3$ Ref = {t_hi*1e3:.0f} ms\n"
        f"(64× less mesh memory; $|\\Delta \\mathbf{{P}}| = {results[64]['dp_nn']:.1e}$)",
        transform=ax_c.transAxes,
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#94a3b8", lw=0.9),
    )

    fig.suptitle(
        "3D Certified Neural-P³M Cosmological N-Body ($16^3 \\to 64^3$ vs. $256^3$ Ground Truth, Zero Retraining)",
        fontsize=12.2,
        fontweight="bold",
    )
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, dpi=220)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()

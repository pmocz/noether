"""Figures: DNS against 64-cell simulations with no closure, Smagorinsky and the certified one.

Nothing is picked by eye. The weights are those of seed 3, whose certified closure has the median
error of the five in ``burgers_les.json``, and the flow shown is the one of the 32 unseen test
flows on which that closure has its (upper) median error.

    python examples/turbulence/_plot_burgers_les.py        # about two minutes
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))

import _run_burgers_les as run  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

OUT = pathlib.Path(__file__).parent / "figures"
SEED, N, COUNT = 3, run.N, 50
INK, MUTED, GRID, DNS = "#191919", "#666666", "#e6e6e6", "#a8a8a8"
COLOR = {"none": "#00b894", "smagorinsky": "#f47230", "certified": "#257de0"}
LABEL = {"none": "No closure", "smagorinsky": "Smagorinsky, fitted",
         "certified": "Certified neural net"}
# What each run solves, and what `noether check` proves of `closure` and `les_step`.
EQUATION = {
    "none": r"$u_t + (u^2/2)_x = \nu\,u_{xx}$",
    "smagorinsky": "$u_t + (u^2/2)_x = \\nu\\,u_{xx} + \\tau_x$\n"
    "$\\tau = C\\,|\\Delta u|\\;\\Delta u$",
    "certified": "$u_t + (u^2/2)_x = \\nu\\,u_{xx} + \\tau_x$\n"
    "$\\tau = |\\mathrm{NN}(\\Delta u_-, \\Delta u, \\Delta u_+)|\\;\\Delta u$\n"
    "NN: ReLU network, no biases",
}
PROVED = (  # x, y in the panel
    (0.03, 0.175, "@noether.prove, for any weights:"),
    (0.03, 0.135, "✓ momentum conserved"),
    (0.03, 0.095, "✓ energy never grows"),
    (0.03, 0.055, "✓ mirror symmetric"),
    (0.44, 0.135, "✓ Galilean invariant"),
    (0.44, 0.095, "✓ homogeneous, degree 2"),
)
X = (np.arange(N) + 0.5) / N

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#c4c4c4",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 10.5, "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2, "savefig.dpi": 160,
})


def dns(u0, cells, amplitude):
    """The full solution at every snapshot, (time, batch, cell)."""
    snap = run.SNAP / amplitude
    per = int(np.ceil(snap / (0.25 / cells / (3.0 * amplitude))))
    out = run.snapshots("none", jnp.zeros(()), u0, cells, run.NU, snap / per, per, COUNT)
    return jnp.concatenate([u0[None], out])


def les(models, u0, amplitude):
    """The three coarse runs from the same averaged initial state."""
    snap, out = run.SNAP / amplitude, {}
    for name in ("none", "smagorinsky"):
        out[name] = run.snapshots(
            name, models[name], u0, N, run.NU, snap / run.PER, run.PER, COUNT
        )
    out["certified"], done = run.certified_snapshots(
        models["certified"], u0, N, run.NU, snap, run.PER, COUNT
    )
    assert bool(jnp.all(done))
    return {k: np.asarray(jnp.concatenate([u0[None], v])) for k, v in out.items()}


def error(a, ref):
    return np.sqrt(((a - ref) ** 2).mean(-1) / (ref**2).mean(-1))


def simulate():
    keys = jax.random.split(jax.random.PRNGKey(SEED), 8)
    data = run.reference(keys[0], 64, N, 50)
    models = {name: run.train(name, data, keys[1]) for name in COLOR}

    fine = np.asarray(dns(run.initial(keys[2], 32, 4096), 4096, 1.0))
    ref = np.asarray(run.restrict(fine, N))
    coarse = les(models, jnp.asarray(ref[0]), 1.0)
    order = np.argsort(error(coarse["certified"], ref).mean(0))
    flow = int(order[len(order) // 2])

    # The same flow ten times faster. Its shocks are ten times thinner: 16384 cells resolve them.
    fast = np.asarray(dns(run.initial(keys[2], 32, 16384, 10.0)[flow : flow + 1], 16384, 10.0))
    fast_ref = np.asarray(run.restrict(fast, N))
    fast_les = les(models, jnp.asarray(fast_ref[0]), 10.0)
    for title, r, c in (("32 flows", ref, coarse), ("flow shown", ref[:, [flow]],
                        {k: v[:, [flow]] for k, v in coarse.items()}), ("x10", fast_ref, fast_les)):
        print(title, {k: round(float(error(v, r).mean()), 4) for k, v in c.items()})
    print("flow", flow)
    return flow, fine[:, flow], ref, coarse, fast[:, 0], fast_ref, fast_les


def style(ax, **kw):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set(**kw)


def draw_dns(ax, fine):
    return ax.plot((np.arange(fine.size) + 0.5) / fine.size, fine, color=DNS, lw=4,
                   solid_capstyle="round", label=f"DNS, {fine.size} cells")[0]


def snapshots_figure(flow, fine, coarse, fast, fast_les):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharex=True, sharey="row")
    rows = (("Reynolds number as in training", fine, coarse, flow, 1.0),
            ("10× the Reynolds number, never trained on", fast, fast_les, 0, 10.0))
    for row, (title, f, c, b, amplitude) in zip(axes, rows):
        for ax, i in zip(row, (10, 25, 50)):
            draw_dns(ax, f[i])
            for name in ("smagorinsky", "certified"):
                ax.plot(X, c[name][i, b], color=COLOR[name], lw=1.6, marker="o", ms=2.6,
                        label=f"{LABEL[name]}, {N} cells")
            style(ax, xlim=(0, 1), title=f"t = {i * run.SNAP / amplitude:g}")
        row[0].set_ylabel("velocity")
        row[0].text(0, 1.13, title, transform=row[0].transAxes, fontsize=11.5,
                    weight="bold", in_layout=False)
    for ax in axes[1]:
        ax.set_xlabel("x")
    handles, _ = axes[0, 0].get_legend_handles_labels()
    names = ["DNS (4096 and 16384 cells)"] + [f"{LABEL[k]}, {N} cells" for k in list(COLOR)[1:]]
    fig.legend(handles, names, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=3.5)
    fig.savefig(OUT / "les_vs_dns.png")


def statistics_figure(ref, coarse):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1))
    t = np.arange(COUNT + 1) * run.SNAP
    k = np.arange(1, N // 2)
    spec = lambda u: np.asarray(run.spectrum(u[COUNT // 2 :]))[1 : N // 2] / N**2  # noqa: E731
    energy = lambda u: (u**2).mean((1, 2)) / (ref[0] ** 2).mean()  # noqa: E731
    axes[0].plot(t, energy(ref), color=DNS, lw=4, label="DNS, averaged to 64 cells")
    axes[1].loglog(k, spec(ref), color=DNS, lw=4)
    for name, c in COLOR.items():
        axes[0].plot(t, energy(coarse[name]), color=c, lw=1.6, label=LABEL[name])
        axes[1].loglog(k, spec(coarse[name]), color=c, lw=1.6)
        axes[2].semilogy(t[1:], error(coarse[name], ref).mean(1)[1:], color=c, lw=1.6)
    style(axes[0], title="Kinetic energy, relative to the start", xlabel="t", ylim=(0, 1.05))
    style(axes[1], title="Energy spectrum, t = 0.5 to 1", xlabel="wavenumber")
    style(axes[2], title="Relative error against DNS", xlabel="t")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "les_statistics.png")


def space_time_figure(flow, ref, coarse):
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.2), sharex=True, sharey=True,
                             layout="constrained")
    box = dict(extent=(0, 1, 0, COUNT * run.SNAP), origin="lower", aspect="auto", cmap="RdBu_r",
               interpolation="nearest")
    r = ref[:, flow]
    top = np.abs(r).max()
    first = axes[0, 0].imshow(r, vmin=-top, vmax=top, **box)
    axes[0, 0].set_title("DNS, averaged to 64 cells")
    axes[1, 0].axis("off")
    for j, name in enumerate(COLOR, 1):
        u = coarse[name][:, flow]
        axes[0, j].imshow(u, vmin=-top, vmax=top, **box)
        axes[0, j].set_title(LABEL[name])
        second = axes[1, j].imshow(u - r, vmin=-0.4, vmax=0.4, **box)
        axes[1, j].set_title(f"minus DNS: {error(u, r).mean():.1%} error")
        axes[1, j].set_xlabel("x")
    axes[0, 0].set_ylabel("t")
    axes[1, 1].set_ylabel("t")
    axes[1, 1].tick_params(labelleft=True)
    fig.colorbar(first, ax=axes[0], label="velocity", pad=0.01)
    fig.colorbar(second, ax=axes[1], label="difference", pad=0.01, extend="both")
    fig.savefig(OUT / "les_space_time.png")


def animation(flow, fine, ref, coarse):
    # Three framed squares of 4 inches that touch, with room for the labels around them.
    w, h = 12.8, 5.2
    fig, axes = plt.subplots(1, 3, figsize=(w, h), sharey=True, gridspec_kw=dict(
        left=0.6 / w, right=12.6 / w, bottom=0.5 / h, top=4.5 / h, wspace=0))
    lines = []
    for ax, name in zip(axes, COLOR):
        a = draw_dns(ax, fine[0])
        b = ax.plot(X, coarse[name][0, flow], color=COLOR[name], lw=1.6, marker="o", ms=3)[0]
        ax.set(xlim=(0, 1), ylim=(-3, 3), xlabel="x", xticks=(0.2, 0.4, 0.6, 0.8))
        ax.spines[:].set(visible=True, color=INK)
        ax.tick_params(left=ax is axes[0])
        ax.set_title(f"{LABEL[name]}, {N} cells", color=COLOR[name], weight="bold", size=13.5)
        note = ax.text(0.97, 0.025, "error 0.0%", transform=ax.transAxes, ha="right")
        ax.text(0.5, 0.97, EQUATION[name], transform=ax.transAxes, ha="center", va="top",
                size=11.5, linespacing=1.5)
        lines.append((name, a, b, note))
    for x, y, text in PROVED:
        axes[2].text(x, y, text, transform=axes[2].transAxes, size=8.5, color=COLOR["certified"])
    axes[0].set_ylabel("velocity")
    fig.legend(handles=[lines[0][1]], loc="upper right", bbox_to_anchor=(12.7 / w, 1.0))
    clock = fig.text(0.6 / w, 4.9 / h, "t = 0.00", fontsize=12)

    def frame(i):
        i = min(i, COUNT)
        for name, a, b, note in lines:
            a.set_ydata(fine[i])
            b.set_ydata(coarse[name][i, flow])
            e = error(coarse[name][i, flow], ref[i, flow])
            note.set_text(f"error {e:.1%}")
        clock.set_text(f"t = {i * run.SNAP:.2f}")

    FuncAnimation(fig, frame, frames=COUNT + 12).save(
        OUT / "les_vs_dns.gif", writer=PillowWriter(fps=10), dpi=110
    )


def main():
    OUT.mkdir(exist_ok=True)
    flow, fine, ref, coarse, fast, _, fast_les = simulate()
    snapshots_figure(flow, fine, coarse, fast, fast_les)
    statistics_figure(ref, coarse)
    space_time_figure(flow, ref, coarse)
    animation(flow, fine, ref, coarse)


if __name__ == "__main__":
    main()

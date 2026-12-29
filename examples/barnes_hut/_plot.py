"""The animation and its still, from the runs that `_simulate.py` saves.

The galaxy shown is the one of the five that the tree with theta = 1 moves the median distance.

    python examples/barnes_hut/_plot.py /tmp/barnes_hut.npz          # about a minute
"""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

HERE = pathlib.Path(__file__).parent
INK, MUTED, STARS, HALO, FRAME = "#f2f2f2", "#b4bac2", "#cfd8ff", "#59607a", "#4a4f57"
PANELS = (  # theta, title, colour, what it is, what is proved
    ("0.0", "Every pair of stars", "#4dd4ac", "exact pull of each star on each other",
     "@noether.prove, any number of stars:\n✓ momentum conserved\n✓ centre of mass at rest stays put"),
    ("0.7", "Barnes–Hut, θ = 0.7", "#ffb454", "far groups pull as one body", ""),
    ("1.0", "Barnes–Hut, θ = 1", "#ff6b6b", "the same, for closer groups",
     "@noether.prove, one star and a pair in line:\n✓ the push left over is never zero"),
)
HALF = 3.0
BACK = dict(facecolor="black", alpha=0.72, edgecolor="none", pad=2.5)


def main(cache):
    record = json.loads((HERE / "barnes_hut.json").read_text())
    ends = record["moved"]["1.0"]
    seed = int(np.argsort(ends)[len(ends) // 2])
    data = np.load(cache)
    runs = {theta: data[f"{seed}_{theta}"].astype(float) for theta, *_ in PANELS}
    n = record["bodies"] // 2  # the halo, then the disc
    m = np.repeat([0.85, 0.15], n) / n
    centres = {k: np.einsum("i,tij->tj", m, f) for k, f in runs.items()}
    plt.rcParams.update({"font.size": 10, "text.color": INK, "savefig.facecolor": "black"})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.55), facecolor="black")
    fig.subplots_adjust(0.004, 0.006, 0.996, 0.9, wspace=0)
    art = {}
    for ax, (theta, title, color, what, proved) in zip(axes, PANELS):
        ax.set(facecolor="black", xlim=(-HALF, HALF), ylim=(-HALF, HALF), aspect="equal",
               xticks=[], yticks=[])
        for side in ax.spines.values():
            side.set_color(FRAME)
        ax.set_title(title, color=color, fontsize=14, weight="bold", pad=8)
        ax.axhline(0, color=FRAME, lw=0.7, ls=(0, (4, 4)), zorder=0)
        ax.axvline(0, color=FRAME, lw=0.7, ls=(0, (4, 4)), zorder=0)
        label = dict(transform=ax.transAxes, zorder=5)
        ax.text(0.03, 0.955, what, color=MUTED, va="top", fontsize=9.5, bbox=BACK, **label)
        if proved:
            ax.text(0.03, 0.035, proved, va="bottom", fontsize=9.5, linespacing=1.45, bbox=BACK, **label)
        art[theta] = (
            ax.plot([], [], ".", ms=2.2, mew=0, color=HALO)[0],
            ax.plot([], [], ".", ms=3.0, mew=0, color=STARS, alpha=0.9)[0],
            ax.plot([], [], color=color, lw=2, zorder=4)[0],
            ax.plot([], [], "o", ms=7, color=color, mec="black", mew=1, zorder=5)[0],
            ax.text(0.97, 0.955, "", color=color, va="top", ha="right", fontsize=10.5,
                    weight="bold", bbox=BACK, **label),
        )

    def draw(i):
        for theta, (halo, stars, trail, dot, moved) in art.items():
            x, c = runs[theta][i], centres[theta]
            halo.set_data(x[:n, 0], x[:n, 1])
            stars.set_data(x[n:, 0], x[n:, 1])
            trail.set_data(c[: i + 1, 0], c[: i + 1, 1])
            dot.set_data(c[[i], 0], c[[i], 1])
            moved.set_text(f"moved {np.linalg.norm(c[i] - c[0]):.2f}")

    last = record["time"]
    frames = list(range(0, last + 1, 3)) + [last] * 20
    FuncAnimation(fig, draw, frames=frames).save(
        HERE / "figures" / "barnes_hut.gif", PillowWriter(fps=15), dpi=100)
    draw(last)
    fig.savefig(HERE / "figures" / "barnes_hut.png", dpi=160)
    print("galaxy", seed, {k: round(float(np.linalg.norm(c[-1] - c[0])), 3)
                           for k, c in centres.items()})
    for k, f in runs.items():  # where the visible galaxy is, whatever a few escaped stars do
        print(k, "median star at", np.median(f[-1, n:], 0).round(2), "centre", centres[k][-1].round(2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/barnes_hut.npz")

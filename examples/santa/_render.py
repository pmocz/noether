"""Render the video for `santa.py`: python examples/santa/_render.py [out.mp4]

Every present goes where the proved kernel's step, `give`, puts it. The band is one present (the
biggest) tall and starts at the least happy child: the theorem says no stack ever leaves it.
"""

import sys
from pathlib import Path

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon, Rectangle

sys.path.insert(0, str(Path(__file__).parent))
from santa import give, santa  # noqa: E402

NIGHT, SNOW, GOLD, GREEN = "#0b1a33", "#f4f7fb", "#ffd166", "#7bd88f"
WRAP = [("#d64045", "#ffd166"), ("#2a9d5c", "#f4f7fb"), ("#3d7bd9", "#ffd166"),
        ("#8e5bd0", "#f4f7fb"), ("#e07a3f", "#f4f7fb")]
KIDS, FPS, DROP, HOLD, END = 6, 30, 9, 3, 105


def allocate(gifts):
    """The child each present goes to, and everyone's joy after it, from the kernel."""
    joy, who, history = jnp.zeros(KIDS), [], [np.zeros(KIDS)]
    for g in gifts:
        after = give(joy, g)
        who.append(int(np.argmax(np.asarray(after - joy))))
        joy = after
        history.append(np.asarray(joy))
    assert np.array_equal(history[-1], np.asarray(santa(jnp.zeros(KIDS), jnp.asarray(gifts))))
    return who, history


def present(ax, x, y, h, style):
    box, ribbon = style
    ax.add_patch(FancyBboxPatch((x - 0.33, y + 0.06), 0.66, h - 0.12, facecolor=box,
                                boxstyle="round,pad=0,rounding_size=0.06", edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((x - 0.05, y + 0.06), 0.1, h - 0.12, facecolor=ribbon, zorder=4))


def child(ax, x, mood):
    """A face at the foot of a stack; `mood` runs from -1 (least happy) to 1."""
    ax.add_patch(Ellipse((x, -1.75), 0.5, 1.75, facecolor="#ffdcb5", zorder=3))
    for dx in (-0.09, 0.09):
        ax.add_patch(Ellipse((x + dx, -1.6), 0.05, 0.18, facecolor="#3b2a20", zorder=5))
    t = np.linspace(-1, 1, 20)
    ax.plot(x + 0.11 * t, -2.12 + 0.24 * mood * (t**2 - 0.5), color="#3b2a20", lw=2.4, zorder=5)
    ax.add_patch(Polygon([(x - 0.23, -1.2), (x + 0.23, -1.2), (x + 0.2, -0.35)],
                         facecolor="#d64045", zorder=5))
    ax.add_patch(FancyBboxPatch((x - 0.24, -1.33), 0.48, 0.24, facecolor=SNOW, edgecolor="none",
                                boxstyle="round,pad=0,rounding_size=0.05", zorder=6))
    ax.add_patch(Ellipse((x + 0.2, -0.38), 0.12, 0.42, facecolor=SNOW, zorder=6))


def main(out):
    rng = np.random.default_rng(25)
    gifts = rng.choice([1.0, 2.0, 3.0, 4.0], size=26, p=[0.25, 0.3, 0.25, 0.2])
    who, history = allocate(gifts)
    big, best = gifts.max(), gifts.sum() / KIDS
    top = history[-1].max() + 5.2
    flakes = rng.uniform(size=(90, 3))

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=NIGHT)
    ax = fig.add_axes((0.02, 0.0, 0.62, 0.86))
    sky = fig.add_axes((0, 0, 1, 1), zorder=-1)
    text = dict(color=SNOW, family="DejaVu Sans")
    fig.text(0.04, 0.905, "Santa's problem: keep the least happy child as happy as possible",
             fontsize=23, weight="bold", **text)
    fig.text(0.655, 0.80, "His shortcut", fontsize=20, color=GOLD, weight="bold")
    fig.text(0.655, 0.70, "Always give the next present\nto the least happy child.",
             fontsize=16.5, linespacing=1.4, **text)
    fig.text(0.655, 0.595, "Is that any good?", fontsize=20, color=GOLD, weight="bold")
    fig.text(0.655, 0.40, "Least happy child\nHappiest child\nBiggest present", fontsize=16.5,
             linespacing=1.55, va="bottom", **text)
    status = fig.text(0.90, 0.40, "", fontsize=16.5, linespacing=1.55, va="bottom", ha="right",
                      weight="bold", **text)
    proof = fig.text(0.655, 0.10, "", fontsize=16.5, linespacing=1.5, va="bottom", color=GREEN,
                     weight="bold")
    fig.text(0.655, 0.045, "JAX code, proved in Lean 4 with noether", fontsize=12.5, alpha=0.75, **text)

    def draw(k, falling, frame):
        """The scene once `k` presents have landed, with the next one a fraction of the way down."""
        joy = history[k]
        ax.clear()
        ax.set(xlim=(-0.6, KIDS - 0.4), ylim=(-2.8, top))
        ax.axis("off")
        sky.clear()
        sky.set(xlim=(0, 1), ylim=(0, 1))
        sky.axis("off")
        sky.scatter(flakes[:, 0], (flakes[:, 1] - frame * (0.0012 + 0.002 * flakes[:, 2])) % 1,
                    s=4 + 16 * flakes[:, 2], color=SNOW, alpha=0.28, lw=0)
        low = joy.min()
        ax.add_patch(Rectangle((-0.55, low), KIDS + 0.1, big, facecolor=GOLD, alpha=0.17, zorder=1))
        for y in (low, low + big):
            ax.plot([-0.55, KIDS - 0.45], [y, y], color=GOLD, lw=1.6, ls="--", alpha=0.8, zorder=2)
        ax.text(KIDS - 0.47, low + big + 0.18, "biggest present", color=GOLD, fontsize=13, ha="right")
        spread = max(joy.max() - low, 1e-9)
        height = np.zeros(KIDS)
        for g, i in zip(gifts[:k], who[:k]):
            present(ax, i, height[i], g, WRAP[int(g) % len(WRAP)])
            height[i] += g
        for i in range(KIDS):
            child(ax, i, 2 * (joy[i] - low) / spread - 1 if joy.max() > low else 0.0)
        if falling is not None:
            g, i = gifts[k], who[k]
            y = top + (joy[i] - top) * falling**2
            present(ax, i, y, g, WRAP[int(g) % len(WRAP)])
        status.set_text(f"{low:.0f}\n{joy.max():.0f}\n{big:.0f}")

    writer = FFMpegWriter(fps=FPS, codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart"])
    frame = 0
    with writer.saving(fig, out, 100):
        for k in range(len(gifts)):
            for f in range(DROP + HOLD):
                landed = f >= DROP
                draw(k + landed, None if landed else (f + 1) / DROP, frame)
                writer.grab_frame(facecolor=NIGHT)
                frame += 1
        proof.set_text("\u2713 Proved: never more than\n    one present from optimal,\n"
                       "    for any number of children\n    and presents, in any order")
        for _ in range(END):
            draw(len(gifts), None, frame)
            writer.grab_frame(facecolor=NIGHT)
            frame += 1
        fig.savefig(Path(out).with_suffix(".png"), facecolor=NIGHT)
    print(f"{out}: {frame / FPS:.1f} s; final joy {history[-1]}, best possible <= {best:.2f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).parent / "santa.mp4"))

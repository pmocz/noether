"""Does the closure trained on 64 cells still help on finer grids, up to DNS resolution?

The closures of ``_run_burgers_les.py``, trained on 64 cells and not retrained, run on 64 to 4096
cells. The reference is an 8192-cell run averaged to each grid. Every seed's closure sees the same
eight flows, which are in no seed's training data. Run the reference first, then the seeds, which
can go in parallel, then the summary:

    python examples/turbulence/_run_burgers_resolution.py reference
    python examples/turbulence/_run_burgers_resolution.py SEED      # 0 to 4
    python examples/turbulence/_run_burgers_resolution.py summary   # .json and figure
"""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))

import _run_burgers_les as run  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).parent
REFERENCE = HERE / "burgers_resolution_reference.npy"
FLOWS, FINE, COUNT = 8, 8192, 50
GRIDS = (64, 128, 256, 512, 1024, 2048, 4096)


def solve(name, p, n):
    """``COUNT`` snapshots on ``n`` cells, with a step inside the convective and viscous limits."""
    u = run.restrict(run.initial(jax.random.PRNGKey(12345), FLOWS, FINE), n)
    per = int(np.ceil(run.SNAP / min(0.25 / n / 3.0, 0.2 / n**2 / run.NU)))
    return run.snapshots(name, p, u, n, run.NU, run.SNAP / per, per, COUNT)


def error(name, p, n, ref):
    out, ref = solve(name, p, n), run.restrict(ref, n)
    return float(jnp.mean(jnp.sqrt(jnp.mean((out - ref) ** 2, -1) / jnp.mean(ref**2, -1))))


def main(seed):
    keys = jax.random.split(jax.random.PRNGKey(seed), 8)
    data = run.reference(keys[0], 64, run.N, 50)  # as in _run_burgers_les.py
    models = {k: run.train(k, data, keys[1]) for k in ("none", "smagorinsky", "certified")}
    ref = jnp.asarray(np.load(REFERENCE))
    out = {name: [error(name, p, n, ref) for n in GRIDS] for name, p in models.items()}
    (HERE / f"burgers_resolution_{seed}.json").write_text(json.dumps(out) + "\n")


def summary():
    paths = sorted(HERE.glob("burgers_resolution_[0-9]*.json"))
    seeds = [json.loads(p.read_text()) for p in paths]
    out = {"cells": GRIDS, "seeds": len(seeds)}
    for name in seeds[0]:
        out[name] = [[s[name][i] for s in seeds] for i in range(len(GRIDS))]
        for n, row in zip(GRIDS, out[name]):
            print(f"{name:12s}{n:5d}  {np.median(row):.3%}  ({min(row):.3%} to {max(row):.3%})")
    (HERE / "burgers_resolution.json").write_text(json.dumps(out, indent=1) + "\n")
    for p in (*paths, REFERENCE):
        p.unlink(missing_ok=True)
    figure(out)


def figure(out):
    import _plot_burgers_les as plot
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.6))
    for name, color in plot.COLOR.items():
        rows = np.array(out[name])
        ax.fill_between(GRIDS, rows.min(1), rows.max(1), color=color, alpha=0.2, lw=0)
        ax.plot(GRIDS, np.median(rows, 1), "o-", color=color, ms=4, label=plot.LABEL[name])
    plot.style(ax, xscale="log", yscale="log", xlabel="cells", ylabel="relative error")
    ax.set_xticks(GRIDS, [str(n) for n in GRIDS])
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1], ["0.01%", "0.1%", "1%", "10%", "100%"])
    ax.minorticks_off()
    ax.set_title("Trained on 64 cells only")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot.OUT / "les_resolution.png", dpi=150)


if __name__ == "__main__":
    if sys.argv[1] == "reference":
        np.save(REFERENCE, np.asarray(solve("none", jnp.zeros(()), FINE)))
    elif sys.argv[1] == "summary":
        summary()
    else:
        main(int(sys.argv[1]))

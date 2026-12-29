"""Run the Kelvin-Helmholtz problem to the end with the original step and the fused ones, and
compare their times and their answers. Needs no checkout of adirondax.

    python examples/fused_euler/_kelvin_helmholtz.py [--cells 256]

Draws ``figures/kelvin_helmholtz.png``. Float32, on the CPU; the slabs share the same cores.
"""

import argparse
import json
import pathlib

import _benchmark as bench  # first: it sets the number of XLA host devices
import jax
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = pathlib.Path(__file__).parent


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cells", type=int, default=256, help="a multiple of 128")
    n = parser.parse_args().cells
    solvers, state = bench.Solvers(None, None, n), bench.initial(n)
    steps = round(2.0 / solvers.dt)
    print(f"Kelvin-Helmholtz, {n} x {n} cells, {steps} steps to t = 2")

    runs = {
        "original": (solvers.transcribed, 1),
        "fused": (solvers.fused, 3),
        "fused, 8 slabs": (lambda k: solvers.slabs(k, 8), 3),
    }
    ends, rows = {}, []
    for name, (make, repeats) in runs.items():
        run = make(steps)
        ends[name] = jax.device_get(run(state))  # compiles
        time = bench.seconds(run, state, repeats)
        gap = bench.difference(ends[name], ends["original"])
        rows.append({"solver": name, "seconds": time, "max_difference": gap})
        rows[-1]["speedup"] = rows[0]["seconds"] / time
        print(f"  {name:16s} {time:7.2f} s {rows[-1]['speedup']:6.1f}x   differs by {gap:.1e}",
              flush=True)
    result = {"cells": n, "steps": steps, "runs": rows}
    (HERE / "kelvin_helmholtz.json").write_text(json.dumps(result, indent=1) + "\n")
    draw(ends, rows)


def draw(ends, rows):
    first, last = rows[0], rows[-1]
    old, new = (np.asarray(ends[r["solver"]][0], np.float64).T for r in (first, last))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), layout="constrained")
    span = {"vmin": min(old.min(), new.min()), "vmax": max(old.max(), new.max())}
    for ax, field, row in zip(axes, (old, new), (first, last)):
        shown = ax.imshow(field, origin="lower", extent=(0, 1, 0, 1), cmap="Blues", **span)
        ax.set_title(f"{row['solver']}: {row['seconds']:.1f} s")
    fig.colorbar(shown, ax=axes[:2], label="density at t = 2", shrink=0.85)
    most = abs(new - old).max()
    shown = axes[2].imshow(new - old, origin="lower", extent=(0, 1, 0, 1), cmap="RdBu_r",
                           vmin=-most, vmax=most)
    axes[2].set_title("difference (float32 rounding)")
    fig.colorbar(shown, ax=axes[2], shrink=0.85, format="%.0e")
    for ax in axes:
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "kelvin_helmholtz.png", dpi=130)


if __name__ == "__main__":
    main()

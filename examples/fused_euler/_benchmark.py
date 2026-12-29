"""Time the solvers of ``fused_euler.py`` against adirondax's own step on its Kelvin-Helmholtz
example, and measure how far their floats drift apart. Writes ``fused_euler.json``.

    python examples/fused_euler/_benchmark.py --adirondax /path/to/adirondax/checkout

The reference is the function in the checkout, not the transcription the proofs are about; the
first thing printed is how much the two differ. All runs are on the CPU in float32. The rows with
several slabs use as many XLA host devices, the others one device, which still runs on many threads.
"""

import argparse
import json
import os
import pathlib
import platform
import sys
import time
import types

DEVICES = 8
os.environ["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={DEVICES}"
os.environ["JAX_PLATFORMS"] = "cpu"

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax import shard_map  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec  # noqa: E402

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))

import fused_euler as fe  # noqa: E402

GAMMA = 5.0 / 3.0
NAMES = ("rho", "vx", "vy", "P")
STAGES = ("get_conserved", "get_gradients", "half_step", "face_states", "get_flux", "get_primitive")


def load_adirondax(checkout):
    """``adirondax.hydro`` alone: the package's own ``__init__`` also wants plotting and I/O."""
    package = types.ModuleType("adirondax")
    package.__path__ = [str(pathlib.Path(checkout) / "adirondax")]
    sys.modules["adirondax"] = package
    from adirondax.hydro import euler2d
    from adirondax.hydro.geometry import get_geometry

    return euler2d, get_geometry


def initial(n, dtype=jnp.float32):
    """The example's shear layer, in a unit box."""
    x = (jnp.arange(n) + 0.5) / n
    x, y = jnp.meshgrid(x, x, indexing="ij")
    s = 0.05 / jnp.sqrt(2.0)
    inside = jnp.abs(y - 0.5) < 0.25
    bumps = jnp.exp(-((y - 0.25) ** 2) / (2 * s**2)) + jnp.exp(-((y - 0.75) ** 2) / (2 * s**2))
    state = 1.0 + inside, inside - 0.5, 0.1 * jnp.sin(4 * jnp.pi * x) * bumps, 2.5 + 0.0 * x
    return tuple(f.astype(dtype) for f in state)


def time_step(n):
    """The example's: 3200 steps to t = 2 at 256 cells, and the same Courant number elsewhere."""
    return 2.0 / (12.5 * n)


def repeat(step, steps):
    @jax.jit
    def run(state):
        return jax.lax.scan(lambda s, _: (step(s), None), state, None, length=steps)[0]

    return run


def on_primitives(run):
    """``run`` keeps conserved variables; give it primitive ones and take them back."""

    @jax.jit
    def wrapped(state):
        return fe.primitive(*run(fe.conserved(*state, GAMMA)), GAMMA)

    return wrapped


def seconds(run, state, repeats):
    jax.block_until_ready(run(state))
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(run(state))
        times.append(time.perf_counter() - start)
    return min(times)


def difference(a, b):
    a, b = jax.device_get(a), jax.device_get(b)
    return max(float(abs(x.astype("f8") - y.astype("f8")).max()) for x, y in zip(a, b))


class Solvers:
    """Every candidate as a function from primitive state to primitive state, ``steps`` on."""

    def __init__(self, euler2d, get_geometry, n):  # both None: all but ``original*``
        self.euler2d, self.n, self.dt = euler2d, n, time_step(n)
        self.lam = self.dt * n
        self.geometry = get_geometry and get_geometry("cartesian", [1.0, 1.0], [n, n])
        self.stages = {name: getattr(euler2d, name) for name in STAGES if euler2d}

    def step(self, state):
        out = self.euler2d.hydro_euler2d_fluxes(
            dict(zip(NAMES, state)), self.geometry, self.dt, gamma=GAMMA
        )
        return tuple(out[k] for k in NAMES)

    def original(self, steps):
        return repeat(self.step, steps)

    def original_stored(self, steps):
        """The original, with the result of each of its six stages stored: no other change."""

        def stored(f):
            return lambda *args, **kwargs: fe.store_once(f(*args, **kwargs))

        def step(state):
            for name, f in self.stages.items():
                setattr(self.euler2d, name, stored(f))
            try:
                return self.step(state)
            finally:
                for name, f in self.stages.items():
                    setattr(self.euler2d, name, f)

        return repeat(step, steps)

    def transcribed(self, steps):
        h = 1.0 / self.n
        return repeat(lambda s: fe.adirondax_step(*s, GAMMA, self.dt, h, h), steps)

    def fused(self, steps):
        lam = self.lam
        return on_primitives(
            repeat(lambda s: fe.conserved_step(*map(fe.store_once, s), GAMMA, lam, lam), steps)
        )

    def fused_not_stored(self, steps):
        """The same algebra with nothing stored: XLA fuses each stage into all that read it."""
        keep = fe.store_once
        fe.store_once = lambda x: x
        jax.clear_caches()
        try:
            return self.fused(steps).lower(initial(self.n)).compile()
        finally:
            fe.store_once = keep
            jax.clear_caches()

    def slabs(self, steps, block):
        """One slab per device; ``block`` steps between exchanges of ``2 * block`` ghost rows."""
        lam, h = self.lam, 2 * block
        mesh = Mesh(jax.devices(), ("x",))
        up = [(i, (i + 1) % DEVICES) for i in range(DEVICES)]
        down = [(b, a) for a, b in up]

        def pad(f):
            above, below = (
                jax.lax.ppermute(f[-h:], "x", up), jax.lax.ppermute(f[:h], "x", down)
            )
            f = jnp.concatenate([above, f, below])
            return jnp.concatenate([f[:, -h:], f, f[:, :h]], axis=1)

        def body(state):
            def advance(state, _):
                state = tuple(pad(f) for f in state)
                for _ in range(block):
                    state = fe.advance(*fe.store_once(state), GAMMA, lam, lam)
                return state, None

            return jax.lax.scan(advance, state, None, length=steps // block)[0]

        spec = PartitionSpec("x")
        run = on_primitives(shard_map(body, mesh=mesh, in_specs=spec, out_specs=spec))
        place = NamedSharding(mesh, spec)
        return lambda state: run(tuple(jax.device_put(f, place) for f in state))


def ladder(solvers, steps, repeats):
    n = solvers.n
    state = initial(n)
    reference = solvers.original(steps)
    exact = reference(state)
    base = seconds(reference, state, repeats)
    rows = [("adirondax", 1, reference)]
    rows += [("adirondax, stages stored", 1, solvers.original_stored(steps))]
    rows += [("fused step, nothing stored", 1, solvers.fused_not_stored(steps))]
    rows += [("fused step", 1, solvers.fused(steps))]
    for k in (1, 2, 4, 8):
        rows += [(f"fused, exchange every {k}", DEVICES, solvers.slabs(steps, k))]
    out = []
    print(f"\n{n} x {n}, {steps} steps")
    for name, devices, run in rows:
        t = base if run is reference else seconds(run, state, repeats)
        row = {
            "solver": name, "devices": devices, "ms_per_step": 1e3 * t / steps,
            "speedup": base / t, "max_difference": difference(run(state), exact),
        }
        out.append(row)
        print(f"  {name:32s} {devices} device(s) {row['ms_per_step']:8.3f} ms/step "
              f"{row['speedup']:6.1f}x   differs by {row['max_difference']:.1e}", flush=True)
    return {"cells": n, "steps": steps, "rows": out}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--adirondax", required=True, help="a checkout of adirondax")
    parser.add_argument("--part", choices=["256", "1024", "drift"], action="append")
    args = parser.parse_args()
    parts = args.part or ["256", "1024", "drift"]
    euler2d, get_geometry = load_adirondax(args.adirondax)
    path = HERE / "fused_euler.json"
    result = json.loads(path.read_text()) if path.exists() else {}
    result["machine"] = f"{platform.machine()}, {os.cpu_count()} cores, jax {jax.__version__}, CPU"

    solvers = Solvers(euler2d, get_geometry, 256)
    state = initial(256, jnp.float64)
    gap = difference(solvers.transcribed(64)(state), solvers.original(64)(state))
    print(f"the transcription and adirondax differ by {gap:.1e} after 64 steps in float64")
    result["transcription_difference_float64"] = gap

    if "256" in parts:
        result["256"] = ladder(solvers, 64, 5)
    if "1024" in parts:
        result["1024"] = ladder(Solvers(euler2d, get_geometry, 1024), 16, 3)
    if "drift" in parts:
        result["drift"] = drift(solvers)
    path.write_text(json.dumps(result, indent=1) + "\n")


def drift(solvers):
    """The example's whole run, to t = 2: a float32 run against the original in float64."""
    out = []
    single, double = initial(256), initial(256, jnp.float64)
    makers = {"original": solvers.original_stored, "fused": solvers.fused,
              "fused, exchange every 8": lambda steps: solvers.slabs(steps, 8)}
    print("\nlargest difference from adirondax in float64")
    truth = double
    others = {(k, d): s for k in makers for d, s in (("float32", single), ("float64", double))}
    del others["original", "float64"]
    runs = {k: make(400) for k, make in makers.items()}
    for part in range(1, 9):
        truth = runs["original"](truth)
        others = {(k, d): runs[k](s) for (k, d), s in others.items()}
        gaps = {f"{k} ({d})": difference(s, truth) for (k, d), s in others.items()}
        row = {"t": part / 4, **gaps}
        out.append(row)
        print("  " + "  ".join(f"{k}: {v:.1e}" if k != "t" else f"t={v}" for k, v in row.items()),
              flush=True)
    return out


if __name__ == "__main__":
    main()

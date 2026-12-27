"""Does the certified closure model Burgers turbulence well, and what do its constraints cost?

Decaying Burgers turbulence, L = 1, nu = 5e-4, random initial data in the first four modes. The
reference is a 2048-cell run box-averaged to 64 cells. Five closures run on the 64-cell grid with
the same scheme and time step:

* none          no subgrid model
* smagorinsky   ``C |du| du``, C fitted on the same loss
* certified     ``neural_les.closure``
* signed        the same network without ``abs``: may add energy
* free          a tanh network from four velocities to a flux: only momentum is built in

They step with the plain midpoint rule; "certified step" is the certified closure in
``les_step``, the method the theorems are about. The learned ones train through the solver, on
short windows. Each seed draws its own data, weights and test runs, and takes a few minutes.

    python examples/turbulence/_run_burgers_les.py SEED      # burgers_les_SEED.json
    python examples/turbulence/_run_burgers_les.py summary   # all seeds -> burgers_les.json

The underscore keeps ``noether check examples`` from loading this file and with it a second copy
of the kernels.
"""

import functools
import json
import pathlib
import sys
import time

import jax

sys.path.insert(0, str(pathlib.Path(__file__).parent))
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import neural_les as les  # noqa: E402
import numpy as np  # noqa: E402

NU, N, FINE, HIDDEN = 5e-4, 64, 2048, 16
SNAP = 0.02  # time between stored reference snapshots
ZERO = {k: jnp.zeros(1) for k in les.THETA}
ITERS, WINDOW, BATCH, PER = 1000, 5, 32, 10  # PER: steps per snapshot at 64 cells


def initial(key, batch, n, amplitude=1.0):
    """Random phases and amplitudes in modes 1..4, exact cell averages, unit rms velocity."""
    k = jnp.arange(1, 5)
    ka, kp = jax.random.split(key)
    a = jax.random.normal(ka, (batch, 4)) / jnp.sqrt(k)
    a = a / jnp.sqrt(0.5 * jnp.sum(a**2, 1, keepdims=True))
    p = 2 * jnp.pi * jax.random.uniform(kp, (batch, 4))
    x = (jnp.arange(n) + 0.5) / n
    average = jnp.sinc(k / n)
    phase = 2 * jnp.pi * k[None, :, None] * x[None, None, :] + p[:, :, None]
    return amplitude * jnp.sum((a * average)[:, :, None] * jnp.sin(phase), 1)


def restrict(u, n):
    return u.reshape(*u.shape[:-1], n, -1).mean(-1)


# --- closures: (parameters, u, inv_dx) -> subgrid force ----------------------


def _divergence(flux, inv_dx):
    return inv_dx * (flux - jnp.roll(flux, 1))


def smagorinsky(c, u, inv_dx):
    du = jnp.roll(u, -1) - u
    return _divergence(c**2 * jnp.abs(du) * du, inv_dx)


def free(p, u, inv_dx):
    stencil = jnp.stack([jnp.roll(u, 1), u, jnp.roll(u, -1), jnp.roll(u, -2)])
    return _divergence(p["w2"] @ jnp.tanh(p["w1"] @ stencil + p["b"][:, None]), inv_dx)


CLOSURES = {
    "none": lambda p, u, inv_dx: 0.0 * u,
    "smagorinsky": smagorinsky,
    "certified": les.closure,
    "signed": les.signed_closure,
    "free": free,
}


def start(name, key):
    ks = jax.random.split(key, 4)
    if name == "none":
        return jnp.zeros(())
    if name == "smagorinsky":
        return jnp.array(0.3)
    if name == "free":
        return {
            "w1": 0.5 * jax.random.normal(ks[0], (HIDDEN, 4)),
            "b": 0.5 * jax.random.normal(ks[1], (HIDDEN,)),
            "w2": 0.01 * jax.random.normal(ks[2], (HIDDEN,)),
        }
    theta = {k: 0.5 * jax.random.normal(q, (HIDDEN,)) for k, q in zip("abc", ks)}
    return {**theta, "out": 0.05 * jnp.abs(jax.random.normal(ks[3], (HIDDEN,)))}


# --- time stepping -------------------------------------------------------------


def rhs(name, p, u, inv_dx, nu):
    return les.les_rhs(ZERO, u, inv_dx, nu) + CLOSURES[name](p, u, inv_dx)


def midpoint(name, p, u, inv_dx, nu, dt):
    return u + dt * rhs(name, p, u + 0.5 * dt * rhs(name, p, u, inv_dx, nu), inv_dx, nu)


@functools.partial(jax.jit, static_argnums=(0, 3, 6, 7))
def snapshots(name, p, u0, n, nu, dt, per_snap, count):
    """States after each of ``count`` blocks of ``per_snap`` plain midpoint steps."""

    def one(u):
        def block(u, _):
            step = lambda u, _: (midpoint(name, p, u, float(n), nu, dt), None)  # noqa: E731
            u, _ = jax.lax.scan(step, u, None, length=per_snap)
            return u, u

        return jax.lax.scan(block, u, None, length=count)[1]

    return jax.vmap(one, out_axes=1)(u0)  # (time, batch, cell)


@functools.partial(jax.jit, static_argnums=(2, 5, 6))
def certified_snapshots(theta, u0, n, nu, snap, per, count):
    """The same, with ``les_step``. Its steps vary in length, so states are interpolated."""
    times = snap * jnp.arange(1, count + 1)
    dt = snap / per

    def one(u):
        def step(carry, _):
            u, t, h = carry
            new, advanced = les.les_step(theta, u, float(n), nu, h)
            t = t + advanced
            return (new, t, les.next_length(h, advanced, dt)), (new, t)

        _, (us, ts) = jax.lax.scan(step, (u, 0.0, dt), None, length=3 * per * count)
        at = jax.vmap(lambda cell: jnp.interp(times, ts, cell), 1, 1)(us)
        return at, ts[-1] >= times[-1]

    return jax.vmap(one, out_axes=(1, 0))(u0)


def reference(key, batch, n, count, amplitude=1.0, nu=NU):
    u = initial(key, batch, FINE, amplitude)
    snap = SNAP / amplitude
    per = int(np.ceil(snap / (0.25 / FINE / (3.0 * amplitude))))
    out = snapshots("none", jnp.zeros(()), u, FINE, nu, snap / per, per, count)
    return restrict(jnp.concatenate([u[None], out]), n)


def train(name, data, key):
    p = start(name, key)
    if name == "none":
        return p
    count, batch = data.shape[0], data.shape[1]

    def loss(p, u0, target):
        out = snapshots(name, p, u0, N, NU, SNAP / PER, PER, WINDOW)
        return jnp.mean((out - target) ** 2) / jnp.mean(target**2)

    @jax.jit
    def update(carry, inp):
        p, m, v = carry
        i, key = inp
        kt, kb = jax.random.split(key)
        t0 = jax.random.randint(kt, (BATCH,), 0, count - WINDOW)
        b = jax.random.randint(kb, (BATCH,), 0, batch)
        target = data[t0[None] + 1 + jnp.arange(WINDOW)[:, None], b[None]]
        value, g = jax.value_and_grad(loss)(p, data[t0, b], target)
        m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
        lr = 5e-3 * 0.5 * (1 + jnp.cos(jnp.pi * i / ITERS))
        scale = jnp.sqrt(1 - 0.999 ** (i + 1)) / (1 - 0.9 ** (i + 1))
        p = jax.tree.map(lambda p, m, v: p - lr * scale * m / (jnp.sqrt(v) + 1e-8), p, m, v)
        return (p, m, v), value

    zero = jax.tree.map(jnp.zeros_like, p)
    (p, _, _), values = jax.lax.scan(
        update, (p, zero, zero), (jnp.arange(ITERS), jax.random.split(key, ITERS))
    )
    print(f"  {name:12s} training loss {values[:50].mean():.2e} -> {values[-50:].mean():.2e}")
    return p


# --- measurements ---------------------------------------------------------------


def spectrum(u):
    return jnp.mean(jnp.abs(jnp.fft.rfft(u, axis=-1)) ** 2, axis=tuple(range(u.ndim - 1)))


def growth(u):
    """The largest rise of the energy above its initial value, relative to it."""
    energy = jnp.mean(u**2, -1)
    return float(jnp.max(energy / energy[0]) - 1.0)


def measure(out, ref):
    """Error against the reference and energy growth, over the runs that did not blow up."""
    out = jnp.concatenate([ref[:1], out])
    alive = np.asarray(jnp.all(jnp.isfinite(out), axis=(0, 2)))
    blown_up = int(np.sum(~alive))
    if not alive.any():
        return {"error": None, "blown_up": blown_up, "energy_growth": None,
                "small_scale_spectrum_log10_ratio": None}
    out, ref = out[:, alive], ref[:, alive]
    error = jnp.sqrt(jnp.mean((out - ref) ** 2, -1) / jnp.mean(ref**2, -1))
    late = ref.shape[0] // 2
    high = slice(ref.shape[-1] // 4, ref.shape[-1] // 2)
    ratio = jnp.log10(spectrum(out[late:])[high] / spectrum(ref[late:])[high])
    return {
        "error": float(jnp.mean(error)),
        "blown_up": blown_up,
        "energy_growth": growth(out),
        "small_scale_spectrum_log10_ratio": float(jnp.mean(ratio)),
    }


HERE = pathlib.Path(__file__).parent


def main(seed):
    t0 = time.time()
    keys = jax.random.split(jax.random.PRNGKey(seed), 8)
    data = reference(keys[0], 64, N, 50)  # t in [0, 1]
    models = {name: train(name, data, keys[1]) for name in CLOSURES}
    print(f"trained {time.time() - t0:.0f}s", flush=True)

    # Velocity x10 at the same nu is Reynolds number x10, on data the network never saw.
    cases = {
        "same distribution": dict(n=N, amplitude=1.0, count=50),
        "twice as long": dict(n=N, amplitude=1.0, count=100),
        "10x velocity": dict(n=N, amplitude=10.0, count=50),
        "finer grid (128)": dict(n=2 * N, amplitude=1.0, count=50),
        "coarser grid (32)": dict(n=N // 2, amplitude=1.0, count=50),
    }
    results = {}
    for case, c in cases.items():
        n, count = c["n"], c["count"]
        ref = reference(keys[2], 32, n, count, c["amplitude"])
        snap, per = SNAP / c["amplitude"], PER * max(1, n // N)
        r = results[case] = {"reference": {"energy_growth": growth(ref)}}
        for name, p in models.items():
            r[name] = measure(snapshots(name, p, ref[0], n, NU, snap / per, per, count), ref)
        out, done = certified_snapshots(models["certified"], ref[0], n, NU, snap, per, count)
        r["certified step"] = {**measure(out, ref), "stalled": int(jnp.sum(~done))}
    results["stress test"] = stress(keys[3])
    (HERE / f"burgers_les_{seed}.json").write_text(json.dumps(results, indent=1) + "\n")
    print(f"seed {seed} done, {time.time() - t0:.0f}s")


def summary():
    """Every number, one column per seed. ``-``: every run blew up."""
    paths = sorted(HERE.glob("burgers_les_[0-9]*.json"))
    seeds = [json.loads(p.read_text()) for p in paths]
    out = {"seeds": len(seeds)}
    for case in seeds[0]:
        out[case] = {}
        print(f"\n{case}")
        for name, first in seeds[0][case].items():
            rows = [s[case][name] for s in seeds]
            if not isinstance(first, dict):
                out[case][name] = rows
                print(f"  {name}: {rows}")
                continue
            out[case][name] = {k: [row[k] for row in rows] for k in first}
            print(f"  {name}")
            for k, values in out[case][name].items():
                shown = ["-" if v is None else f"{v:.3g}" for v in values]
                print(f"    {k:33s}" + "".join(f"{v:>10s}" for v in shown))
    (HERE / "burgers_les.json").write_text(json.dumps(out, indent=1) + "\n")
    for p in paths:
        p.unlink()


def stress(key):
    """The theorem, exercised: ``les_step`` with random weights and time steps past any CFL limit."""

    def one(key):
        ka, kb, kc, kd = jax.random.split(key, 4)
        size = 10.0 ** jax.random.uniform(ka, (), minval=-2.0, maxval=2.0)
        dt = 10.0 ** jax.random.uniform(kb, (), minval=-4.0, maxval=1.0)
        theta = {k: size * jax.random.normal(q, (HIDDEN,)) for k, q in
                 zip(les.THETA, jax.random.split(kc, 4))}
        u = initial(kd, 1, N)[0]

        def step(u, _):
            new, advanced = les.les_step(theta, u, float(N), NU, dt)
            e0, e1 = jnp.sum(u * u), jnp.sum(new * new)
            return new, ((e1 - e0) / e0, jnp.abs(jnp.sum(new)), advanced / dt)

        def euler(u, _):
            new = les.euler_les_step(theta, u, float(N), NU, dt)
            return new, jnp.sum(new * new)

        _, (growth, momentum, gamma) = jax.lax.scan(step, u, None, length=200)
        _, e = jax.lax.scan(euler, u, None, length=200)
        plain_ok = jnp.isfinite(e[-1]) & (e[-1] <= jnp.sum(u * u))
        return jnp.max(growth), jnp.max(momentum), jnp.mean(gamma), plain_ok

    growth, momentum, gamma, plain_ok = jax.jit(jax.vmap(one))(jax.random.split(key, 1000))
    out = {
        "runs": 1000,
        "largest_relative_energy_growth_in_a_step": float(jnp.max(growth)),
        "largest_momentum_error": float(jnp.max(momentum)),
        "runs_advancing_less_than_half_of_dt": int(jnp.sum(gamma < 0.5)),
        "euler_runs_that_gained_energy_or_blew_up": int(jnp.sum(~plain_ok)),
    }
    return out


if __name__ == "__main__":
    summary() if sys.argv[1:] == ["summary"] else main(int(sys.argv[1]) if sys.argv[1:] else 0)

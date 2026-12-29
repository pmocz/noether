"""One galaxy, two ways to add up gravity, and how far each moves it from where it started.

A disc of 1000 stars in a halo of 1000 heavier bodies, its centre of mass at rest. G = M = 1, the
disc's scale length is 1 and the softening 0.1. Both runs use the leapfrog of `barnes_hut.exact_step`: the exact one calls that function, and
the tree run replaces its gravity with a Barnes-Hut octree (one centre of mass per cell, opened
when its size over its distance is `theta` or more, and always when the star is inside it).

    python examples/barnes_hut/_simulate.py          # four minutes on ten cores
"""

import json
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
sys.path.insert(0, str(pathlib.Path(__file__).parent))

import jax  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_enable_x64", True)
from barnes_hut import exact_step, gravity  # noqa: E402

HERE = pathlib.Path(__file__).parent
N, EPS, DT, TIME, SEEDS, THETAS = 2000, 0.1, 0.1, 300, range(5), (0.0, 0.5, 0.7, 1.0)
DEPTH = 16


def exact_gravity(x, m, eps):
    return np.stack(jax.jit(gravity)(*x.T, m, eps), 1)


def galaxy(n, seed):
    """Half the bodies are a round halo in equilibrium (a Plummer sphere) with 85% of the mass, and
    half a thin disc of stars on nearly circular orbits. Its total momentum is exactly removed."""
    rng, half, b = np.random.default_rng(seed), n // 2, 1.5

    def directions(k):
        u = rng.normal(size=(k, 3))
        return u / np.linalg.norm(u, axis=1)[:, None]

    r = b / np.sqrt(rng.uniform(0.02, 0.95, half) ** (-2 / 3) - 1)
    q, todo = np.zeros(half), np.ones(half, bool)  # speed over escape speed, by rejection
    while todo.any():
        guess, height = rng.uniform(0, 1, half), rng.uniform(0, 0.1, half)
        good = todo & (height < guess**2 * (1 - guess**2) ** 3.5)
        q[good], todo = guess[good], todo & ~good
    speed = q * np.sqrt(2) * (r**2 + b**2) ** -0.25
    halo_x, halo_v = r[:, None] * directions(half), speed[:, None] * directions(half)

    r, phi = np.clip(rng.gamma(2.0, 1.0, half), 0, 5), rng.uniform(0, 2 * np.pi, half)
    disc_x = np.stack([r * np.cos(phi), r * np.sin(phi), 0.05 * rng.normal(size=half)], 1)
    x = np.concatenate([halo_x, disc_x])
    m = np.concatenate([np.full(half, 0.85 / half), np.full(half, 0.15 / half)])
    a = exact_gravity(x, m, EPS)[half:]
    speed = np.sqrt(np.maximum(-(a[:, 0] * disc_x[:, 0] + a[:, 1] * disc_x[:, 1]), 0))
    disc_v = np.stack([-disc_x[:, 1], disc_x[:, 0], 0 * r], 1) * (speed / r)[:, None]
    disc_v += 0.08 * speed[:, None] * rng.normal(size=(half, 3)) * [1, 1, 0.4]
    v = np.concatenate([halo_v, disc_v])
    return x - m @ x, v - m @ v, m


def tree_gravity(x, m, eps, theta):
    """Barnes-Hut. Stars sorted along a Morton curve make every cell a run of neighbours, so a
    level of the tree is a list of where its runs start."""
    n, low = len(x), x.min(0)
    size = (x.max(0) - low).max() * 1.0001
    grid = ((x - low) / size * 2**DEPTH).astype(np.int64)
    key = np.zeros(n, np.int64)
    for bit in range(DEPTH):
        for k in range(3):
            key |= ((grid[:, k] >> bit) & 1) << (3 * bit + k)
    order = np.argsort(key)
    key, xs, ms = key[order], x[order], m[order]
    mass = np.concatenate([[0], np.cumsum(ms)])
    moment = np.concatenate([np.zeros((1, 3)), np.cumsum(ms[:, None] * xs, 0)])
    starts = []
    for level in range(DEPTH + 1):
        cell = key >> (3 * (DEPTH - level))
        starts.append(np.append(np.flatnonzero(np.append(True, cell[1:] != cell[:-1])), n))

    a, star, cell = np.zeros((n, 3)), np.arange(n), np.zeros(n, np.int64)
    for level in range(DEPTH + 1):  # every (star, cell) pair still to be settled, level by level
        first, last = starts[level][cell], starts[level][cell + 1]
        cell_mass = mass[last] - mass[first]
        d = (moment[last] - moment[first]) / cell_mass[:, None] - xs[star]
        r2 = (d**2).sum(1)
        inside, single = (first <= star) & (star < last), last - first == 1
        far = (size / 2**level) ** 2 < theta**2 * r2
        settled = single | (far & ~inside) | (level == DEPTH)
        pull = np.where(settled & ~(single & inside), cell_mass / (r2 + eps**2) ** 1.5, 0)
        for k in range(3):
            a[:, k] += np.bincount(star, pull * d[:, k], n)
        if settled.all():
            break
        star, first, last = star[~settled], first[~settled], last[~settled]
        child = np.searchsorted(starts[level + 1], first)
        count = np.searchsorted(starts[level + 1], last) - child
        offset = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        star, cell = np.repeat(star, count), np.repeat(child, count) + offset
    out = np.empty_like(a)
    out[order] = a
    return out


def run(args):
    """Star positions at every unit of time, for one galaxy and one `theta` (0: every pair)."""
    seed, theta = args
    x, v, m = galaxy(N, seed)
    frames = [x]
    step = jax.jit(exact_step)
    for i in range(round(TIME / DT)):
        if theta == 0:
            out = np.stack(step(*x.T, *v.T, m, EPS, DT), 1)
            x, v = out[:, :3], out[:, 3:]
        else:
            x = x + 0.5 * DT * v
            v = v + DT * tree_gravity(x, m, EPS, theta)
            x = x + 0.5 * DT * v
        if (i + 1) % round(1 / DT) == 0:
            frames.append(x)
    return np.array(frames)


def moved(frames):
    """How far the centre of mass is from where it started, at every frame."""
    m = np.repeat([0.85, 0.15], N // 2) / (N // 2)
    centre = np.einsum("i,tij->tj", m, frames)
    return np.linalg.norm(centre - centre[0], axis=1)


def main(cache):
    jobs = [(seed, theta) for theta in THETAS[1:] + THETAS[:1] for seed in SEEDS]
    with ProcessPoolExecutor(10) as pool:
        runs = dict(zip(jobs, pool.map(run, jobs)))
    np.savez(cache, **{f"{s}_{t}": f.astype(np.float32) for (s, t), f in runs.items()})
    table = {str(t): [float(moved(runs[s, t])[-1]) for s in SEEDS] for t in THETAS}
    (HERE / "barnes_hut.json").write_text(json.dumps(
        {"bodies": N, "time": TIME, "dt": DT, "softening": EPS, "moved": table}, indent=1) + "\n")
    for t, d in table.items():
        print(f"theta {t}: moved", " ".join(f"{q:.2g}" for q in d), " median", f"{np.median(d):.2g}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/barnes_hut.npz")

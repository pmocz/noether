"""A three-cell patch built with `jnp.stack`, slices and a sum, proved through `noether.unrolled`.

The cell values are named t0, t1, t2 on purpose: Noether's own let-bound temporaries were once
named t0, t1, ..., and shadowed parameters of the same name.
"""

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import noether
from noether import Custom, eq, ge, le

SHAPES = {"t0": (), "t1": (), "t2": (), "lam": ()}


@noether.unrolled
def smoothed(t0, t1, t2, lam):
    """The middle cell after one explicit diffusion step, and the patch's total change."""
    t = jnp.stack([t0, t1, t2])
    lap = t[:-2] - 2.0 * t[1:-1] + t[2:]
    after = t.at[1].add(lam * lap[0])
    return after[1], jnp.sum(after) - jnp.sum(t) - lam * lap[0]


def uniform(f, t0, t1, t2, lam):
    return [eq(t0, t1), eq(t2, t1)], eq(f(t0, t1, t2, lam)[0], t1)


def accounted(f, t0, t1, t2, lam):
    return eq(f(t0, t1, t2, lam)[1], 0.0)


def bounded(f, t0, t1, t2, lam):
    hyps = [ge(lam, 0.0), le(lam, 0.5), le(t0, t1), le(t1, t2)]
    middle = f(t0, t1, t2, lam)[0]
    return hyps, ge(middle, t0)


@noether.prove(
    Custom(build=uniform, name="keeps_uniform"),
    Custom(build=accounted, name="change_is_the_middle_cells"),
    Custom(build=bounded, name="stays_above_the_lowest"),
    shapes=SHAPES,
)
def patch(t0, t1, t2, lam):
    return smoothed(t0, t1, t2, lam)

"""The galaxy that pushes itself: gravity star by star, and the Barnes-Hut shortcut.

A galaxy alone in space cannot move itself: whatever star A does to star B, B does back to A.
Adding up the pull of every star on every other keeps that exactly, and Lean proves it of the
step below for any number of stars, any masses and any time step. A galaxy that starts at rest
stays where it is, however many steps are taken.

A tree code is far faster. A star that is far from a group of stars feels the group as one body,
at its centre of mass. But each star of the group still feels the lone star from where it really
is, so the two pulls no longer match. Lean proves they never do: for one star in line with a pair
that it sees as one, a push is left over for all masses and all distances.

`_simulate.py` runs both on the same galaxies, 2000 bodies for about 20 turns of the inner disc,
with `exact_step` itself for the exact ones. How far the centre of mass moved, in disc scale
lengths (median of five galaxies; `theta` is how readily the tree lumps stars together):

    every pair  6e-15      theta 0.5  0.06      theta 0.7  0.3      theta 1  1.3

The theorem about the push is for three bodies in line, not for a whole tree. Pushes from
different cells partly cancel in a galaxy, which is why it drifts slowly. `_plot.py` draws it.
"""

import jax.numpy as jnp

import noether
from noether import Custom, eq, gt, lt
from noether.spec.prop import and_


def total(m, *q):
    return [jnp.sum(m * c) for c in q]


def _conserves_momentum(step, x, y, z, vx, vy, vz, m, eps, dt):
    new = step(x, y, z, vx, vy, vz, m, eps, dt)
    return and_(*[eq(a, b) for a, b in zip(total(m, *new[3:]), total(m, vx, vy, vz))])


def _coasts(step, x, y, z, vx, vy, vz, m, eps, dt):
    """The centre of mass moves in a straight line, so from rest it does not move at all."""
    new = step(x, y, z, vx, vy, vz, m, eps, dt)
    before, p = total(m, x, y, z), total(m, vx, vy, vz)
    return and_(*[eq(a, b + dt * c) for a, b, c in zip(total(m, *new[:3]), before, p)])


conserves_momentum = Custom(_conserves_momentum, "conserves_momentum")
centre_of_mass_coasts = Custom(_coasts, "centre_of_mass_coasts")


def gravity(x, y, z, m, eps):
    """The pull of every star (rows) on every star (columns), softened over a length `eps`."""
    dx, dy, dz = [q[:, None] - q[None, :] for q in (x, y, z)]
    r2 = dx**2 + dy**2 + dz**2 + eps**2
    pull = m[:, None] / (r2 * jnp.sqrt(r2))
    return [jnp.sum(pull * d, axis=0) for d in (dx, dy, dz)]


STARS = {k: ("N",) for k in ("x", "y", "z", "vx", "vy", "vz", "m")}


@noether.prove(
    conserves_momentum,
    centre_of_mass_coasts,
    shapes={**STARS, "eps": (), "dt": ()},
    assume=[lambda eps: gt(eps, 0.0)],
)
def exact_step(x, y, z, vx, vy, vz, m, eps, dt):
    """Leapfrog: drift half a step, kick, drift half a step."""
    x, y, z = x + 0.5 * dt * vx, y + 0.5 * dt * vy, z + 0.5 * dt * vz
    ax, ay, az = gravity(x, y, z, m, eps)
    vx, vy, vz = vx + dt * ax, vy + dt * ay, vz + dt * az
    x, y, z = x + 0.5 * dt * vx, y + 0.5 * dt * vy, z + 0.5 * dt * vz
    return x, y, z, vx, vy, vz


never_zero = Custom(lambda f, star, m1, m2, d1, d2: lt(f(star, m1, m2, d1, d2), 0.0), "never_zero")
balances = Custom(lambda f, star, m1, m2, d1, d2: eq(f(star, m1, m2, d1, d2), 0.0), "balances")


@noether.prove(
    never_zero,
    balances,
    shapes={k: () for k in ("star", "m1", "m2", "d1", "d2")},
    assume=[
        lambda star: gt(star, 0.0),
        lambda m1: gt(m1, 0.0),
        lambda m2: gt(m2, 0.0),
        lambda d1: gt(d1, 0.0),
        lambda d1, d2: lt(d1, d2),
    ],
    expect_fail=["balances"],
)
def leftover_push(star, m1, m2, d1, d2):
    """The net force when a star sees two others, at distances `d1` and `d2` along a line, as one."""
    centre = (m1 * d1 + m2 * d2) / (m1 + m2)
    pair_on_star = star * (m1 + m2) / centre**2
    star_on_pair = star * m1 / d1**2 + star * m2 / d2**2
    return pair_on_star - star_on_pair

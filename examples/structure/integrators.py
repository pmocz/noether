"""A Stormer-Verlet step runs backwards; a forward Euler step does not.

The velocity Verlet step for ``q'' = -w^2 q`` is symmetric: run it with ``-dt`` and it returns
to where it started, and so does reversing the momentum, stepping, and reversing again. Forward
Euler is neither, and both claims fail.
"""

import noether
from noether import Reversible

SHAPES = {"q": (), "p": (), "w": (), "dt": ()}


def flip_momentum(q, p):
    return q, -p


@noether.prove(
    Reversible(of=("q", "p"), negate="dt"),
    Reversible(of=("q", "p"), flip=flip_momentum),
    shapes=SHAPES,
)
def verlet(q, p, w, dt):
    """Kick, drift, kick."""
    p_half = p - dt / 2 * w**2 * q
    q_new = q + dt * p_half
    return q_new, p_half - dt / 2 * w**2 * q_new


@noether.prove(
    Reversible(of=("q", "p"), negate="dt"),
    Reversible(of=("q", "p"), flip=flip_momentum),
    shapes=SHAPES,
    expect_fail=["euler_step_reversible_negate_dt", "euler_step_reversible_flip"],
)
def euler_step(q, p, w, dt):
    """Forward Euler on the same oscillator."""
    return q + dt * p, p - dt * w**2 * q

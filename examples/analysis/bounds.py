"""A step that keeps its state in a box, and one that is monotone.

``Bounded``: an upwind step for advection at Courant number ``c`` in ``[0, 1]`` blends each cell
with its upwind neighbour, so a state in ``[lo, hi]`` stays there. At ``c`` up to 2 it does not:
the claim fails. A clipped value, and a gate through a sigmoid, are bounded whatever goes in.

``Monotone``: the same upwind step is monotone, since raising any cell raises no cell of the
result. The centred step, which takes half the difference on each side, is not.

``InvariantRegion``: an explicit decay of density and energy at rate ``k`` keeps both positive
while ``k dt < 1``. Allowed a step up to ``k dt < 2``, it overshoots through zero, and the claim
fails.
"""

import jax
import jax.numpy as jnp

import noether
from noether import Bounded, InvariantRegion, Monotone, ge, le, lt, positive

CFL = [lambda c: ge(c, 0.0), lambda c: le(c, 1.0)]
BOX = {"u": (lambda lo: lo, lambda hi: hi)}


@noether.prove(
    Bounded(lo=lambda lo: lo, hi=lambda hi: hi, given=BOX),
    Monotone(in_="u"),
    shapes={"u": "n", "c": (), "lo": (), "hi": ()},
    assume=CFL,
)
def upwind_box(u, c, lo, hi):
    return u - c * (u - jnp.roll(u, 1))


@noether.prove(
    Bounded(lo=lambda lo: lo, hi=lambda hi: hi, given=BOX),
    shapes={"u": "n", "c": (), "lo": (), "hi": ()},
    assume=[lambda c: ge(c, 0.0), lambda c: le(c, 2.0)],
    expect_fail=["upwind_past_cfl_bounded"],
)
def upwind_past_cfl(u, c, lo, hi):
    return u - c * (u - jnp.roll(u, 1))


@noether.prove(
    Monotone(in_="u"),
    shapes={"u": "n", "c": ()},
    assume=CFL,
    expect_fail=["centred_monotone_u"],
)
def centred(u, c):
    return u - 0.5 * c * (jnp.roll(u, -1) - jnp.roll(u, 1))


@noether.prove(Bounded(lo=-1.0, hi=1.0), shapes={"u": "n"})
def clip(u):
    return jnp.minimum(jnp.maximum(u, -1.0), 1.0)


@noether.prove(Bounded(lo=0.0, hi=1.0), shapes={"z": "n"})
def gate(z):
    return jax.nn.sigmoid(z)


@noether.prove(
    InvariantRegion(region=lambda rho, e: [positive(rho), positive(e)], of=("rho", "e"), name="positive"),
    shapes={"rho": "n", "e": "n", "k": (), "dt": ()},
    assume=[lambda k: ge(k, 0.0), lambda dt: ge(dt, 0.0), lambda k, dt: lt(k * dt, 1.0)],
)
def decay_pair(rho, e, k, dt):
    return rho * (1.0 - k * dt), e - k * dt * e


@noether.prove(
    InvariantRegion(region=lambda rho, e: [positive(rho), positive(e)], of=("rho", "e"), name="positive"),
    shapes={"rho": "n", "e": "n", "k": (), "dt": ()},
    assume=[lambda k: ge(k, 0.0), lambda dt: ge(dt, 0.0), lambda k, dt: lt(k * dt, 2.0)],
    expect_fail=["decay_pair_large_step_keeps_positive"],
)
def decay_pair_large_step(rho, e, k, dt):
    return rho * (1.0 - k * dt), e - k * dt * e

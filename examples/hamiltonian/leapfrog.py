"""Why the leapfrog does not drift: it conserves a nearby energy exactly.

For the harmonic oscillator q'' = -w^2 q, a kick-drift-kick leapfrog step does not conserve
the energy H = p^2/2 + w^2 q^2/2; the claim that it does is a control, and fails. It conserves

    H~ = p^2/2 + (w^2/2) (1 - (w dt)^2/4) q^2

exactly, for every step size, and H~ is within O(dt^2) of H. That is the reason a symplectic
integrator's energy error stays bounded however long it runs. Forward Euler, by contrast,
provably gains energy on every step, and the leapfrog provably runs backwards when dt changes
sign.
"""

import noether
from noether import Custom, eq, ge

SHAPES = {"q": (), "p": (), "w": (), "dt": ()}


def energy(q, p, w):
    return p**2 / 2 + w**2 * q**2 / 2


def shadow_energy(q, p, w, dt):
    return p**2 / 2 + w**2 * (1 - (w * dt) ** 2 / 4) * q**2 / 2


def keeps_shadow_energy(step, q, p, w, dt):
    q1, p1 = step(q, p, w, dt)
    return eq(shadow_energy(q1, p1, w, dt), shadow_energy(q, p, w, dt))


def keeps_energy(step, q, p, w, dt):
    q1, p1 = step(q, p, w, dt)
    return eq(energy(q1, p1, w), energy(q, p, w))


def reversible(step, q, p, w, dt):
    q1, p1 = step(q, p, w, dt)
    q2, p2 = step(q1, p1, w, -dt)
    return noether.and_(eq(q2, q), eq(p2, p))


def gains_energy(step, q, p, w, dt):
    q1, p1 = step(q, p, w, dt)
    return ge(energy(q1, p1, w), energy(q, p, w))


@noether.prove(
    Custom(build=keeps_shadow_energy, name="conserves_shadow_energy"),
    Custom(build=reversible, name="is_time_reversible"),
    Custom(build=keeps_energy, name="conserves_energy"),
    shapes=SHAPES,
    expect_fail=["leapfrog_conserves_energy"],
)
def leapfrog(q, p, w, dt):
    p_half = p - dt / 2 * w**2 * q
    q_new = q + dt * p_half
    return q_new, p_half - dt / 2 * w**2 * q_new


@noether.prove(
    Custom(build=gains_energy, name="gains_energy"),
    Custom(build=keeps_shadow_energy, name="conserves_shadow_energy"),
    shapes=SHAPES,
    expect_fail=["forward_euler_conserves_shadow_energy"],
)
def forward_euler(q, p, w, dt):
    return q + dt * p, p - dt * w**2 * q

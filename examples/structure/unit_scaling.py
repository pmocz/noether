"""Unit-scaling symmetry: a kernel gives the same physics in any unit system.

Measuring density in other units multiplies it by a factor `a > 0`, velocities by `b > 0`,
lengths by `c > 0`. A kernel that respects the equations it solves scales covariantly. A fixed
number added to a unitful quantity, such as an epsilon that keeps a denominator off zero, breaks
that: the answer then depends on the unit system. Each scale factor is a real argument assumed
positive, the way a symmetry with several independent factors is stated.
"""

import jax.numpy as jnp

import noether
from noether import Custom, Homogeneous, Real, eq, gt

H0 = Homogeneous(degree=0, in_=("x", "y"), scale="positive")


@noether.prove(H0, shapes={"x": "n", "y": "n"}, expect_fail=["absolute_guard_homogeneous0_x_y"])
def absolute_guard(x, y):
    """A ratio kept off zero by a fixed number: not scale invariant."""
    return x / (y + 1e-8)


@noether.prove(H0, shapes={"x": "n", "y": "n"})
def relative_guard(x, y):
    """A ratio kept off zero by a multiple of its arguments' own size: scale invariant."""
    return x / (y + 1e-8 * (jnp.abs(x) + jnp.abs(y)))


def _floor_scales(f, rho, rho_floor, a):
    return eq(f(rho=a * rho, rho_floor=a * rho_floor), a * f(rho=rho, rho_floor=rho_floor))


@noether.prove(
    Custom(name="density_units", build=_floor_scales, extra_args={"a": Real[()]}),
    shapes={"rho": "n", "rho_floor": ()},
    assume=[lambda a: gt(a, 0.0)],
)
def floored_density(rho, rho_floor):
    """A density floor, given in the same units as the density."""
    return jnp.maximum(rho, rho_floor)


def _dt_scales(f, v, cs, dx, cfl, b, c):
    return eq(b * f(v=b * v, cs=b * cs, dx=c * dx, cfl=cfl), c * f(v=v, cs=cs, dx=dx, cfl=cfl))


@noether.prove(
    Custom(name="velocity_length_units", build=_dt_scales,
           extra_args={"b": Real[()], "c": Real[()]}),
    shapes={"v": "n", "cs": "n", "dx": (), "cfl": ()},
    assume=[lambda b: gt(b, 0.0), lambda c: gt(c, 0.0), lambda cs: gt(cs, 0.0),
            lambda dx: gt(dx, 0.0)],
)
def signal_time_step(v, cs, dx, cfl):
    """A CFL time step: time scales as length over velocity."""
    return cfl * dx / (jnp.abs(v) + cs)

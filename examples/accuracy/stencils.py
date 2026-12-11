"""Finite-difference stencils, proved accurate to their order for every smooth function.

Each theorem holds for every f whose relevant derivative is bounded by M, every point x and
every step h > 0, with the error constant written out: the three-point second difference
is within h^2 M / 12 of f''(x). The controls claim an order one higher than the stencil has,
and fail on the Taylor term the stencil does not cancel.
"""

import noether
from noether import Accurate

CENTRED = {"um": -1, "u": 0, "up": 1}


@noether.prove(
    Accurate(derivative=1, order=1, at={"u": 0, "up": 1}),
    Accurate(derivative=1, order=2, at={"u": 0, "up": 1}),
    shapes={"u": (), "up": (), "h": ()},
    expect_fail=["forward_difference_order2"],
)
def forward_difference(u, up, h):
    """First order, and no better: its error has an h f''/2 term."""
    return (up - u) / h


@noether.prove(
    Accurate(derivative=1, order=2, at={"um": -1, "up": 1}),
    shapes={"um": (), "up": (), "h": ()},
)
def central_difference(um, up, h):
    return (up - um) / (2 * h)


@noether.prove(
    Accurate(derivative=1, order=2, at={"um": -0.5, "up": 0.5}),
    shapes={"um": (), "up": (), "h": ()},
)
def staggered_difference(um, up, h):
    """The face-centred difference a staggered grid takes between cell centres."""
    return (up - um) / h


@noether.prove(
    Accurate(derivative=1, order=4, at={"um2": -2, "um": -1, "up": 1, "up2": 2}),
    shapes={"um2": (), "um": (), "up": (), "up2": (), "h": ()},
)
def five_point_difference(um2, um, up, up2, h):
    return (um2 - 8 * um + 8 * up - up2) / (12 * h)


@noether.prove(
    Accurate(derivative=2, order=2, at=CENTRED),
    Accurate(derivative=2, order=4, at=CENTRED),
    shapes={"um": (), "u": (), "up": (), "h": ()},
    expect_fail=["second_difference_order4"],
)
def second_difference(um, u, up, h):
    """Second order, and no better: its error has an h^2 f''''/12 term."""
    return (um - 2 * u + up) / h**2


@noether.prove(
    Accurate(derivative=2, order=2, at=CENTRED),
    shapes={"um": (), "u": (), "up": (), "h": ()},
    expect_fail=["second_difference_sign_slip_order2"],
)
def second_difference_sign_slip(um, u, up, h):
    """One sign flipped: the stencil no longer cancels f(x), so it approximates nothing."""
    return (um - 2 * u - up) / h**2

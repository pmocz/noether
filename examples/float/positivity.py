"""Order in floats: what survives rounding exactly, and what does not.

Rounding to nearest is monotone and leaves floats where they are. So when the exact result of
an operation lies between two floats, its rounded result does too, and an inequality between
floats can survive a whole update unchanged. `Rounded(...)` asks whether it does.

* An upwind step at Courant number `0 <= c <= 1` keeps a nonnegative state nonnegative in
  every binary format: proved, with no error term.
* The same step keeps a state in `[lo, hi]` over the reals (`examples/analysis/bounds.py`), but
  not in floats. At `c = 1`, a cell `u = 1` whose upwind neighbour is `v = 2^-30` should become
  `v`; in binary32 `u - v` rounds to `u` and the step returns `0 < lo = v`. The theorem fails,
  as declared, and `NoetherFloat.binary32_upwind_undershoots` proves the counterexample.

    $ noether check examples/float/positivity.py
"""

import jax.numpy as jnp

from noether import Bounded, Preserves, Rounded, ge, le, prove

CFL = [lambda c: ge(c, 0.0), lambda c: le(c, 1.0)]
BOX = {"u": (lambda lo: lo, lambda hi: hi)}


@prove(
    Preserves("nonneg", of="u"),
    Rounded(Preserves("nonneg", of="u")),
    Bounded(lo=lambda lo: lo, hi=lambda hi: hi, given=BOX),
    Rounded(Bounded(lo=lambda lo: lo, hi=lambda hi: hi, given=BOX)),
    shapes={"u": "n", "c": (), "lo": (), "hi": ()},
    assume=CFL,
    expect_fail=["upwind_rounded_fl_bounded"],
)
def upwind_rounded(u, c, lo, hi):
    """One upwind step, `u - c (u - u_left)`."""
    return u - c * (u - jnp.roll(u, 1))

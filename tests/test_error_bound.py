"""Forward error bounds: the theorem `ErrorBound` states, the radius it proves, and how the
evaluator's radius compares with the error floats actually make.

`examples/float/error_bounds.py` and `examples/float/euler_mirror.py` check that Lean proves
the generated theorems.
"""

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

import noether
from noether import ErrorBound
from noether.ir.interp import eval_func
from noether.lean.error_bound import ErrorBoundUnsupported, flatten
from noether.lean.theorem import build_theorem
from noether.tracing import trace
from noether.typing import specs_from_shapes


def _theorem(fn, shapes):
    (o,) = ErrorBound().obligations(fn, specs_from_shapes(fn, shapes), None)
    return build_theorem(o)


def advect(u, c):
    flux = c * u
    return u - (flux - jnp.roll(flux, 1))


def saturate(u, c):
    return u / (c + u * u)


def speed(rho, mom):
    return jnp.abs(mom / rho)


def test_the_theorem_compares_the_float_and_exact_kernels():
    thm = _theorem(advect, {"u": "n", "c": ()})
    assert "Noether.Float.Near (advect_fl_err fmt u c) (advect_fl fmt u c) (advect u c)" in (
        thm.statement
    )
    assert "hsafe" not in thm.statement  # no division: no hypothesis
    err = next(d for d in thm.defs if d.startswith("noncomputable def advect_fl_err"))
    # The roll moves the flux's radius with it; each subtraction adds its own rounding.
    assert "(Tensor.roll t0_r (1 : ℤ))" in err
    assert err.count("Noether.Float.radSubT") == 2
    # One lemma per inexact binding.
    assert thm.tactic.count("have h_") == 4


def test_a_computed_denominator_needs_room():
    thm = _theorem(saturate, {"u": "n", "c": ()})
    assert "(hsafe : saturate_fl_safe fmt u c)" in thm.statement
    safe = next(d for d in thm.defs if d.startswith("noncomputable def saturate_fl_safe"))
    assert safe.rstrip().endswith("Noether.Float.Sep t1_r t1")


def test_dividing_by_an_input_needs_no_hypothesis():
    thm = _theorem(speed, {"rho": "n", "mom": "n"})
    assert "hsafe" not in thm.statement
    assert "near_div_exact" in thm.tactic


def test_an_operation_without_an_error_rule_is_refused():
    with pytest.raises(ErrorBoundUnsupported, match="no rule for"):
        _theorem(lambda u: (u * 0.5)[1:3], {"u": 4})


def test_helpers_are_flattened_into_one_chain():
    def kernel(u, v):
        return jnp.where(v > 0, v * u, -v * u)

    func = trace(kernel, specs_from_shapes(kernel, {"u": "n", "v": "n"}))
    flat = flatten(func)
    assert flat.name == "kernel_flat"
    assert not flat.subfuncs
    rng = np.random.default_rng(1)
    u, v = rng.standard_normal(8), rng.standard_normal(8)
    np.testing.assert_array_equal(eval_func(func, [u, v], {"n": 8}), eval_func(flat, [u, v], {"n": 8}))
    thm = _theorem(kernel, {"u": "n", "v": "n"})
    assert "show Noether.Float.Near (kernel_fl_err fmt u v) (kernel_flat_fl fmt u v)" in thm.tactic


def _sound(kernel, shapes, make, fmt, trials=10):
    """The evaluator's radius covers the gap between the float run and a float64 run (which
    stands in for the reals), and is not much larger than it."""
    noether.prove(ErrorBound(), shapes=shapes)(kernel)
    k = kernel.__noether__ if hasattr(kernel, "__noether__") else None
    wrapped = noether.registry()[-1]
    func = flatten(trace(wrapped.fn, wrapped.specs))
    evaluate = noether.error_bound(_Kernel(wrapped), fmt=fmt)
    ratio = 0.0
    for _ in range(trials):
        args = make()
        value, radius = evaluate(*args)
        exact = eval_func(func, [np.asarray(a, np.float64) for a in args], {"n": len(args[0])})
        gap = np.abs(value - exact)
        assert np.all(gap <= radius * (1 + 1e-9) + 1e-300), (gap - radius).max()
        ratio = max(ratio, float(np.max(gap / np.maximum(radius, 1e-300))))
    del k
    return ratio


class _Kernel:
    """A stand-in for the function `prove` returns."""

    def __init__(self, spec):
        self.__noether__ = spec


@pytest.mark.parametrize("fmt", ["float32", "float16", "bfloat16"])
def test_the_radius_covers_the_actual_error(fmt):
    rng = np.random.default_rng(0)
    f32 = lambda x: np.asarray(x, np.float32)  # noqa: E731
    ratio = _sound(
        advect, {"u": "n", "c": ()}, lambda: (f32(rng.random(64)), np.float32(0.4)), fmt
    )
    assert ratio > 0.3  # within a small factor of the error floats make
    _sound(
        saturate,
        {"u": "n", "c": ()},
        lambda: (f32(rng.standard_normal(64)), np.float32(0.3)),
        fmt,
    )

    def minmod(u):
        dl = u - jnp.roll(u, 1)
        dr = jnp.roll(u, -1) - u
        return jnp.where(dl * dr > 0, jnp.sign(dl) * jnp.minimum(jnp.abs(dl), jnp.abs(dr)), 0.0)

    _sound(minmod, {"u": "n"}, lambda: (f32(rng.standard_normal(64)),), fmt)


def test_a_denominator_within_its_radius_voids_the_bound():
    noether.prove(ErrorBound(), shapes={"u": "n", "c": ()})(saturate)
    spec = noether.registry()[-1]
    u = np.array([1.0, 2.0], np.float32)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _, radius = noether.error_bound(_Kernel(spec))(u, np.float32(-1.0))
    assert np.all(np.isinf(radius))
    assert any("hypothesis fails" in str(x.message) for x in w)


def test_a_kernel_returning_several_arrays_gets_a_radius_for_each():
    def two(u, c):
        return c * u, u - c

    noether.prove(ErrorBound(), shapes={"u": "n", "c": ()})(two)
    spec = noether.registry()[-1]
    (a, b), (ra, rb) = noether.error_bound(_Kernel(spec))(np.ones(3, np.float32), np.float32(0.1))
    assert a.shape == b.shape == ra.shape == rb.shape == (3,)
    assert np.all(ra > 0) and np.all(rb > 0)
    thm = _theorem(two, {"u": "n", "c": ()})
    assert " ∧ Noether.Float.Near " in thm.statement

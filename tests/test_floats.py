"""Float semantics: which operations round, the drift bound a conservative update gets, and
what `Rounded` refuses.

`examples/float/` checks that Lean proves the generated theorems.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from noether import Conserves, Preserves, Rounded, SpecError, UnsupportedPrimitive, sum
from noether.lean.emit import emit_float_def
from noether.lean.floats import FloatUnsupported, analyse_drift, conservation_drift
from noether.lean.theorem import build_theorem
from noether.tracing import trace
from noether.typing import specs_from_shapes


def _lowered(fn, shapes):
    return trace(fn, specs_from_shapes(fn, shapes))


def advect(u, c):
    flux = c * u
    return u - (flux - jnp.roll(flux, 1))


def _obligations(prop, fn, shapes):
    return prop.obligations(fn, specs_from_shapes(fn, shapes), None)


def test_rounded_operations_are_wrapped_and_exact_ones_are_not():
    text = emit_float_def(_lowered(advect, {"u": "n", "c": ()}))
    assert text.startswith("noncomputable def advect_fl (fmt : Noether.Float.Format)")
    assert "(Noether.Float.fl fmt ((Tensor.replicate c) * u))" in text
    assert "(Tensor.roll t0 (1 : ℤ))" in text  # a roll moves floats: no rounding
    assert text.count("Noether.Float.fl fmt") == 3


def test_a_literal_is_the_float_nearest_it():
    text = emit_float_def(_lowered(lambda u: 0.1 * u, {"u": "n"}))
    assert "fmt.rnd" in text


def test_an_operation_without_a_rounding_model_is_refused():
    with pytest.raises(UnsupportedPrimitive, match="exp in float semantics"):
        emit_float_def(_lowered(lambda u: jnp.exp(u), {"u": "n"}))


def test_the_flux_rounding_costs_nothing():
    # Both cells that share a face read the same rounded flux, so the sum cancels it.
    func = _lowered(advect, {"u": "n", "c": ()})
    drift = analyse_drift(func, func.params[0])
    assert [s.var.name for s in drift.sites] == ["t2", "t3"]
    weights = [dict(s.weight) for s in drift.sites]
    assert weights == [{(): -1}, {(): 1}]


def test_a_scaled_difference_carries_its_scale():
    def step(u, f, dt):
        return u + dt * (f - jnp.roll(f, 1))

    func = _lowered(step, {"u": "n", "f": "n", "dt": ()})
    drift = analyse_drift(func, func.params[0])
    by_op = {s.expr.op: dict(s.weight) for s in drift.sites}
    assert by_op == {"sub": {("dt",): 1}, "mul": {(): 1}, "add": {(): 1}}


def test_a_kernel_that_does_not_conserve_gets_no_drift_bound():
    func = _lowered(lambda u, c: u + c * u, {"u": "n", "c": ()})
    with pytest.raises(FloatUnsupported, match="does not conserve"):
        analyse_drift(func, func.params[0])


def test_the_drift_theorem_assumes_only_the_floats_it_needs():
    (o,) = _obligations(Rounded(Conserves(sum, of="u")), advect, {"u": "n", "c": ()})
    assert o.name == "advect_fl_conserves_u" and o.rounding == "drift"
    thm = build_theorem(o)
    assert "(hrep_u : Noether.Float.RepT fmt u)" in thm.statement
    assert "hrep_c" not in thm.statement  # the Courant number need not be a float
    assert "≤ advect_fl_roundoff fmt u c" in thm.statement
    names = [d.split(" ", 3)[2] for d in thm.defs]
    assert names == ["advect_fl", "advect_fl_roundoff"]
    drift, _ = conservation_drift(o)
    assert len(drift.sites) == 2


def test_an_order_claim_keeps_its_statement():
    def upwind(u, c):
        return u - c * (u - jnp.roll(u, 1))

    (o,) = _obligations(Rounded(Preserves("nonneg", of="u")), upwind, {"u": "n", "c": ()})
    thm = build_theorem(o)
    assert o.rounding == "order"
    assert "Tensor.Nonneg (upwind_fl fmt u c)" in thm.statement
    assert "Noether.Float.Format.le_rnd" in thm.tactic


def test_rounded_refuses_what_it_has_no_float_statement_for():
    from noether import Linear

    with pytest.raises(SpecError, match="float claims cover"):
        _obligations(Rounded(Linear(in_="u")), advect, {"u": "n", "c": ()})


def test_a_float_symmetry_keeps_its_equation():
    from noether import Equivariant, reverse

    def diffuse(u, d):
        return u + d * ((jnp.roll(u, -1) + jnp.roll(u, 1)) - 2.0 * u)

    (o,) = _obligations(Rounded(Equivariant(under=reverse(), in_="u")), diffuse, {"u": "n", "d": ()})
    thm = build_theorem(o)
    assert o.rounding == "equation"
    assert "(diffuse_fl fmt (Tensor.rev u) d)" in thm.statement
    assert "Tensor.rev (diffuse_fl fmt u d)" in thm.statement
    assert "Noether.Float.rev_fl" in thm.tactic and "ring_nf" in thm.tactic


def test_the_float32_upwind_counterexample_is_real():
    # `NoetherFloat.binary32_upwind_undershoots`, checked against NumPy's float32.
    u, v, c = np.float32(1.0), np.float32(2.0**-30), np.float32(1.0)
    out = u - c * (u - v)
    assert out.dtype == np.float32 and out == 0.0 < v


# --------------------------------------------------------------------------
# Mirror symmetry of several fields
# --------------------------------------------------------------------------


def _mirror(rho, mom):
    return jnp.flip(rho), -jnp.flip(mom)


def _flux_step(rho, mom, dt):
    a = jnp.maximum(jnp.abs(mom), jnp.roll(jnp.abs(mom), -1))

    def update(u, f):
        face = (f + jnp.roll(f, -1)) - a * (jnp.roll(u, -1) - u)
        return u - dt * (face - jnp.roll(face, 1))

    return update(rho, mom), update(mom, mom * mom / rho)


def _lopsided_step(rho, mom, dt):
    # the left cell's speed only: not a mirror of itself
    a = jnp.abs(mom)

    def update(u, f):
        face = (f + jnp.roll(f, -1)) - a * (jnp.roll(u, -1) - u)
        return u - dt * (face - jnp.roll(face, 1))

    return update(rho, mom), update(mom, mom * mom / rho)


_STEP_SHAPES = {"rho": "n", "mom": "n", "dt": ()}


def _mirror_theorem(fn):
    from noether import Equivariant

    (o,) = _obligations(Rounded(Equivariant(under=_mirror, in_=("rho", "mom"))), fn, _STEP_SHAPES)
    return o, build_theorem(o)


def test_the_mirror_of_each_field_is_read_off_the_symmetry():
    from noether.spec.properties import mirror_signs

    specs = specs_from_shapes(_flux_step, _STEP_SHAPES)
    assert mirror_signs(_mirror, ("rho", "mom"), specs) == (("rho", True), ("mom", False))
    with pytest.raises(SpecError, match="must reflect each field"):
        mirror_signs(lambda rho, mom: (jnp.roll(rho, 1), mom), ("rho", "mom"), specs)


def test_a_mirror_of_several_fields_is_a_claim_about_the_float_definition():
    o, thm = _mirror_theorem(_flux_step)
    assert o.rounding == "mirror" and o.symmetry == (("rho", True), ("mom", False))
    assert "_flux_step_fl fmt (Tensor.rev rho) (-(Tensor.rev mom)) dt =" in thm.statement
    assert "(-(Tensor.rev (_flux_step_fl fmt rho mom dt).2))" in thm.statement
    assert "hrep" not in thm.statement  # no input need be a float
    assert any(d.startswith("noncomputable def _flux_step_fl") for d in thm.defs)


def test_a_face_flux_is_matched_with_its_cells_swapped():
    _, thm = _mirror_theorem(_flux_step)
    assert "extract_lets -merge" in thm.tactic
    assert "Noether.Float.mir.add_swap" in thm.tactic
    assert "Noether.Float.mir.sub_swap" in thm.tactic
    assert "Noether.Float.mir.max_swap" in thm.tactic
    assert thm.tactic.rstrip().splitlines()[-1].strip().startswith("exact (Prod.ext")
    assert "fail" not in thm.tactic


def test_a_lopsided_scheme_fails_where_it_reads_one_side():
    _, thm = _mirror_theorem(_lopsided_step)
    last = thm.tactic.rstrip().splitlines()[-1].strip()
    assert last.startswith('fail "') and "different cells" in last


def test_the_real_mirror_claim_compares_every_field():
    from noether import Equivariant

    (o,) = _obligations(Equivariant(under=_mirror, in_=("rho", "mom")), _flux_step, _STEP_SHAPES)
    assert o.name == "_flux_step_equivariant_rho_mom"
    assert not o.rounding

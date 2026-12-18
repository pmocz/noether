import Noether.Float.Format
import FloatLib.Floats.Formats.BinaryInterchange.Analysis.StandardModel
import FloatLib.Floats.Formats.BinaryInterchange.DirectedSemantics.Positive
import FloatLib.Floats.Formats.BinaryInterchange.Arithmetic.Semantics
import FloatLib.Floats.Formats.BinaryInterchange.Format.Catalog
import FloatLib.Floats.Formats.BinaryInterchange.Analysis.Absorption

/-!
# IEEE formats, from FloatLib

The float theorems Noether generates hold for every `Noether.Float.Format`. This module builds
the formats a JAX program runs in from FloatLib's rounding onto a binary grid,
`FloatLib.Floats.Formats.BinaryInterchange.Model.roundAt`, and proves every field of
`Format` from FloatLib's theorems: `binary32` (JAX's default `float32`), `binary64`, `binary16`
and `bfloat16`.

It also restates FloatLib's refinement theorems in Noether's terms: for an IEEE descriptor, the
bit-level `add`, `sub` and `mul` of two finite floats with a finite result decode to
`rnd` of the exact real result. That is the link between `fl M (a + b)` in a generated theorem
and what IEEE hardware computes. It needs the result to be finite: no overflow.

This is the only module of Noether that imports FloatLib. The generated theorems do not need
it, since they quantify over every format; it is what instantiates them.
-/

open FloatLib.Floats
open FloatLib.Floats.Formats.BinaryInterchange

namespace Noether.Float

/-- The format of a FloatLib binary descriptor, rounding to nearest, ties to even. -/
noncomputable def ofFloatLib (fmt : FloatFormat) : Format where
  rnd x := Model.roundAt fmt x
  u := Model.unitRoundoffAt fmt
  eta := Model.underflowErrorAt fmt
  u_nonneg := (Model.unitRoundoffAt_pos fmt).le
  eta_nonneg := (Model.underflowErrorAt_pos fmt).le
  mono := fun _ _ h => Model.roundAt_mono fmt h
  rnd_neg := fun x => by
    simp only [Model.roundAt_neg, Model.IEEERoundingMode.negate_nearest]
  rnd_rnd := fun x => Model.roundAt_of_genericFormat fmt (Model.genericFormat_roundAt fmt x)
  err := Model.abs_roundAt_sub_le_unitRoundoffAt fmt
  err_add := fun x y hx hy => by
    have gx := Model.genericFormat_roundAt fmt x
    have gy := Model.genericFormat_roundAt fmt y
    rw [hx] at gx
    rw [hy] at gy
    obtain ⟨δ, h, hδ⟩ := Model.roundAt_add_eq_mul_one_add fmt gx gy
    rw [h, show (x + y) * (1 + δ) - (x + y) = (x + y) * δ by ring, abs_mul, mul_comm]
    exact mul_le_mul_of_nonneg_right hδ (abs_nonneg _)

/-- IEEE binary32, JAX's `float32`: `u = 2^-24`. -/
noncomputable def binary32 : Format := ofFloatLib FloatFormat.binary32

/-- IEEE binary64, JAX's `float64`: `u = 2^-53`. -/
noncomputable def binary64 : Format := ofFloatLib FloatFormat.binary64

/-- IEEE binary16, JAX's `float16`: `u = 2^-11`. -/
noncomputable def binary16 : Format := ofFloatLib FloatFormat.binary16

/-- Bfloat16, JAX's `bfloat16`: `u = 2^-8`. -/
noncomputable def bfloat16 : Format := ofFloatLib FloatFormat.bfloat16

theorem binary32_u : binary32.u = 2 ^ (-24 : ℤ) := by
  simp [binary32, ofFloatLib, Model.unitRoundoffAt_eq, FloatFormat.binary32]

/-! ## The link to IEEE arithmetic

A generated theorem rounds each exact result with `rnd`. FloatLib proves that this is what its
bit-level IEEE operations compute, when the result is finite. -/

section IEEE

variable {fmt : FloatFormat} (x y : Model fmt) (hfmt : fmt.isIEEE = true)

include hfmt

theorem ieee_add (hfin : Model.isFinite (Model.add x y) = true) :
    Model.toReal (Model.add x y) = (ofFloatLib fmt).rnd (Model.toReal x + Model.toReal y) :=
  Model.toReal_add_eq_roundAt x y hfmt hfin

theorem ieee_mul (hfin : Model.isFinite (Model.mul x y) = true) :
    Model.toReal (Model.mul x y) = (ofFloatLib fmt).rnd (Model.toReal x * Model.toReal y) :=
  Model.toReal_mul_eq_roundAt x y hfmt hfin

end IEEE

/-! ## Counterexamples

A float theorem Noether cannot prove may be false. These are binary32 inputs on which it is. -/

/-- In binary32, `1 + b` rounds back to `1` for `-2^-25 ≤ b ≤ 2^-24`: the floats next to 1 are
`1 - 2^-24` and `1 + 2^-23`, and ties go to 1, whose last bit is even. -/
theorem binary32_rnd_one_add {b : ℝ} (hlo : -(2 ^ (-25 : ℤ)) ≤ b) (hhi : b ≤ 2 ^ (-24 : ℤ)) :
    binary32.rnd (1 + b) = 1 := by
  have h := Model.roundAt_bpow_add_eq_of_le FloatFormat.binary32 (k := 0) (b := b)
    (by decide) ?_ ?_
  · simpa [binary32, ofFloatLib, Model.bpow] using h
  all_goals
    rw [Model.ulpAt_bpow]
    have h23 : max ((0 : ℤ) - (FloatFormat.binary32.fracWidth : ℤ))
        FloatFormat.binary32.minSubnormalExponent = -23 := by decide
    rw [h23]
    simp only [Model.bpow, Formats.Flocq.bpow, FloatLib.Numerics.binaryRadix,
      FloatLib.Numerics.Radix.toReal]
    norm_num at hlo hhi ⊢
  · linarith
  · linarith

/-- In binary32, `1 - 2^-30` rounds back to `1`. -/
theorem binary32_rnd_one_sub : binary32.rnd (1 - 2 ^ (-30 : ℤ)) = 1 := by
  rw [sub_eq_add_neg]
  apply binary32_rnd_one_add <;> norm_num

/-- Powers of two from `2^-149` up are binary32 floats. -/
theorem binary32_rep_two_zpow {e : ℤ} (he : -149 ≤ e) : binary32.Rep (2 ^ e) := by
  have hmin : FloatFormat.binary32.minSubnormalExponent = -149 := by decide
  have g := Model.genericFormat_bpow FloatFormat.binary32 (e := e) (hmin ▸ he)
  exact Model.roundAt_of_genericFormat FloatFormat.binary32 g

/-- `2^-30` is a binary32 float. -/
theorem binary32_rep_two_pow : binary32.Rep (2 ^ (-30 : ℤ)) :=
  binary32_rep_two_zpow (by norm_num)

/-- **The upwind step leaves its box in binary32.** At Courant number `c = 1`, a cell `u = 1`
whose upwind neighbour is `v = 2^-30` should become `v`. In binary32 `u - v` rounds to `u`, so
the step returns `0`, below every bound `lo ≤ v` with `lo > 0`. Positivity survives rounding
(`Rounded(Preserves)` proves it); this lower bound does not. -/
theorem binary32_upwind_undershoots :
    binary32.rnd (1 - binary32.rnd (1 * binary32.rnd (1 - 2 ^ (-30 : ℤ)))) = 0 ∧
      (0 : ℝ) < 2 ^ (-30 : ℤ) := by
  refine ⟨?_, by positivity⟩
  have one : binary32.rnd 1 = 1 := by simp [binary32, ofFloatLib]
  rw [binary32_rnd_one_sub, one_mul, one, sub_self, Format.rnd_zero]

/-- **Float addition is not associative, and a 2-D update shows it.** An update that adds its
x flux difference to `F` before its y difference computes `(F + x) + y`; swapping the axes
computes `(F + y) + x`. With `F = 1`, `x = 2^-26` and `y = -1`, binary32 gives `0` one way and
`2^-26` the other: `1 + 2^-26` rounds to `1` before the `-1` cancels it. So the x↔y symmetry
of a square-grid update, a theorem over the reals, is false in floats unless the update adds
the two directions symmetrically. -/
theorem binary32_add_order :
    binary32.rnd (binary32.rnd (1 + 2 ^ (-26 : ℤ)) + -1) = 0 ∧
      binary32.rnd (binary32.rnd (1 + -1) + 2 ^ (-26 : ℤ)) = 2 ^ (-26 : ℤ) := by
  constructor
  · rw [binary32_rnd_one_add (by norm_num) (by norm_num), add_neg_cancel, Format.rnd_zero]
  · rw [add_neg_cancel, Format.rnd_zero, zero_add]
    exact binary32_rep_two_zpow (by norm_num)

end Noether.Float

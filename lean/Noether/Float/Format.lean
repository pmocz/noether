import Noether.Tensor
import Noether.Lemmas.Sum

/-!
# Floating-point formats

The rest of Noether models every float as a real number. This file is where rounding comes in.

A `Format` is a binary floating-point format with round-to-nearest, ties to even (the IEEE
default, and what JAX does): the map `rnd` that rounds a real to the nearest float of the
format. A kernel's *float semantics* rounds the exact result of every arithmetic operation with
`rnd`. Its real semantics does not. Theorems about the float semantics are stated for **every**
`Format`, so one proof covers binary16, bfloat16, binary32 and binary64, each with its own
unit roundoff `u`.

The structure records only what the proofs use, and every field is a theorem about the real
rounding of FloatLib (`FloatLib.Floats.Formats.BinaryInterchange.Model.roundAt`). FloatLib
proves that rounding agrees with its bit-level IEEE `add`, `sub`, `mul`, `div` and `sqrt` on
finite results. `Noether/Float/Binary.lean` builds the instances from it.

* `mono`: rounding is monotone. Order properties (signs, bounds, clamps) survive it.
* `rnd_neg`: rounding to nearest-even is odd. Mirror symmetries survive it.
* `rnd_rnd`: a float rounds to itself.
* `err`: the standard model with gradual underflow, `|rnd x - x| ≤ u |x| + η`.
* `err_add`: the sum of two floats rounds with relative error `u` alone. Below the normal range
  the sum is itself a float, so the underflow term vanishes.

**What the float semantics leaves out.** The grid has no largest float: a result that would
overflow to `inf` in hardware is rounded as if the exponent range went on. So every float
theorem assumes that no operation overflows. It also assumes that each operation rounds once:
no fused multiply-add contraction, and no flushing of subnormals to zero.
-/

namespace Noether.Float

/-- A binary floating-point format with round-to-nearest, ties to even. -/
structure Format where
  /-- Rounding of a real to the nearest float of the format, ties to even. -/
  rnd : ℝ → ℝ
  /-- The unit roundoff, `2^-p` for precision `p`: `2^-24` for binary32. -/
  u : ℝ
  /-- Half the least subnormal: `2^-150` for binary32. -/
  eta : ℝ
  u_nonneg : 0 ≤ u
  eta_nonneg : 0 ≤ eta
  mono : Monotone rnd
  rnd_neg : ∀ x, rnd (-x) = -rnd x
  rnd_rnd : ∀ x, rnd (rnd x) = rnd x
  err : ∀ x, |rnd x - x| ≤ u * |x| + eta
  err_add : ∀ x y, rnd x = x → rnd y = y → |rnd (x + y) - (x + y)| ≤ u * |x + y|

namespace Format

/-- Exact arithmetic, as a format whose rounding does nothing. Every theorem about the float
semantics `k_fl fmt` holds at `exact`, where `k_fl exact` is the real-number kernel `k`: a
float claim proved for every format includes the claim about the reals. -/
def exact : Format where
  rnd := id
  u := 0
  eta := 0
  u_nonneg := le_refl 0
  eta_nonneg := le_refl 0
  mono := monotone_id
  rnd_neg _ := rfl
  rnd_rnd _ := rfl
  err x := by simp
  err_add x y _ _ := by simp

@[simp] theorem exact_rnd (x : ℝ) : exact.rnd x = x := rfl

variable (M : Format)

/-- `x` is a float of the format. -/
def Rep (x : ℝ) : Prop := M.rnd x = x

theorem rnd_zero : M.rnd 0 = 0 := by
  have h := M.rnd_neg 0
  rw [neg_zero] at h
  linarith

theorem rep_rnd (x : ℝ) : M.Rep (M.rnd x) := M.rnd_rnd x

theorem rep_zero : M.Rep 0 := M.rnd_zero

variable {M}

theorem Rep.neg {x : ℝ} (h : M.Rep x) : M.Rep (-x) := by
  unfold Rep at *
  rw [M.rnd_neg, h]

theorem Rep.max {x y : ℝ} (hx : M.Rep x) (hy : M.Rep y) : M.Rep (max x y) := by
  rcases le_total x y with h | h
  · rwa [max_eq_right h]
  · rwa [max_eq_left h]

theorem Rep.min {x y : ℝ} (hx : M.Rep x) (hy : M.Rep y) : M.Rep (min x y) := by
  rcases le_total x y with h | h
  · rwa [min_eq_left h]
  · rwa [min_eq_right h]

theorem Rep.abs {x : ℝ} (h : M.Rep x) : M.Rep |x| := by
  rcases le_total 0 x with h0 | h0
  · rwa [abs_of_nonneg h0]
  · rw [abs_of_nonpos h0]; exact h.neg

theorem rnd_nonneg {x : ℝ} (h : 0 ≤ x) : 0 ≤ M.rnd x := by
  have := M.mono h
  rwa [M.rnd_zero] at this

theorem rnd_nonpos {x : ℝ} (h : x ≤ 0) : M.rnd x ≤ 0 := by
  have := M.mono h
  rwa [M.rnd_zero] at this

/-- A real below a float rounds to at most that float. -/
theorem rnd_le {x y : ℝ} (h : x ≤ y) (hy : M.Rep y) : M.rnd x ≤ y := by
  have := M.mono h
  rwa [hy] at this

/-- A real above a float rounds to at least that float. -/
theorem le_rnd {x y : ℝ} (h : y ≤ x) (hy : M.Rep y) : y ≤ M.rnd x := by
  have := M.mono h
  rwa [hy] at this

/-- The difference of two floats rounds with relative error `u` and no underflow term. -/
theorem err_sub {x y : ℝ} (hx : M.Rep x) (hy : M.Rep y) :
    |M.rnd (x - y) - (x - y)| ≤ M.u * |x - y| := by
  simpa [sub_eq_add_neg] using M.err_add x (-y) hx hy.neg

end Format

/-! ## Tensors of floats -/

open Noether.Tensor

variable {s : Shape}

/-- Round every entry: the float result of an elementwise operation, `fl M (a + b)`. -/
@[implicit_reducible] def fl (M : Format) (t : Tensor s) : Tensor s := fun i => M.rnd (t i)

@[simp] theorem fl_apply (M : Format) (t : Tensor s) (i : Idx s) : fl M t i = M.rnd (t i) := rfl

/-- Every entry is a float. -/
def RepT (M : Format) (t : Tensor s) : Prop := ∀ i, M.Rep (t i)

/-- The sum of the magnitudes, `‖t‖₁`. -/
def asum (t : Tensor s) : ℝ := ∑ i, |t i|

theorem asum_nonneg (t : Tensor s) : 0 ≤ asum t :=
  Finset.sum_nonneg fun i _ => abs_nonneg (t i)

section RepT

variable {M : Format}

theorem repT_fl (M : Format) (t : Tensor s) : RepT M (fl M t) := fun i => M.rep_rnd (t i)

theorem repT_replicate {c : ℝ} (h : M.Rep c) : RepT M (replicate c : Tensor s) := fun _ => h

theorem repT_neg {t : Tensor s} (h : RepT M t) : RepT M (-t) := fun i => (h i).neg

theorem repT_map_neg {t : Tensor s} (h : RepT M t) : RepT M (map (fun x => -x) t) :=
  fun i => (h i).neg

theorem repT_roll {n : ℕ} {t : Tensor [n]} (h : RepT M t) (k : ℤ) : RepT M (t.roll k) :=
  fun _ => h _

theorem repT_rev {n : ℕ} {t : Tensor [n]} (h : RepT M t) : RepT M t.rev := fun _ => h _

/-- Rounding is pointwise, so it commutes with a reflection. -/
theorem rev_fl {n : ℕ} (M : Format) (t : Tensor [n]) : (fl M t).rev = fl M t.rev := rfl

theorem repT_roll0 {n : ℕ} {s : Shape} {t : Tensor (n :: s)} (h : RepT M t) (k : ℤ) :
    RepT M (t.roll0 k) := fun _ => h _

theorem repT_roll1 {n m : ℕ} {s : Shape} {t : Tensor (n :: m :: s)} (h : RepT M t) (k : ℤ) :
    RepT M (t.roll1 k) := fun _ => h _

end RepT

/-! ## Rounding error of a whole tensor

`err_fl` bounds the total error of rounding every entry of a tensor; `err_fl_add` and
`err_fl_sub` sharpen it for the sum or difference of two tensors of floats, which has no
underflow term. These are the per-operation facts a roundoff bound adds up. -/

/-- The total rounding error of a tensor. -/
theorem err_fl (M : Format) (v : Tensor s) :
    |(fl M v).sum - v.sum| ≤ M.u * asum v + (Fintype.card (Idx s) : ℝ) * M.eta := by
  have h : (fl M v).sum - v.sum = ∑ i, (M.rnd (v i) - v i) := by
    simp [Tensor.sum, Finset.sum_sub_distrib]
  rw [h]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc ∑ i, |M.rnd (v i) - v i| ≤ ∑ i, (M.u * |v i| + M.eta) :=
        Finset.sum_le_sum fun i _ => M.err (v i)
    _ = M.u * asum v + (Fintype.card (Idx s) : ℝ) * M.eta := by
        simp [asum, Finset.sum_add_distrib, Finset.mul_sum, Finset.card_univ]

/-- The total rounding error of a sum of two tensors of floats. -/
theorem err_fl_add (M : Format) {a b : Tensor s} (ha : RepT M a) (hb : RepT M b) :
    |(fl M (a + b)).sum - (a + b).sum| ≤ M.u * asum (a + b) := by
  have h : (fl M (a + b)).sum - (a + b).sum = ∑ i, (M.rnd (a i + b i) - (a i + b i)) := by
    simp [Tensor.sum, Finset.sum_sub_distrib]
  rw [h]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc ∑ i, |M.rnd (a i + b i) - (a i + b i)| ≤ ∑ i, M.u * |a i + b i| :=
        Finset.sum_le_sum fun i _ => M.err_add _ _ (ha i) (hb i)
    _ = M.u * asum (a + b) := by simp [asum, Finset.mul_sum]

/-- The total rounding error of a difference of two tensors of floats. -/
theorem err_fl_sub (M : Format) {a b : Tensor s} (ha : RepT M a) (hb : RepT M b) :
    |(fl M (a - b)).sum - (a - b).sum| ≤ M.u * asum (a - b) := by
  have h : (fl M (a - b)).sum - (a - b).sum = ∑ i, (M.rnd (a i - b i) - (a i - b i)) := by
    simp [Tensor.sum, Finset.sum_sub_distrib]
  rw [h]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc ∑ i, |M.rnd (a i - b i) - (a i - b i)| ≤ ∑ i, M.u * |a i - b i| :=
        Finset.sum_le_sum fun i _ => Format.err_sub (ha i) (hb i)
    _ = M.u * asum (a - b) := by simp [asum, Finset.mul_sum]

/-- One step of a drift bound: the error `E` of a rounding, carried into the sum with weight
`w`, adds `|w|` times its bound. A generated drift proof chains one step per rounding. -/
theorem abs_wsum_step {w E R B C : ℝ} (hE : |E| ≤ B) (hR : |R| ≤ C) :
    |w * E + R| ≤ |w| * B + C := by
  calc |w * E + R| ≤ |w * E| + |R| := abs_add_le _ _
    _ ≤ |w| * B + C := by rw [abs_mul]; gcongr

/-- The end of the chain: no roundings left. -/
theorem abs_wsum_nil : |(0 : ℝ)| ≤ 0 := le_of_eq abs_zero

end Noether.Float

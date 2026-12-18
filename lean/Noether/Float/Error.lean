import Noether.Float.Format

/-!
# Forward error of a float kernel

`k_fl fmt x` is what a kernel computes in floats; `k x` is what it computes over the reals. This
file bounds the gap between them, entry by entry, for every kernel built from correctly rounded
arithmetic and the operations that only move, pick or negate values.

The bound runs alongside the float computation: every value `x̂` the float run computes gets a
*radius* `r`, a bound on how far it can be from the value `x` the exact run computes:
`|x̂ - x| ≤ r`, written `NearR r x̂ x` (`Near r x̂ x` for tensors, entry by entry). Inputs
start at radius `0`, as both runs read the same input. Each operation then has

* a radius function, `radAdd M a b ra rb` for `fl (a + b)`, from the operands the float run
  computed and their radii, and
* a lemma, `nearR_add`: operands within their radii give a result within the new radius.

A radius has two parts. The rounding of the operation itself costs `radRnd M y = u |y| + eta`
at the exact result `y` of the float operands, the standard model with gradual underflow. The
errors already in the operands are carried through the operation: added for `+` and `-`,
scaled by the other operand for `*`, divided by what is left of the denominator for `/`.

A generated proof chains one lemma per binding of the kernel. The radius it proves is a real
expression in the float run's own values: a *running* error bound, which can be evaluated
alongside the computation, and which is small exactly when the computation is well conditioned.

Division needs its denominator to stay away from zero: `rb < |b|`, so that the exact
denominator cannot be `0`. That is the one hypothesis an error theorem can need. A square root
needs none: its radius `sqrtRad` stays finite at `0`, where `√` is not Lipschitz, through the
bound `|√a - √b| ≤ √|a - b|`.

A comparison of two inexact values may come out differently in the two runs. `nearR_ite_flip`
covers a `select` on such a condition: the radius pays for the gap between the two branches.
-/

namespace Noether.Float

open Noether.Tensor

/-! ## Scalars -/

/-- The error rounding can make at `y`: `|rnd y - y| ≤ radRnd M y`. -/
noncomputable def radRnd (M : Format) (y : ℝ) : ℝ := M.u * |y| + M.eta

/-- `x` is within `r` of `y`. -/
def NearR (r x y : ℝ) : Prop := |x - y| ≤ r

theorem radRnd_nonneg (M : Format) (y : ℝ) : 0 ≤ radRnd M y :=
  add_nonneg (mul_nonneg M.u_nonneg (abs_nonneg y)) M.eta_nonneg

theorem NearR.nonneg {r x y : ℝ} (h : NearR r x y) : 0 ≤ r := (abs_nonneg _).trans h

theorem nearR_refl (x : ℝ) : NearR 0 x x := by simp [NearR]

/-- A literal, rounded to the format. -/
theorem nearR_lit (M : Format) (c : ℝ) : NearR (radRnd M c) (M.rnd c) c := M.err c

/-- Rounding an inexact value adds the rounding error at the value rounded. -/
theorem NearR.rnd (M : Format) {r x y : ℝ} (h : NearR r x y) :
    NearR (radRnd M x + r) (M.rnd x) y := by
  unfold NearR at *
  calc |M.rnd x - y| = |(M.rnd x - x) + (x - y)| := by ring_nf
    _ ≤ |M.rnd x - x| + |x - y| := abs_add_le _ _
    _ ≤ radRnd M x + r := add_le_add (M.err x) h

noncomputable def radAdd (M : Format) (a b ra rb : ℝ) : ℝ := radRnd M (a + b) + (ra + rb)
noncomputable def radSub (M : Format) (a b ra rb : ℝ) : ℝ := radRnd M (a - b) + (ra + rb)
noncomputable def radMul (M : Format) (a b ra rb : ℝ) : ℝ :=
  radRnd M (a * b) + (|a| * rb + ra * |b| + ra * rb)
noncomputable def radDiv (M : Format) (a b ra rb : ℝ) : ℝ :=
  radRnd M (a / b) + (ra + |a / b| * rb) / (|b| - rb)
/-- A division by a value both runs agree on: no separation needed. -/
noncomputable def radDivE (M : Format) (a b ra : ℝ) : ℝ := radRnd M (a / b) + ra / |b|
noncomputable def radSq (M : Format) (a ra : ℝ) : ℝ := radRnd M (a ^ (2 : ℕ)) + (2 * |a| * ra + ra ^ (2 : ℕ))
/-- How far `√` can move a value `a` known to radius `ra`. -/
noncomputable def sqrtRad (a ra : ℝ) : ℝ :=
  if 0 < a then min (ra / Real.sqrt a) (Real.sqrt ra) else Real.sqrt ra
/-- How far `sign` can move: not at all once the value is further from zero than its radius,
and at most from `-1` to `1` otherwise. -/
noncomputable def radSign (a ra : ℝ) : ℝ := if ra < |a| then 0 else 2
noncomputable def radSqrt (M : Format) (a ra : ℝ) : ℝ := radRnd M (Real.sqrt a) + sqrtRad a ra

section Scalar

variable {M : Format} {a a' b b' ra rb : ℝ}

theorem nearR_add (ha : NearR ra a a') (hb : NearR rb b b') :
    NearR (radAdd M a b ra rb) (M.rnd (a + b)) (a' + b') := by
  refine NearR.rnd M ?_
  unfold NearR at *
  calc |a + b - (a' + b')| = |(a - a') + (b - b')| := by ring_nf
    _ ≤ ra + rb := (abs_add_le _ _).trans (add_le_add ha hb)

theorem nearR_sub (ha : NearR ra a a') (hb : NearR rb b b') :
    NearR (radSub M a b ra rb) (M.rnd (a - b)) (a' - b') := by
  refine NearR.rnd M ?_
  unfold NearR at *
  calc |a - b - (a' - b')| = |(a - a') - (b - b')| := by ring_nf
    _ ≤ |a - a'| + |b - b'| := abs_sub _ _
    _ ≤ ra + rb := add_le_add ha hb

theorem nearR_mul (ha : NearR ra a a') (hb : NearR rb b b') :
    NearR (radMul M a b ra rb) (M.rnd (a * b)) (a' * b') := by
  refine NearR.rnd M ?_
  have hra := ha.nonneg
  unfold NearR at *
  have hb' : |b'| ≤ |b| + rb := by
    have := abs_sub_abs_le_abs_sub b' b
    rw [abs_sub_comm] at hb
    linarith
  calc |a * b - a' * b'| = |a * (b - b') + (a - a') * b'| := by ring_nf
    _ ≤ |a * (b - b')| + |(a - a') * b'| := abs_add_le _ _
    _ = |a| * |b - b'| + |a - a'| * |b'| := by rw [abs_mul, abs_mul]
    _ ≤ |a| * rb + ra * (|b| + rb) := by gcongr
    _ = |a| * rb + ra * |b| + ra * rb := by ring

theorem nearR_sq (ha : NearR ra a a') :
    NearR (radSq M a ra) (M.rnd (a ^ (2 : ℕ))) (a' ^ (2 : ℕ)) := by
  refine NearR.rnd M ?_
  have hra := ha.nonneg
  unfold NearR at *
  have ha' : |a'| ≤ |a| + ra := by
    have := abs_sub_abs_le_abs_sub a' a
    rw [abs_sub_comm] at ha
    linarith
  calc |a ^ 2 - a' ^ 2| = |a - a'| * |a + a'| := by rw [← abs_mul]; ring_nf
    _ ≤ ra * (|a| + |a'|) := by gcongr; exact abs_add_le _ _
    _ ≤ ra * (|a| + (|a| + ra)) := by gcongr
    _ = 2 * |a| * ra + ra ^ 2 := by ring

theorem nearR_div (ha : NearR ra a a') (hb : NearR rb b b') (hsep : rb < |b|) :
    NearR (radDiv M a b ra rb) (M.rnd (a / b)) (a' / b') := by
  refine NearR.rnd M ?_
  have hra := ha.nonneg
  have hrb := hb.nonneg
  unfold NearR at *
  have hb0 : b ≠ 0 := by
    intro h; rw [h, abs_zero] at hsep; linarith
  have hb'lo : |b| - rb ≤ |b'| := by
    have := abs_sub_abs_le_abs_sub b b'
    linarith
  have hgap : 0 < |b| - rb := by linarith
  have hb'0 : b' ≠ 0 := by
    intro h; rw [h, abs_zero] at hb'lo; linarith
  have key : a / b - a' / b' = ((a - a') + a / b * (b' - b)) / b' := by
    field_simp
    ring
  rw [key, abs_div]
  have hnum : |(a - a') + a / b * (b' - b)| ≤ ra + |a / b| * rb := by
    calc |(a - a') + a / b * (b' - b)| ≤ |a - a'| + |a / b * (b' - b)| := abs_add_le _ _
      _ = |a - a'| + |a / b| * |b - b'| := by rw [abs_mul, abs_sub_comm b' b]
      _ ≤ ra + |a / b| * rb := by gcongr
  calc |(a - a') + a / b * (b' - b)| / |b'| ≤ (ra + |a / b| * rb) / |b'| := by gcongr
    _ ≤ (ra + |a / b| * rb) / (|b| - rb) := by
        gcongr

/-- Dividing by a value both runs agree on scales the error by its size. At `b = 0` both
quotients are `0` in Lean, and so is the radius's second part. -/
theorem nearR_div_exact (b : ℝ) (ha : NearR ra a a') :
    NearR (radDivE M a b ra) (M.rnd (a / b)) (a' / b) := by
  refine NearR.rnd M ?_
  unfold NearR at *
  rw [← sub_div, abs_div]
  exact div_le_div_of_nonneg_right ha (abs_nonneg b)

/-- `√` is ½-Hölder: it moves two values at most the square root of their distance apart. -/
theorem abs_sqrt_sub_sqrt_le (x y : ℝ) : |Real.sqrt x - Real.sqrt y| ≤ Real.sqrt |x - y| := by
  wlog hxy : Real.sqrt y ≤ Real.sqrt x generalizing x y
  · rw [abs_sub_comm, abs_sub_comm x y]
    exact this y x (le_of_not_ge hxy)
  rw [abs_of_nonneg (sub_nonneg.2 hxy)]
  rw [Real.le_sqrt (sub_nonneg.2 hxy) (abs_nonneg _)]
  have h1 : Real.sqrt x ^ 2 = max x 0 := Real.sq_sqrt'
  have h2 : Real.sqrt y ^ 2 = max y 0 := Real.sq_sqrt'
  have hy0 := Real.sqrt_nonneg y
  have hmax : max x 0 - max y 0 ≤ |x - y| := by
    have := abs_max_sub_max_le_abs x y 0
    exact (le_abs_self _).trans this
  nlinarith

theorem nearR_sqrtExact (ha : NearR ra a a') :
    NearR (sqrtRad a ra) (Real.sqrt a) (Real.sqrt a') := by
  have hra := ha.nonneg
  unfold NearR at *
  have hhol : |Real.sqrt a - Real.sqrt a'| ≤ Real.sqrt ra :=
    (abs_sqrt_sub_sqrt_le a a').trans (Real.sqrt_le_sqrt ha)
  unfold sqrtRad
  split_ifs with hpos
  · refine le_min ?_ hhol
    have hs : 0 < Real.sqrt a := Real.sqrt_pos.2 hpos
    rw [le_div_iff₀ hs]
    have hs' := Real.sqrt_nonneg a'
    have h1 : Real.sqrt a ^ 2 = a := Real.sq_sqrt hpos.le
    have h2 : Real.sqrt a' ^ 2 = max a' 0 := Real.sq_sqrt'
    -- |√a - √a'| (√a + √a') = |a - max a' 0| ≤ |a - a'|, and √a ≤ √a + √a'.
    have hprod : |Real.sqrt a - Real.sqrt a'| * (Real.sqrt a + Real.sqrt a') ≤ ra := by
      rw [← abs_of_nonneg (add_nonneg hs.le hs'), ← abs_mul]
      have : (Real.sqrt a - Real.sqrt a') * (Real.sqrt a + Real.sqrt a') = a - max a' 0 := by
        nlinarith
      rw [this]
      have hm : |a - max a' 0| ≤ |a - a'| := by
        have := abs_max_sub_max_le_abs a a' 0
        rwa [max_eq_left hpos.le] at this
      exact hm.trans ha
    calc |Real.sqrt a - Real.sqrt a'| * Real.sqrt a
        ≤ |Real.sqrt a - Real.sqrt a'| * (Real.sqrt a + Real.sqrt a') := by
          gcongr; linarith
      _ ≤ ra := hprod
  · exact hhol

theorem nearR_sqrt (ha : NearR ra a a') :
    NearR (radSqrt M a ra) (M.rnd (Real.sqrt a)) (Real.sqrt a') :=
  (nearR_sqrtExact ha).rnd M

theorem nearR_sign (ha : NearR ra a a') : NearR (radSign a ra) (Real.sign a) (Real.sign a') := by
  unfold NearR radSign at *
  split_ifs with h
  · rcases lt_trichotomy a 0 with ha0 | ha0 | ha0
    · rw [abs_of_neg ha0] at h
      have h1 : a' < 0 := by rw [abs_le] at ha; linarith
      rw [Real.sign_of_neg ha0, Real.sign_of_neg h1]; simp
    · rw [ha0, abs_zero] at h; linarith [(abs_nonneg (a - a')).trans ha]
    · rw [abs_of_pos ha0] at h
      have h1 : 0 < a' := by rw [abs_le] at ha; linarith
      rw [Real.sign_of_pos ha0, Real.sign_of_pos h1]; simp
  · rcases Real.sign_apply_eq a with h1 | h1 | h1 <;>
    rcases Real.sign_apply_eq a' with h2 | h2 | h2 <;>
    · rw [h1, h2]; norm_num

theorem nearR_neg (ha : NearR ra a a') : NearR ra (-a) (-a') := by
  unfold NearR at *
  rw [show -a - -a' = -(a - a') by ring, abs_neg]
  exact ha

theorem nearR_abs (ha : NearR ra a a') : NearR ra |a| |a'| :=
  (abs_abs_sub_abs_le_abs_sub a a').trans ha

theorem nearR_max (ha : NearR ra a a') (hb : NearR rb b b') :
    NearR (max ra rb) (max a b) (max a' b') := by
  unfold NearR at *
  calc |max a b - max a' b'| ≤ max |a - a'| |b - b'| := abs_max_sub_max_le_max a b a' b'
    _ ≤ max ra rb := max_le_max ha hb

theorem nearR_min (ha : NearR ra a a') (hb : NearR rb b b') :
    NearR (max ra rb) (min a b) (min a' b') := by
  unfold NearR at *
  calc |min a b - min a' b'| ≤ max |a - a'| |b - b'| := abs_min_sub_min_le_max a b a' b'
    _ ≤ max ra rb := max_le_max ha hb

/-- A choice on a condition both runs agree on. -/
theorem nearR_ite (c : Bool) (ha : NearR ra a a') (hb : NearR rb b b') :
    NearR (if c then ra else rb) (if c then a else b) (if c then a' else b') := by
  cases c <;> simpa

/-- A choice on a condition the two runs may disagree on: the radius pays for the gap between
the branches the float run computed. -/
theorem nearR_ite_flip (c c' : Bool) (ha : NearR ra a a') (hb : NearR rb b b') :
    NearR (max ra rb + |a - b|) (if c then a else b) (if c' then a' else b') := by
  have hra := ha.nonneg
  have hrb := hb.nonneg
  unfold NearR at *
  have hab := abs_nonneg (a - b)
  cases c <;> cases c' <;> simp only [Bool.false_eq_true, ↓reduceIte]
  · linarith [le_max_right ra rb]
  · calc |b - a'| = |(b - a) + (a - a')| := by ring_nf
      _ ≤ |b - a| + |a - a'| := abs_add_le _ _
      _ ≤ max ra rb + |a - b| := by
          rw [abs_sub_comm b a]; linarith [le_max_left ra rb]
  · calc |a - b'| = |(a - b) + (b - b')| := by ring_nf
      _ ≤ |a - b| + |b - b'| := abs_add_le _ _
      _ ≤ max ra rb + |a - b| := by linarith [le_max_right ra rb]
  · linarith [le_max_left ra rb]

/-! ### Conditions on inexact values

A comparison of two inexact values agrees in the two runs once the computed values are further
apart than their radii: the exact difference then has the computed difference's sign. -/

/-- A comparison that two pairs of values decide alike when their differences have the same
nonzero sign. -/
def Robust (r : ℝ → ℝ → Prop) : Prop :=
  ∀ x y x' y' : ℝ, (x < y ↔ x' < y') → (y < x ↔ y' < x') → x ≠ y → x' ≠ y' → (r x y ↔ r x' y')

theorem robust_lt : Robust (· < ·) := fun _ _ _ _ h _ _ _ => h
theorem robust_gt : Robust (· > ·) := fun _ _ _ _ _ h _ _ => h
theorem robust_le : Robust (· ≤ ·) := fun _ _ _ _ h _ hne hne' => by
  simp only [le_iff_lt_or_eq, hne, hne', or_false]; exact h
theorem robust_ge : Robust (· ≥ ·) := fun _ _ _ _ _ h hne hne' => by
  simp only [ge_iff_le, le_iff_lt_or_eq, Ne.symm hne, Ne.symm hne', or_false]; exact h
theorem robust_eq : Robust (· = ·) := fun _ _ _ _ _ _ hne hne' => by simp [hne, hne']
theorem robust_ne : Robust (· ≠ ·) := fun _ _ _ _ _ _ hne hne' => by simp [hne, hne']

theorem cmp_agree {r : ℝ → ℝ → Prop} (hr : Robust r) {x y x' y' rx ry : ℝ}
    (hx : NearR rx x x') (hy : NearR ry y y') (hgap : rx + ry < |x - y|) : r x y ↔ r x' y' := by
  unfold NearR at hx hy
  have hd : |(x - y) - (x' - y')| < |x - y| := by
    calc |(x - y) - (x' - y')| = |(x - x') - (y - y')| := by ring_nf
      _ ≤ |x - x'| + |y - y'| := abs_sub _ _
      _ ≤ rx + ry := add_le_add hx hy
      _ < |x - y| := hgap
  rw [abs_lt] at hd
  refine hr x y x' y' ?_ ?_ ?_ ?_
  · constructor <;> intro h
    · rw [abs_of_neg (by linarith)] at hd; linarith [hd.1]
    · by_contra hc
      rcases (not_lt.1 hc).lt_or_eq with hc | hc
      · rw [abs_of_pos (by linarith)] at hd; linarith [hd.2]
      · rw [hc, sub_self, abs_zero] at hd; linarith [hd.1]
  · constructor <;> intro h
    · rw [abs_of_pos (by linarith)] at hd; linarith [hd.2]
    · by_contra hc
      rcases (not_lt.1 hc).lt_or_eq with hc | hc
      · rw [abs_of_neg (by linarith)] at hd; linarith [hd.1]
      · rw [← hc, sub_self, abs_zero] at hd; linarith [hd.1]
  · intro h; rw [h, sub_self, abs_zero] at hd; linarith [hd.1]
  · intro h
    rcases lt_or_gt_of_ne (show x - y ≠ 0 by
      intro h0; rw [h0, abs_zero] at hd; linarith [hd.1]) with h0 | h0
    · rw [abs_of_neg h0] at hd; linarith [hd.1]
    · rw [abs_of_pos h0] at hd; linarith [hd.2]

/-- The radius of a choice on `r x y`: the chosen branch's own radius where the comparison is
decided with room to spare, the gap between the branches where it is not. -/
noncomputable def radCmp (x y rx ry : ℝ) (c : Bool) (a b ra rb : ℝ) : ℝ :=
  if rx + ry < |x - y| then (if c then ra else rb) else max ra rb + |a - b|

theorem nearR_ite_cmp (r : ℝ → ℝ → Prop) [DecidableRel r] (hr : Robust r) {x y x' y' rx ry : ℝ}
    (hx : NearR rx x x') (hy : NearR ry y y') (ha : NearR ra a a') (hb : NearR rb b b') :
    NearR (radCmp x y rx ry (decide (r x y)) a b ra rb)
      (if decide (r x y) then a else b) (if decide (r x' y') then a' else b') := by
  unfold radCmp
  by_cases hgap : rx + ry < |x - y|
  · rw [ite_eq_left hgap]
    have h := cmp_agree hr hx hy hgap
    by_cases hc : r x y
    · have hc' : r x' y' := h.1 hc
      simpa [hc, hc'] using ha
    · have hc' : ¬ r x' y' := fun h' => hc (h.2 h')
      simpa [hc, hc'] using hb
  · rw [ite_eq_right hgap]
    exact nearR_ite_flip _ _ ha hb

end Scalar

/-! ## Tensors

Each tensor operation acts entry by entry, so each lemma is its scalar lemma at every index. -/

variable {s : Shape}

/-- `x` is within `r` of `y`, entry by entry. -/
def Near (r x y : Tensor s) : Prop := ∀ i, |x i - y i| ≤ r i

theorem near_refl (x : Tensor s) : Near 0 x x := fun i => by simp

@[implicit_reducible] noncomputable def radAddT (M : Format) (a b ra rb : Tensor s) : Tensor s :=
  fun i => radAdd M (a i) (b i) (ra i) (rb i)
@[implicit_reducible] noncomputable def radSubT (M : Format) (a b ra rb : Tensor s) : Tensor s :=
  fun i => radSub M (a i) (b i) (ra i) (rb i)
@[implicit_reducible] noncomputable def radMulT (M : Format) (a b ra rb : Tensor s) : Tensor s :=
  fun i => radMul M (a i) (b i) (ra i) (rb i)
@[implicit_reducible] noncomputable def radDivT (M : Format) (a b ra rb : Tensor s) : Tensor s :=
  fun i => radDiv M (a i) (b i) (ra i) (rb i)
@[implicit_reducible] noncomputable def radDivET (M : Format) (a b ra : Tensor s) : Tensor s :=
  fun i => radDivE M (a i) (b i) (ra i)
@[implicit_reducible] noncomputable def radSqT (M : Format) (a ra : Tensor s) : Tensor s :=
  fun i => radSq M (a i) (ra i)
@[implicit_reducible] noncomputable def radSqrtT (M : Format) (a ra : Tensor s) : Tensor s :=
  fun i => radSqrt M (a i) (ra i)
@[implicit_reducible] noncomputable def radSignT (a ra : Tensor s) : Tensor s :=
  fun i => radSign (a i) (ra i)
@[implicit_reducible] noncomputable def radSelT (a b ra rb : Tensor s) : Tensor s :=
  fun i => max (ra i) (rb i) + |a i - b i|

@[implicit_reducible] noncomputable def radCmpT (x y rx ry : Tensor s) (m : Mask s)
    (a b ra rb : Tensor s) : Tensor s :=
  fun i => radCmp (x i) (y i) (rx i) (ry i) (m i) (a i) (b i) (ra i) (rb i)

/-- Every denominator stays further from zero than its radius. -/
def Sep (rb b : Tensor s) : Prop := ∀ i, rb i < |b i|

section Tensor

variable {M : Format} {a a' b b' ra rb : Tensor s}

theorem near_add (ha : Near ra a a') (hb : Near rb b b') :
    Near (radAddT M a b ra rb) (fl M (a + b)) (a' + b') :=
  fun i => nearR_add (ha i) (hb i)

theorem near_sub (ha : Near ra a a') (hb : Near rb b b') :
    Near (radSubT M a b ra rb) (fl M (a - b)) (a' - b') :=
  fun i => nearR_sub (ha i) (hb i)

theorem near_mul (ha : Near ra a a') (hb : Near rb b b') :
    Near (radMulT M a b ra rb) (fl M (a * b)) (a' * b') :=
  fun i => nearR_mul (ha i) (hb i)

theorem near_div (ha : Near ra a a') (hb : Near rb b b') (hsep : Sep rb b) :
    Near (radDivT M a b ra rb) (fl M (a / b)) (a' / b') :=
  fun i => nearR_div (ha i) (hb i) (hsep i)

theorem near_div_exact (b : Tensor s) (ha : Near ra a a') :
    Near (radDivET M a b ra) (fl M (a / b)) (a' / b) :=
  fun i => nearR_div_exact (b i) (ha i)

theorem near_sq (ha : Near ra a a') :
    Near (radSqT M a ra) (fl M (Tensor.map (fun x => x ^ (2 : ℕ)) a))
      (Tensor.map (fun x => x ^ (2 : ℕ)) a') :=
  fun i => nearR_sq (ha i)

theorem near_sqrt (ha : Near ra a a') :
    Near (radSqrtT M a ra) (fl M (Tensor.map Real.sqrt a)) (Tensor.map Real.sqrt a') :=
  fun i => nearR_sqrt (ha i)

theorem near_sign (ha : Near ra a a') :
    Near (radSignT a ra) (Tensor.map Real.sign a) (Tensor.map Real.sign a') :=
  fun i => nearR_sign (ha i)

theorem near_neg (ha : Near ra a a') :
    Near ra (Tensor.map (fun x => -x) a) (Tensor.map (fun x => -x) a') :=
  fun i => nearR_neg (ha i)

theorem near_abs (ha : Near ra a a') : Near ra (Tensor.map abs a) (Tensor.map abs a') :=
  fun i => nearR_abs (ha i)

theorem near_max (ha : Near ra a a') (hb : Near rb b b') :
    Near (Tensor.map₂ max ra rb) (Tensor.map₂ max a b) (Tensor.map₂ max a' b') :=
  fun i => nearR_max (ha i) (hb i)

theorem near_min (ha : Near ra a a') (hb : Near rb b b') :
    Near (Tensor.map₂ max ra rb) (Tensor.map₂ min a b) (Tensor.map₂ min a' b') :=
  fun i => nearR_min (ha i) (hb i)

theorem near_select (m : Mask s) (ha : Near ra a a') (hb : Near rb b b') :
    Near (Tensor.select m ra rb) (Tensor.select m a b) (Tensor.select m a' b') :=
  fun i => nearR_ite (m i) (ha i) (hb i)

theorem near_select_flip (m m' : Mask s) (ha : Near ra a a') (hb : Near rb b b') :
    Near (radSelT a b ra rb) (Tensor.select m a b) (Tensor.select m' a' b') :=
  fun i => nearR_ite_flip (m i) (m' i) (ha i) (hb i)

theorem near_select_cmp (r : ℝ → ℝ → Prop) [DecidableRel r] (hr : Robust r)
    {x y x' y' rx ry : Tensor s} (hx : Near rx x x') (hy : Near ry y y') (ha : Near ra a a')
    (hb : Near rb b b') :
    Near (radCmpT x y rx ry (Tensor.cmp₂ r x y) a b ra rb)
      (Tensor.select (Tensor.cmp₂ r x y) a b) (Tensor.select (Tensor.cmp₂ r x' y') a' b') :=
  fun i => nearR_ite_cmp r hr (hx i) (hy i) (ha i) (hb i)

theorem near_replicate {r x y : ℝ} (h : NearR r x y) :
    Near (Tensor.replicate r : Tensor s) (Tensor.replicate x) (Tensor.replicate y) :=
  fun _ => h

theorem near_roll {n : ℕ} {r x y : Tensor [n]} (h : Near r x y) (k : ℤ) :
    Near (r.roll k) (x.roll k) (y.roll k) := fun _ => h _

theorem near_roll0 {n : ℕ} {s : Shape} {r x y : Tensor (n :: s)} (h : Near r x y) (k : ℤ) :
    Near (r.roll0 k) (x.roll0 k) (y.roll0 k) := fun _ => h _

theorem near_roll1 {n m : ℕ} {s : Shape} {r x y : Tensor (n :: m :: s)} (h : Near r x y)
    (k : ℤ) : Near (r.roll1 k) (x.roll1 k) (y.roll1 k) := fun _ => h _

theorem near_roll2 {n m p : ℕ} {s : Shape} {r x y : Tensor (n :: m :: p :: s)}
    (h : Near r x y) (k : ℤ) : Near (r.roll2 k) (x.roll2 k) (y.roll2 k) := fun _ => h _

theorem near_roll3 {n m p q : ℕ} {s : Shape} {r x y : Tensor (n :: m :: p :: q :: s)}
    (h : Near r x y) (k : ℤ) : Near (r.roll3 k) (x.roll3 k) (y.roll3 k) := fun _ => h _

theorem near_rev {n : ℕ} {r x y : Tensor [n]} (h : Near r x y) :
    Near r.rev x.rev y.rev := fun _ => h _

theorem near_rev0 {n : ℕ} {s : Shape} {r x y : Tensor (n :: s)} (h : Near r x y) :
    Near r.rev0 x.rev0 y.rev0 := fun _ => h _

theorem near_transpose {m n : ℕ} {r x y : Tensor [m, n]} (h : Near r x y) :
    Near r.transpose x.transpose y.transpose := fun _ => h _

theorem near_rows {m n : ℕ} {r x y : Tensor [n]} (h : Near r x y) :
    Near (Tensor.rows (m := m) r) (Tensor.rows x) (Tensor.rows y) := fun _ => h _

theorem near_cols {m n : ℕ} {r x y : Tensor [m]} (h : Near r x y) :
    Near (Tensor.cols (n := n) r) (Tensor.cols x) (Tensor.cols y) := fun _ => h _

end Tensor

/-! ## Using an error bound

An exact theorem about `k` and an error bound for `k_fl` give a theorem about `k_fl`: the float
result is within the radius of a value with the exact property. -/

theorem Near.abs_sum_sub_le {r x y : Tensor s} (h : Near r x y) :
    |x.sum - y.sum| ≤ r.sum := by
  have : x.sum - y.sum = ∑ i, (x i - y i) := by
    simp [Tensor.sum, Finset.sum_sub_distrib]
  rw [this]
  exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => h i)

/-- A conserved total drifts in floats by at most the sum of the radii. -/
theorem Near.drift {r x y : Tensor s} {c : ℝ} (h : Near r x y) (hc : y.sum = c) :
    |x.sum - c| ≤ r.sum := hc ▸ h.abs_sum_sub_le

/-- A lower bound of the exact result holds for the float result, less the radius. -/
theorem Near.ge_sub {r x y : Tensor s} {lo : ℝ} (h : Near r x y) (hy : ∀ i, lo ≤ y i) (i : Idx s) :
    lo - r i ≤ x i := by
  have := h i
  have := hy i
  rw [abs_le] at *
  linarith

end Noether.Float

import Noether
import Noether.Generated.Denoise

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

private theorem sinh_nonneg' {y : ℝ} (h : 0 ≤ y) : 0 ≤ Real.sinh y := by
  rw [Real.sinh_eq]
  have := Real.exp_le_exp.mpr (by linarith : -y ≤ y)
  linarith

private theorem tanh_le_tanh' {x y : ℝ} (h : x ≤ y) : Real.tanh x ≤ Real.tanh y := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.tanh_eq_sinh_div_cosh,
    div_le_div_iff₀ (Real.cosh_pos x) (Real.cosh_pos y)]
  have h1 := Real.sinh_sub y x
  have h2 : 0 ≤ Real.sinh (y - x) := sinh_nonneg' (by linarith)
  nlinarith

/-- `x cosh x - sinh x` grows from zero, as its derivative is `x sinh x`. -/
private theorem tanh_le_self' {y : ℝ} (h : 0 ≤ y) : Real.tanh y ≤ y := by
  have hd : ∀ x : ℝ, HasDerivAt (fun x => x * (Real.exp x + Real.exp (-x))
      - (Real.exp x - Real.exp (-x))) (x * (Real.exp x - Real.exp (-x))) x := by
    intro x
    have e := Real.hasDerivAt_exp x
    have e' : HasDerivAt (fun x => Real.exp (-x)) (Real.exp (-x) * -1) x :=
      (hasDerivAt_neg x).exp
    have h1 := ((hasDerivAt_id' x).fun_mul (e.fun_add e')).fun_sub (e.fun_sub e')
    have h2 : 1 * (Real.exp x + Real.exp (-x)) + x * (Real.exp x + Real.exp (-x) * -1)
        - (Real.exp x - Real.exp (-x) * -1) = x * (Real.exp x - Real.exp (-x)) := by ring
    rwa [h2] at h1
  have hm : MonotoneOn (fun x => x * (Real.exp x + Real.exp (-x))
      - (Real.exp x - Real.exp (-x))) (Set.Ici 0) := by
    apply monotoneOn_of_deriv_nonneg (convex_Ici 0)
    · exact fun x _ => (hd x).continuousAt.continuousWithinAt
    · exact fun x _ => (hd x).differentiableAt.differentiableWithinAt
    · intro x hx
      rw [interior_Ici] at hx
      rw [(hd x).deriv]
      have hx' : (0 : ℝ) ≤ x := le_of_lt hx
      have := Real.exp_le_exp.mpr (by linarith : -x ≤ x)
      exact mul_nonneg hx' (by linarith)
  have h0 := hm (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr h) h
  simp only [zero_mul, neg_zero, sub_self] at h0
  rw [Real.tanh_eq_sinh_div_cosh, div_le_iff₀ (Real.cosh_pos y), Real.sinh_eq, Real.cosh_eq]
  linarith

/-- One coordinate of a step. -/
private noncomputable def stepR (s x : ℝ) : ℝ := x - s / (2 * s + 2) * (x - Real.tanh (x / (s + 1)))

private theorem stepR_eq {s : ℝ} (x : ℝ) :
    stepR s x = (1 - s / (2 * s + 2)) * x + s / (2 * s + 2) * Real.tanh (x / (s + 1)) := by
  unfold stepR; ring

private theorem weight {s : ℝ} (hs : 0 ≤ s) : 0 ≤ s / (2 * s + 2) ∧ 0 ≤ 1 - s / (2 * s + 2) := by
  constructor
  · positivity
  · rw [sub_nonneg, div_le_one (by linarith)]; linarith

private theorem stepR_neg (s x : ℝ) : stepR s (-x) = -stepR s x := by
  unfold stepR; rw [neg_div, Real.tanh_neg]; ring

private theorem stepR_mono {s x y : ℝ} (hs : 0 ≤ s) (h : x ≤ y) : stepR s x ≤ stepR s y := by
  obtain ⟨h1, h2⟩ := weight hs
  rw [stepR_eq, stepR_eq]
  exact add_le_add (mul_le_mul_of_nonneg_left h h2) (mul_le_mul_of_nonneg_left
    (tanh_le_tanh' (div_le_div_of_nonneg_right h (by linarith))) h1)

private theorem stepR_zero (s : ℝ) : stepR s 0 = 0 := by simp [stepR]

private theorem stepR_le_self {s x : ℝ} (hs : 0 ≤ s) (h : 0 ≤ x) : stepR s x ≤ x := by
  obtain ⟨h1, h2⟩ := weight hs
  have h3 : Real.tanh (x / (s + 1)) ≤ x :=
    (tanh_le_self' (by positivity)).trans (div_le_self h (by linarith))
  have := mul_le_mul_of_nonneg_left h3 h1
  rw [stepR_eq]; linarith

private theorem stepR_sign {s : ℝ} (hs : 0 ≤ s) (x : ℝ) : 0 ≤ x * stepR s x := by
  rcases le_total 0 x with h | h
  · have := stepR_mono hs h; rw [stepR_zero] at this; positivity
  · have := stepR_mono hs h; rw [stepR_zero] at this; exact mul_nonneg_of_nonpos_of_nonpos h this

private theorem abs_stepR {s : ℝ} (hs : 0 ≤ s) (x : ℝ) : |stepR s x| ≤ |x| := by
  have key : ∀ y : ℝ, 0 ≤ y → |stepR s y| ≤ |y| := by
    intro y hy
    have h0 := stepR_mono hs hy
    rw [stepR_zero] at h0
    rw [abs_of_nonneg h0, abs_of_nonneg hy]
    exact stepR_le_self hs hy
  rcases le_total 0 x with h | h
  · exact key x h
  · have := key (-x) (by linarith)
    rwa [stepR_neg, abs_neg, abs_neg] at this

private theorem denoise_apply {n : ℕ} (X : Tensor [n]) (s : ℝ) (i : Idx [n]) :
    denoise X s i = stepR s (X i) := rfl

-- noether: denoise_equivariant_X_3 stmt-hash=07a3bcdc47a1
theorem denoise_equivariant_X_3 {n : ℕ} (X : Tensor [n]) (s : ℝ) (hyp0 : s ≥ (0 : ℝ)) (hdom0 : ((((2 : ℝ) * s) + (2 : ℝ))) ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (s + (1 : ℝ))) : Tensor [n]) i ≠ 0) :
    ((denoise (Tensor.map (fun x => -x) X) s) : Tensor [n]) = ((Tensor.map (fun x => -x) (denoise X s)) : Tensor [n]) := by
  exact funext fun i => stepR_neg s (X i)

-- noether: denoise_flips_signs stmt-hash=fc032aec2583
theorem denoise_flips_signs {n : ℕ} (X : Tensor [n]) (s : ℝ) (signs : Tensor [n]) (hyp0 : s ≥ (0 : ℝ)) (hyp1 : ((signs * signs) : Tensor [n]) = (((Tensor.replicate (1 : ℝ)) + ((Tensor.replicate (0 : ℝ)) * signs)) : Tensor [n])) (hdom0 : ((((2 : ℝ) * s) + (2 : ℝ))) ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (s + (1 : ℝ))) : Tensor [n]) i ≠ 0) :
    ((denoise (signs * X) s) : Tensor [n]) = ((signs * (denoise X s)) : Tensor [n]) := by
  funext i
  have h : signs i * signs i = 1 + 0 * signs i := congrFun hyp1 i
  change stepR s (signs i * X i) = signs i * stepR s (X i)
  rcases mul_self_eq_one_iff.mp (by linarith : signs i * signs i = 1) with e | e <;> rw [e]
  · simp
  · rw [neg_one_mul, neg_one_mul, stepR_neg]

-- noether: denoise_keeps_signs stmt-hash=b1ee8e661184
theorem denoise_keeps_signs {n : ℕ} (X : Tensor [n]) (s : ℝ) (hyp0 : s ≥ (0 : ℝ)) (hdom0 : ((((2 : ℝ) * s) + (2 : ℝ))) ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (s + (1 : ℝ))) : Tensor [n]) i ≠ 0) :
    ∀ i, (((X * (denoise X s)) : Tensor [n]) i) ≥ (0 : ℝ) := by
  exact fun i => stepR_sign hyp0 (X i)

-- noether: denoise_shrinks stmt-hash=66a887ed0e2c
theorem denoise_shrinks {n : ℕ} (X : Tensor [n]) (s : ℝ) (hyp0 : s ≥ (0 : ℝ)) (hdom0 : ((((2 : ℝ) * s) + (2 : ℝ))) ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (s + (1 : ℝ))) : Tensor [n]) i ≠ 0) :
    ∀ i, (((Tensor.map abs (denoise X s)) : Tensor [n]) i) ≤ (((Tensor.map abs X) : Tensor [n]) i) := by
  exact fun i => abs_stepR hyp0 (X i)

-- noether: denoise_monotone_X stmt-hash=30cd2b23c51c
theorem denoise_monotone_X {n : ℕ} (X : Tensor [n]) (s : ℝ) (X_hi : Tensor [n]) (hyp0 : s ≥ (0 : ℝ)) (hyp1 : ∀ i0, ((X : Tensor [n]) i0) ≤ ((X_hi : Tensor [n]) i0)) (hdom0 : ((((2 : ℝ) * s) + (2 : ℝ))) ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (s + (1 : ℝ))) : Tensor [n]) i ≠ 0) :
    ∀ i1, (((denoise X s) : Tensor [n]) i1) ≤ (((denoise X_hi s) : Tensor [n]) i1) := by
  exact fun i => stepR_mono hyp0 (hyp1 i)

end Noether.Generated

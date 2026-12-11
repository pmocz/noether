import Mathlib.Analysis.Calculus.Taylor
import Mathlib.Tactic.IntervalCases

/-!
# The order of accuracy of a finite-difference stencil

A stencil approximates the `d`-th derivative of `f` at `x` by a weighted sum of samples,
`(∑ j, w j * f (x + s j * h)) / h ^ d`. If its weights satisfy the moment identities
`∑ j, w j * s j ^ k = if k = d then d ! else 0` for every `k ≤ q`, then it is exact on
polynomials of degree `q`, and Taylor's theorem bounds its error on any `f` with a bounded
`(q + 1)`-th derivative:

  `|stencil - f⁽ᵈ⁾ x| ≤ (∑ j, |w j| * |s j| ^ (q + 1)) / (q + 1)! * M * h ^ (q + 1 - d)`.

`stencil_bound` proves this once for every stencil. What is left for a particular kernel is
arithmetic: that it computes that weighted sum, and that its weights satisfy the identities.
-/

open Finset

namespace Noether.Accuracy

/-- The degree-`q` Taylor polynomial of `f` about `x`, evaluated at `x + t`. -/
noncomputable def taylor (f : ℝ → ℝ) (q : ℕ) (x t : ℝ) : ℝ :=
  ∑ k ∈ range (q + 1), iteratedDeriv k f x * t ^ k / (k.factorial : ℝ)

theorem taylor_zero (f : ℝ → ℝ) (q : ℕ) (x : ℝ) : taylor f q x 0 = f x := by
  simp [taylor, Finset.sum_range_succ']

/-- Taylor's theorem, for a function smooth everywhere, with the Lagrange bound. -/
theorem taylor_bound {f : ℝ → ℝ} {q : ℕ} {M : ℝ} (hf : ContDiff ℝ (q + 1) f)
    (hM : ∀ y, |iteratedDeriv (q + 1) f y| ≤ M) (x t : ℝ) :
    |f (x + t) - taylor f q x t| ≤ M * |t| ^ (q + 1) / ((q + 1).factorial : ℝ) := by
  have hM0 : 0 ≤ M := (abs_nonneg _).trans (hM x)
  rcases eq_or_ne t 0 with rfl | ht
  · simp only [add_zero, taylor_zero, sub_self, abs_zero]
    positivity
  have hne : x ≠ x + t := fun h => ht (by linarith)
  obtain ⟨x', -, hx'⟩ := taylor_mean_remainder_lagrange_iteratedDeriv hne hf.contDiffOn
  have heq : taylorWithinEval f q (Set.uIcc x (x + t)) x (x + t) = taylor f q x t := by
    rw [taylor_within_apply]
    refine Finset.sum_congr rfl fun k hk => ?_
    have hk : k ≤ q := Nat.lt_succ_iff.1 (Finset.mem_range.1 hk)
    have hc : ContDiffAt ℝ k f x :=
      (hf.of_le (by exact_mod_cast (hk.trans (Nat.le_succ q)))).contDiffAt
    rw [iteratedDerivWithin_eq_iteratedDeriv (uniqueDiffOn_uIcc hne) hc Set.left_mem_uIcc,
      smul_eq_mul, add_sub_cancel_left]
    ring
  rw [← heq, hx', add_sub_cancel_left, abs_div, abs_mul, abs_pow,
    abs_of_pos (by positivity : (0 : ℝ) < ((q + 1).factorial : ℝ))]
  gcongr
  exact hM x'

/-- **The error of a stencil.** Weights that satisfy the moment identities up to degree `q`
give an approximation of `f⁽ᵈ⁾ x` whose error is `O(h ^ (q + 1 - d))`, with the constant
written out. -/
theorem stencil_bound {m : ℕ} (q d : ℕ) (w s : Fin m → ℝ) {f : ℝ → ℝ} {M x h : ℝ}
    (hd : d ≤ q)
    (hmom : ∀ k ∈ range (q + 1), ∑ j, w j * s j ^ k = if k = d then (d.factorial : ℝ) else 0)
    (hf : ContDiff ℝ (q + 1) f) (hM : ∀ y, |iteratedDeriv (q + 1) f y| ≤ M) (hh : 0 < h) :
    |(∑ j, w j * f (x + s j * h)) / h ^ d - iteratedDeriv d f x|
      ≤ (∑ j, |w j| * |s j| ^ (q + 1)) / ((q + 1).factorial : ℝ) * M * h ^ (q + 1 - d) := by
  have hhd : (0 : ℝ) < h ^ d := pow_pos hh d
  -- The weighted Taylor polynomials give the derivative exactly.
  have hT : ∑ j, w j * taylor f q x (s j * h) = iteratedDeriv d f x * h ^ d := by
    simp only [taylor, Finset.mul_sum]
    rw [Finset.sum_comm]
    have : ∀ k ∈ range (q + 1),
        ∑ j, w j * (iteratedDeriv k f x * (s j * h) ^ k / (k.factorial : ℝ))
          = iteratedDeriv k f x * h ^ k / (k.factorial : ℝ) * ∑ j, w j * s j ^ k := by
      intro k _
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [mul_pow]
      ring
    rw [Finset.sum_congr rfl this, Finset.sum_congr rfl fun k hk => by rw [hmom k hk]]
    simp only [mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_range,
      Nat.lt_succ_of_le hd, ite_true]
    field_simp
  have key : (∑ j, w j * f (x + s j * h)) / h ^ d - iteratedDeriv d f x
      = (∑ j, w j * (f (x + s j * h) - taylor f q x (s j * h))) / h ^ d := by
    rw [eq_div_iff hhd.ne', sub_mul, div_mul_cancel₀ _ hhd.ne']
    simp only [mul_sub, Finset.sum_sub_distrib, hT]
  rw [key, abs_div, abs_of_pos hhd, div_le_iff₀ hhd]
  calc |∑ j, w j * (f (x + s j * h) - taylor f q x (s j * h))|
      ≤ ∑ j, |w j| * (M * |s j * h| ^ (q + 1) / ((q + 1).factorial : ℝ)) := by
        refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_left (taylor_bound hf hM x _) (abs_nonneg _)
    _ = (∑ j, |w j| * |s j| ^ (q + 1)) / ((q + 1).factorial : ℝ) * M * h ^ (q + 1 - d)
          * h ^ d := by
        rw [Finset.sum_div, Finset.sum_mul, Finset.sum_mul, Finset.sum_mul]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [abs_mul, mul_pow, abs_of_pos hh, mul_assoc _ (h ^ (q + 1 - d)), ← pow_add,
          Nat.sub_add_cancel (by omega : d ≤ q + 1)]
        ring

/-- `stencil_bound` in the shape of a generated claim: `K` is the kernel applied to the samples,
`C` the constant the claim states, and `p` its order. -/
theorem stencil_order {m : ℕ} (q d p : ℕ) (w s : Fin m → ℝ) {f : ℝ → ℝ} {K C M x h : ℝ}
    (hd : d ≤ q) (hp : q + 1 - d = p)
    (hmom : ∀ k ∈ range (q + 1), ∑ j, w j * s j ^ k = if k = d then (d.factorial : ℝ) else 0)
    (hK : K = (∑ j, w j * f (x + s j * h)) / h ^ d)
    (hC : (∑ j, |w j| * |s j| ^ (q + 1)) / ((q + 1).factorial : ℝ) = C)
    (hf : ContDiff ℝ (q + 1) f) (hM : ∀ y, |iteratedDeriv (q + 1) f y| ≤ M) (hh : 0 < h) :
    |K - iteratedDeriv d f x| ≤ C * M * h ^ p := by
  subst hK hC hp
  exact stencil_bound q d w s hd hmom hf hM hh

end Noether.Accuracy

/-- Proves a generated order-of-accuracy claim from the stencil's weights `w` and offsets `s`,
the degree `q` it is exact to and the derivative `d`: the moment identities by arithmetic, the
kernel's equation by unfolding it, and the bound from `stencil_order`. -/
macro "noether_stencil" q:num d:num w:term:max s:term:max : tactic => `(tactic| (
  refine Noether.Accuracy.stencil_order $q $d _ $w $s (by norm_num) (by norm_num) ?_ ?_ ?_
    (by assumption) (by assumption) (by assumption)
  · intro k hk
    simp only [Finset.mem_range] at hk
    interval_cases k <;> simp [Fin.sum_univ_succ] <;> norm_num [Nat.factorial]
  · simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, noether_simp]
    try simp
    try field_simp
    try ring
  · simp [Fin.sum_univ_succ, abs_of_nonneg, abs_of_nonpos, Nat.factorial]
    try norm_num))

import Noether.Tensor
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.BigOperators.Field
import Noether.Lemmas.Sum

/-!
# Softmax

`jax.nn.softmax` lowers to `exp (t - max t) / sum (exp (t - max t))`. The subtracted constant
cancels between numerator and denominator, whatever it is: that is the whole content of the
max-subtraction trick, and of softmax's invariance to a shift of its logits.
-/

namespace Noether.Tensor

open Finset Real

variable {s : Shape}

/-- The constant subtracted before exponentiating cancels: any `m` gives the same softmax. -/
theorem softmax_sub_const (t : Tensor s) (m : ℝ) :
    map exp (t - replicate m) / replicate (map exp (t - replicate m)).sum
      = map exp t / replicate (map exp t).sum := by
  ext i
  have he : exp m ≠ 0 := (exp_pos m).ne'
  simp only [div_apply, map_apply, sub_apply, replicate_apply, sum, exp_sub, ← Finset.sum_div]
  exact div_div_div_cancel_right₀ he _ _

/-- Adding a constant to every logit changes nothing. -/
theorem softmax_add_const (t : Tensor s) (c : ℝ) :
    map exp (t + replicate c) / replicate (map exp (t + replicate c)).sum
      = map exp t / replicate (map exp t).sum := by
  ext i
  have he : exp c ≠ 0 := (exp_pos c).ne'
  simp only [div_apply, map_apply, add_apply, replicate_apply, sum, exp_add, ← Finset.sum_mul]
  exact mul_div_mul_right _ _ he

theorem sum_exp_pos (t : Tensor s) (h : Nonempty (Idx s)) : 0 < (map exp t).sum := by
  unfold sum
  exact Finset.sum_pos (fun i _ => by simp [exp_pos]) (Finset.univ_nonempty_iff.mpr h)

theorem softmax_sum (t : Tensor s) (h : Nonempty (Idx s)) :
    (map exp t / replicate (map exp t).sum).sum = 1 := by
  have hS := sum_exp_pos t h
  have : (map exp t / replicate (map exp t).sum).sum = (map exp t).sum / (map exp t).sum := by
    simp only [sum, div_apply, replicate_apply, Finset.sum_div]
  rw [this, div_self hS.ne']

/-- The form `noether_auto` rewrites with: on a shape with an index, normalised exponentials
sum to one. Ahead of `sum_div_replicate`, which matches the same sum and would leave `S / S`
with no way to see that `S ≠ 0`. -/
@[noether_simp high] theorem softmax_sum_one [Nonempty (Idx s)] (t : Tensor s) :
    (map exp t / replicate (map exp t).sum).sum = 1 :=
  softmax_sum t inferInstance

theorem softmax_mem (t : Tensor s) (i : Idx s) :
    0 < (map exp t / replicate (map exp t).sum : Tensor s) i ∧
      (map exp t / replicate (map exp t).sum : Tensor s) i ≤ 1 := by
  have hS := sum_exp_pos t ⟨i⟩
  have hle : exp (t i) ≤ (map exp t).sum :=
    Finset.single_le_sum (f := fun j => exp (t j)) (fun j _ => (exp_pos _).le) (Finset.mem_univ i)
  simp only [div_apply, map_apply, replicate_apply]
  exact ⟨div_pos (exp_pos _) hS, (div_le_one hS).mpr hle⟩

/-- A read-out `vᵀ w` with weights `w` that are non-negative and sum to 1 is a convex
combination of `v`'s rows, so it stays in any box `[lo, hi]` that holds every entry of `v`.
This is why attention cannot extrapolate beyond its values. -/
theorem matvec_transpose_convex_mem {L e : ℕ} {lo hi : ℝ} (v : Tensor [L, e]) (w : Tensor [L])
    (hw : ∀ i, 0 ≤ w i) (hs : w.sum = 1) (hv : ∀ i, lo ≤ v i ∧ v i ≤ hi) (j : Idx [e]) :
    lo ≤ matvec (transpose v) w j ∧ matvec (transpose v) w j ≤ hi := by
  rw [sum_vec] at hs
  simp only [matvec, transpose]
  constructor
  · calc lo = ∑ k : Fin L, lo * w (k, ()) := by rw [← Finset.mul_sum, hs, mul_one]
      _ ≤ _ := Finset.sum_le_sum fun k _ =>
          mul_le_mul_of_nonneg_right (hv (k, j.1, ())).1 (hw (k, ()))
  · calc _ ≤ ∑ k : Fin L, hi * w (k, ()) := Finset.sum_le_sum fun k _ =>
          mul_le_mul_of_nonneg_right (hv (k, j.1, ())).2 (hw (k, ()))
      _ = hi := by rw [← Finset.mul_sum, hs, mul_one]

end Noether.Tensor

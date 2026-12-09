import Noether.Tensor
import Noether.Lemmas.Sum
import Noether.Tactic.Attr
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Means and variances

What a normalisation layer's theorems are made of. `Tensor.mean t` is `t.sum / card`, and the
lemmas here move constants and sums through it.

Most hold with no hypothesis on the size: on an empty tensor both sides are `0`. The ones that
need a non-empty index set say so -- `mean (replicate c) = c` is false for an empty tensor, whose
mean is `0` by convention.

The two that matter:

* `var_eq` -- the "fast" variance `E[x²] - E[x]²` is the two-pass `E[(x - E[x])²]`, exactly;
* `var_nonneg` -- hence it is never negative, and clipping it at zero changes nothing.
-/

namespace Noether.Tensor

variable {s : Shape}

local notation "N" => (Fintype.card (Idx s) : ℝ)

theorem mean_eq (t : Tensor s) : t.mean = t.sum / N := rfl

@[noether_simp] theorem card_mul_mean (t : Tensor s) : N * t.mean = t.sum := by
  rw [mean_eq]
  rcases eq_or_ne N 0 with h | h
  · have : t.sum = 0 := by
      have hc : Fintype.card (Idx s) = 0 := by exact_mod_cast h
      simp [sum, Finset.univ_eq_empty_iff.2 (Fintype.card_eq_zero_iff.1 hc)]
    rw [h, this]; simp
  · field_simp

/-- `card_mul_mean` for a vector, whose count `simp` has already turned into `n`. -/
@[noether_simp] theorem len_mul_mean {n : ℕ} (t : Tensor [n]) : (n : ℝ) * t.mean = t.sum := by
  have := card_mul_mean t
  rwa [card_idx_vec] at this

theorem sum_sq_expand (t : Tensor s) (c : ℝ) :
    (map (fun x => x ^ 2) (t + replicate c)).sum =
      (map (fun x => x ^ 2) t).sum + 2 * c * t.sum + N * c ^ 2 := by
  simp only [sum, map_apply, add_apply, replicate_apply, add_sq, Finset.sum_add_distrib,
    Finset.mul_sum, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  congr 1; congr 1
  apply Finset.sum_congr rfl; intro i _; ring

theorem sum_sq_sub_replicate (t : Tensor s) (c : ℝ) :
    (map (fun x => x ^ 2) (t - replicate c)).sum =
      (map (fun x => x ^ 2) t).sum - 2 * c * t.sum + N * c ^ 2 := by
  have e : t - replicate c = t + replicate (-c) := by ext i; simp [sub_eq_add_neg]
  rw [e, sum_sq_expand]; ring

theorem mean_add (a b : Tensor s) : (a + b).mean = a.mean + b.mean := by
  simp only [mean_eq, sum, add_apply, Finset.sum_add_distrib, add_div]

theorem mean_sub (a b : Tensor s) : (a - b).mean = a.mean - b.mean := by
  simp only [mean_eq, sum, sub_apply, Finset.sum_sub_distrib, sub_div]

theorem mean_replicate_mul (c : ℝ) (t : Tensor s) : (replicate c * t).mean = c * t.mean := by
  simp only [mean_eq, sum, mul_apply, replicate_apply, ← Finset.mul_sum, mul_div_assoc]

theorem mean_replicate (h : N ≠ 0) (c : ℝ) : (replicate c : Tensor s).mean = c := by
  rw [mean_eq, sum_replicate]; field_simp

theorem mean_sq_nonneg (t : Tensor s) : 0 ≤ (map (fun x => x ^ 2) t).mean := by
  rw [mean_eq]
  apply div_nonneg _ (by positivity)
  exact Finset.sum_nonneg fun i _ => by simp only [map_apply]; positivity

/-- The fast variance is the two-pass variance. No hypothesis: on an empty tensor both are 0. -/
@[noether_simp] theorem var_eq (t : Tensor s) :
    (map (fun x => x ^ 2) (t - replicate t.mean)).mean =
      (map (fun x => x ^ 2) t).mean - t.mean ^ 2 := by
  have e : t - replicate t.mean = t + replicate (-t.mean) := by
    ext i; simp [sub_eq_add_neg]
  rw [e, mean_eq, mean_eq, sum_sq_expand, mean_eq]
  rcases eq_or_ne N 0 with h | h
  · rw [h]; simp
  · field_simp; ring

theorem var_nonneg (t : Tensor s) : 0 ≤ (map (fun x => x ^ 2) t).mean - t.mean ^ 2 := by
  rw [← var_eq]; exact mean_sq_nonneg _

/-- Clipping the fast variance at zero is a no-op. -/
@[noether_simp] theorem max_zero_var (t : Tensor s) :
    max 0 ((map (fun x => x ^ 2) t).mean - t.mean ^ 2) =
      (map (fun x => x ^ 2) t).mean - t.mean ^ 2 :=
  max_eq_right (var_nonneg t)

/-- Shifting every entry leaves the variance alone. -/
@[noether_simp] theorem var_add_replicate (t : Tensor s) (c : ℝ) :
    (map (fun x => x ^ 2) (t + replicate c)).mean - (t + replicate c).mean ^ 2 =
      (map (fun x => x ^ 2) t).mean - t.mean ^ 2 := by
  rw [mean_add]
  simp only [mean_eq, sum_sq_expand, sum_replicate]
  rcases eq_or_ne N 0 with h | h
  · rw [h]; simp
  · field_simp; ring

/-- Scaling every entry by `c` scales the variance by `c²`. -/
@[noether_simp] theorem var_replicate_mul (c : ℝ) (t : Tensor s) :
    (map (fun x => x ^ 2) (replicate c * t)).mean - (replicate c * t).mean ^ 2 =
      c ^ 2 * ((map (fun x => x ^ 2) t).mean - t.mean ^ 2) := by
  have e : map (fun x => x ^ 2) (replicate c * t) = replicate (c ^ 2) * map (fun x => x ^ 2) t := by
    ext i; simp [mul_pow]
  rw [e, mean_replicate_mul, mean_replicate_mul]; ring

/-- An index exists, so the index set is not empty. -/
theorem card_ne_zero_of_idx (i : Idx s) : N ≠ 0 := by
  have : 0 < Fintype.card (Idx s) := Fintype.card_pos_iff.2 ⟨i⟩
  positivity

theorem mean_add_replicate (h : N ≠ 0) (t : Tensor s) (c : ℝ) :
    (t + replicate c).mean = t.mean + c := by
  rw [mean_add, mean_replicate h]

/-- Centring forgets a shift. No hypothesis: an empty tensor has no entries to disagree on. -/
@[noether_simp] theorem center_add_replicate (t : Tensor s) (c : ℝ) :
    t + replicate c - replicate (t + replicate c).mean = t - replicate t.mean := by
  ext i
  rw [mean_add_replicate (card_ne_zero_of_idx i)]
  simp only [sub_apply, add_apply, replicate_apply]; ring

/-- Centring commutes with scaling. -/
@[noether_simp] theorem center_replicate_mul (c : ℝ) (t : Tensor s) :
    replicate c * t - replicate (replicate c * t).mean = replicate c * (t - replicate t.mean) := by
  ext i
  rw [mean_replicate_mul]
  simp only [sub_apply, mul_apply, replicate_apply]; ring

end Noether.Tensor

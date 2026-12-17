import Noether.Lemmas.Sum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Sums of products: adjoints and energy

What `SelfAdjoint`, `Dissipative` and `SummationByParts` reduce to. Each is a statement about
`Σ a * b` where `a` and `b` are shifts of two states, and the one fact behind all of them is that
a shift can move from one factor to the other, reversed: `Σ (roll a k) b = Σ a (roll b (-k))`.
This is summation by parts on a periodic grid.

The normal form `noether_energy` rewrites to: every product a sum of terms `c * Σ (u * roll v k)`,
each scalar written `c • _` and pulled out of the sum, the shift on the right factor. Two sides
that agree are then equal by `ring`. For an inequality, `sum_mul_roll_le` bounds each cross term by the energy `Σ u * u`.
-/

namespace Noether.Tensor

variable {n : ℕ}

/-- Summation by parts on a periodic grid: a shift moves to the other factor, reversed. -/
theorem sum_roll_mul (a b : Tensor [n]) (k : ℤ) :
    (a.roll k * b).sum = (a * b.roll (-k)).sum := by
  rw [← sum_roll (a * b.roll (-k)) k, roll_mul, roll_roll]
  simp

/-- A state correlates with a shift of itself no more than with itself: `Σ u (roll u k) ≤ Σ u²`,
from `0 ≤ Σ (u - roll u k)²`. -/
theorem sum_mul_roll_le (u : Tensor [n]) (k : ℤ) : (u * u.roll k).sum ≤ (u * u).sum := by
  have h0 : 0 ≤ ((u - u.roll k) * (u - u.roll k)).sum :=
    sum_nonneg fun i => mul_self_nonneg _
  have h1 : (u.roll k * u.roll k).sum = (u * u).sum := by rw [← roll_mul, sum_roll]
  have h2 : (u.roll k * u).sum = (u * u.roll k).sum := by rw [mul_comm]
  have e : ((u - u.roll k) * (u - u.roll k)).sum
      = (u * u).sum - (u * u.roll k).sum - (u.roll k * u).sum + (u.roll k * u.roll k).sum := by
    rw [sub_mul, mul_sub, mul_sub, sum_sub, sum_sub, sum_sub]
    ring
  linarith

/-- A state's correlation with its shift is the same either way: `Σ u (roll u (-k)) = Σ u (roll u k)`. -/
theorem sum_mul_roll_neg (u : Tensor [n]) (k : ℤ) :
    (u * u.roll (-k)).sum = (u * u.roll k).sum := by
  rw [← sum_roll_mul, mul_comm]

/-! ## The normal form -/

variable {s : Shape}

theorem replicate_mul_eq_smul (a : Tensor s) (c : ℝ) : replicate c * a = c • a := by
  funext i
  simp

theorem mul_replicate_eq_smul (a : Tensor s) (c : ℝ) : a * replicate c = c • a := by
  funext i
  simp [mul_comm]

theorem div_replicate_eq_smul (a : Tensor s) (c : ℝ) : a / replicate c = c⁻¹ • a := by
  funext i
  simp [div_eq_mul_inv, mul_comm]

theorem map_neg_eq_neg (a : Tensor s) : map (fun x => -x) a = -a := rfl

theorem sum_neg_mul (a b : Tensor s) : (-a * b).sum = -(a * b).sum := by
  rw [neg_mul, sum_neg]

theorem sum_mul_neg (a b : Tensor s) : (a * -b).sum = -(a * b).sum := by
  rw [mul_neg, sum_neg]

end Noether.Tensor

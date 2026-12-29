import Noether
import Noether.Generated.LeftoverPush

open Noether Noether.Tensor

namespace Noether.Generated

/-- `1 / x ^ 2` lies above its tangent at `c`, and touches it only there. -/
private theorem above_tangent {c x : ℝ} (hc : 0 < c) (hx : 0 < x) (ne : x ≠ c) :
    1 / c ^ 2 - 2 * (x - c) / c ^ 3 < 1 / x ^ 2 := by
  have gap : 1 / x ^ 2 - (1 / c ^ 2 - 2 * (x - c) / c ^ 3)
      = (x - c) ^ 2 * (2 * x + c) / (x ^ 2 * c ^ 3) := by field_simp; ring
  have : 0 < (x - c) ^ 2 := by have := sub_ne_zero.mpr ne; positivity
  have : 0 < (x - c) ^ 2 * (2 * x + c) / (x ^ 2 * c ^ 3) := by positivity
  linarith

-- noether: leftover_push_never_zero stmt-hash=35e2c93f338f
theorem leftover_push_never_zero (star : ℝ) (m1 : ℝ) (m2 : ℝ) (d1 : ℝ) (d2 : ℝ) (hyp0 : star > (0 : ℝ)) (hyp1 : m1 > (0 : ℝ)) (hyp2 : m2 > (0 : ℝ)) (hyp3 : d1 > (0 : ℝ)) (hyp4 : d1 < d2) (hdom0 : (((((m1 * d1) + (m2 * d2)) / (m1 + m2)) ^ (2 : ℕ))) ≠ 0) (hdom1 : ((m1 + m2)) ≠ 0) (hdom2 : ((d1 ^ (2 : ℕ))) ≠ 0) (hdom3 : ((d2 ^ (2 : ℕ))) ≠ 0) :
    (((star * (m1 + m2)) / ((((m1 * d1) + (m2 * d2)) / (m1 + m2)) ^ (2 : ℕ))) - (((star * m1) / (d1 ^ (2 : ℕ))) + ((star * m2) / (d2 ^ (2 : ℕ))))) < (0 : ℝ) := by
  have hd2 : 0 < d2 := by linarith
  have hS : 0 < m1 + m2 := by linarith
  obtain ⟨c, hc⟩ : ∃ c, c = (m1 * d1 + m2 * d2) / (m1 + m2) := ⟨_, rfl⟩
  have c0 : 0 < c := by rw [hc]; positivity
  -- `c` is the centre of mass, so it lies strictly between the two stars.
  have mean : m1 * (d1 - c) + m2 * (d2 - c) = 0 := by rw [hc]; field_simp; ring
  have ne1 : d1 ≠ c := by rintro rfl; nlinarith
  have ne2 : d2 ≠ c := by rintro rfl; nlinarith
  have h1 := mul_lt_mul_of_pos_left (above_tangent c0 hyp3 ne1) hyp1
  have h2 := mul_lt_mul_of_pos_left (above_tangent c0 hd2 ne2) hyp2
  have flat : m1 * (1 / c ^ 2 - 2 * (d1 - c) / c ^ 3) + m2 * (1 / c ^ 2 - 2 * (d2 - c) / c ^ 3)
      = (m1 + m2) / c ^ 2 := by
    linear_combination (-2 / c ^ 3) * mean
  have h := mul_lt_mul_of_pos_left (add_lt_add h1 h2) hyp0
  rw [flat] at h
  rw [← hc]
  calc _ = star * ((m1 + m2) / c ^ 2) - star * (m1 * (1 / d1 ^ 2) + m2 * (1 / d2 ^ 2)) := by ring
    _ < 0 := by linarith

end Noether.Generated

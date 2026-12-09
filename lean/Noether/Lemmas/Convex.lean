import Noether.Tensor
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

/-!
# Convex combinations and moving averages

The facts behind every "the state never leaves the box" theorem about a moving average, a
gated recurrent cell or a running statistic: a step that blends the old value with a new one,
by a weight in `[0, 1]`, cannot leave an interval both lie in.

`warmup_rate_*` are about the warmup schedule `max (1 - d) (1 / (1 + c k))`,
`k = d / ((1 - d) W)`, that `flax.nnx.EMA` uses.
-/

namespace Noether

/-- A convex combination of two points of `[lo, hi]` lies in `[lo, hi]`. -/
theorem convex_mem {lo hi a b r : ℝ} (r0 : 0 ≤ r) (r1 : r ≤ 1)
    (ha : a ≥ lo ∧ a ≤ hi) (hb : b ≥ lo ∧ b ≤ hi) :
    (1 - r) * a + r * b ≥ lo ∧ (1 - r) * a + r * b ≤ hi := by
  obtain ⟨ha0, ha1⟩ := ha
  obtain ⟨hb0, hb1⟩ := hb
  constructor
  · nlinarith [mul_nonneg (sub_nonneg.2 r1) (sub_nonneg.2 ha0), mul_nonneg r0 (sub_nonneg.2 hb0)]
  · nlinarith [mul_nonneg (sub_nonneg.2 r1) (sub_nonneg.2 ha1), mul_nonneg r0 (sub_nonneg.2 hb1)]

/-- The warmup rate is a weight: it lies in `[0, 1]`. -/
theorem warmup_rate_mem {d c W : ℝ} (hd0 : 0 ≤ d) (hd1 : d < 1) (hW : 0 < W) (hc : 0 ≤ c) :
    0 ≤ max (1 - d) (1 / (1 + c * (d / ((1 - d) * W)))) ∧
      max (1 - d) (1 / (1 + c * (d / ((1 - d) * W)))) ≤ 1 := by
  have hk : 0 ≤ d / ((1 - d) * W) := div_nonneg hd0 (by nlinarith)
  refine ⟨le_trans (by linarith) (le_max_left _ _), max_le (by linarith) ?_⟩
  rw [div_le_one (by nlinarith)]
  nlinarith [mul_nonneg hc hk]

/-- From the `W`-th update on, the warmup rate is the target rate `1 - d`. -/
theorem warmup_rate_after {d c W : ℝ} (hd0 : 0 ≤ d) (hd1 : d < 1) (hW : 0 < W) (hc : W ≤ c) :
    max (1 - d) (1 / (1 + c * (d / ((1 - d) * W)))) = 1 - d := by
  have h1 : 0 < 1 - d := by linarith
  have hk : 0 ≤ d / ((1 - d) * W) := div_nonneg hd0 (by positivity)
  have hc0 : 0 ≤ c := by linarith
  apply max_eq_left
  have hpos : 0 < 1 + c * (d / ((1 - d) * W)) := by nlinarith [mul_nonneg hc0 hk]
  have e : (1 - d) * (1 + c * (d / ((1 - d) * W))) = 1 - d + c * d / W := by
    field_simp
  have hd : d ≤ c * d / W := by
    rw [le_div_iff₀ hW]; nlinarith
  rw [div_le_iff₀ hpos, e]
  linarith

/-- With `d = W / (W + 1)` the warmup rate at update `c ≤ W` is `1 / (1 + c)`: the weight that
turns the moving average into the running mean. -/
theorem warmup_rate_running_mean {c W : ℝ} (hW : 0 < W) (hc0 : 0 ≤ c) (hc : c ≤ W) :
    max (1 - W / (W + 1)) (1 / (1 + c * ((W / (W + 1)) / ((1 - W / (W + 1)) * W)))) =
      1 / (1 + c) := by
  have hW1 : (W + 1) ≠ 0 := by positivity
  have hk : (W / (W + 1)) / ((1 - W / (W + 1)) * W) = 1 := by
    field_simp
    ring
  rw [hk, mul_one]
  apply max_eq_right
  have e : 1 - W / (W + 1) = 1 / (W + 1) := by field_simp; ring
  rw [e]
  exact one_div_le_one_div_of_le (by linarith) (by linarith)

end Noether

import Noether.Tensor
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Activations

`jax.nn.sigmoid` lowers to the `logistic` primitive, modelled as `Noether.sigmoid`. The bounds
here are what a gated recurrent cell's invariants rest on: a sigmoid gate is a weight strictly
between 0 and 1, and `tanh` keeps a candidate strictly inside `(-1, 1)`.
-/

namespace Noether

/-- The logistic function, `jax.nn.sigmoid`. -/
noncomputable def sigmoid (x : ℝ) : ℝ := 1 / (1 + Real.exp (-x))

theorem sigmoid_pos (x : ℝ) : 0 < sigmoid x := by
  unfold sigmoid; positivity

theorem sigmoid_lt_one (x : ℝ) : sigmoid x < 1 := by
  unfold sigmoid
  rw [div_lt_one (by positivity)]
  linarith [Real.exp_pos (-x)]

theorem tanh_lt_one (x : ℝ) : Real.tanh x < 1 := by
  rw [Real.tanh_eq_sinh_div_cosh, div_lt_one (Real.cosh_pos x)]
  linarith [Real.cosh_sub_sinh x, Real.exp_pos (-x)]

theorem neg_one_lt_tanh (x : ℝ) : -1 < Real.tanh x := by
  rw [Real.tanh_eq_sinh_div_cosh, lt_div_iff₀ (Real.cosh_pos x)]
  linarith [Real.sinh_add_cosh x, Real.exp_pos x]

theorem abs_tanh_lt_one (x : ℝ) : |Real.tanh x| < 1 :=
  abs_lt.2 ⟨neg_one_lt_tanh x, tanh_lt_one x⟩

/-! ## Gated updates

The three facts a gated recurrent cell's invariants come down to. -/

/-- A GRU's update `(1 - z) n + z h`, `z` a sigmoid gate and `n` a `tanh`: if the old state is in
`[-1, 1]`, so is the new one. -/
theorem gru_blend_mem {a b h : ℝ} (hh : h ≥ -1 ∧ h ≤ 1) :
    (1 - sigmoid a) * Real.tanh b + sigmoid a * h ≥ -1 ∧
      (1 - sigmoid a) * Real.tanh b + sigmoid a * h ≤ 1 := by
  have := (sigmoid_pos a).le
  have := (sigmoid_lt_one a).le
  have := neg_one_lt_tanh b
  have := tanh_lt_one b
  obtain ⟨h0, h1⟩ := hh
  constructor <;> nlinarith [mul_nonneg (sub_nonneg.2 (sigmoid_lt_one a).le) (by linarith :
    (0:ℝ) ≤ Real.tanh b + 1), mul_nonneg (sub_nonneg.2 (sigmoid_lt_one a).le) (by linarith :
    (0:ℝ) ≤ 1 - Real.tanh b), mul_nonneg (sigmoid_pos a).le (by linarith : (0:ℝ) ≤ h + 1),
    mul_nonneg (sigmoid_pos a).le (by linarith : (0:ℝ) ≤ 1 - h)]

/-- An LSTM's output `o * tanh c`, `o` a sigmoid gate: strictly inside `(-1, 1)`. -/
theorem gated_tanh_mem (a c : ℝ) :
    sigmoid a * Real.tanh c > -1 ∧ sigmoid a * Real.tanh c < 1 := by
  have := sigmoid_pos a
  have := sigmoid_lt_one a
  have := neg_one_lt_tanh c
  have := tanh_lt_one c
  constructor <;> nlinarith [mul_pos (sigmoid_pos a) (by linarith : (0:ℝ) < 1 - Real.tanh c),
    mul_pos (sigmoid_pos a) (by linarith : (0:ℝ) < 1 + Real.tanh c)]

/-- An LSTM's cell update `f c + i g`, `f`, `i` sigmoid gates and `g` a `tanh`: it grows by
less than one. -/
theorem lstm_cell_abs_le (a b c d : ℝ) :
    |sigmoid a * c + sigmoid b * Real.tanh d| ≤ |c| + 1 := by
  calc |sigmoid a * c + sigmoid b * Real.tanh d|
      ≤ |sigmoid a * c| + |sigmoid b * Real.tanh d| := abs_add_le _ _
    _ = sigmoid a * |c| + sigmoid b * |Real.tanh d| := by
        rw [abs_mul, abs_mul, abs_of_pos (sigmoid_pos a), abs_of_pos (sigmoid_pos b)]
    _ ≤ 1 * |c| + 1 * 1 := by
        gcongr
        · exact (sigmoid_lt_one a).le
        · exact (sigmoid_lt_one b).le
        · exact (abs_tanh_lt_one d).le
    _ = |c| + 1 := by ring

end Noether

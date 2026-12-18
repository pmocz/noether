import Noether.Library.Crown

/-!
# The shape of the certified neural flux limiter: monotone and realizable

`Noether.Library.Crown` certifies `h_θ > 0` on `[0, 1]`, and with it the bounds that the Larsen
prefactor gives any non-negative correction. This file proves what a flux limiter needs beyond
those bounds, which do depend on the trained weights:

* `neuralLam_antitone`: `λ_θ(R)` never rises with `R = |∇E| / (σ E)`;
* `neuralFluxFactor_monotone`: the flux factor `R λ_θ(R) = |F| / (c E)` never falls;
* `neuralEddington_le_one`: the Eddington factor `χ = λ_θ + (R λ_θ)²` stays at most 1;
* `neuralEddington_lt_third_at_zero`: but `χ(0) < 1/3`. The network misses the diffusion limit
  `λ(0) = 1/3` by a factor `1 + h_θ(0) = 1 + 167/524288`, so the lower realizability bound
  `1/3 ≤ χ` fails for small `R`.

The proofs work in the compactified variable `z = R / (1 + R) ∈ [0, 1)`, where the network is
affine on each of nine cells between its ReLU knots. On each cell a quantity is a product of
two positive factors that move the same way. The cells are then glued together.
-/

namespace Noether.Library.Crown

open Set

/-- The neural flux limiter `λ_θ(R) = 1 / (√(9 + R²) (1 + h_θ(R / (1 + R))))`: the Larsen
limiter divided by the network's correction. `neuralLimiter_eq_lam` ties it to `neuralDiff`. -/
noncomputable def neuralLam (R : ℝ) : ℝ :=
  1 / (Real.sqrt (9 + R ^ 2) * (1 + neuralMlp (R / (1 + R))))

namespace Shape

/-- The network's correction factor `U = 1 + h_θ`. -/
noncomputable def U (z : ℝ) : ℝ := 1 + neuralMlp z

/-- `9 + R² = P z / (1 - z)²` at `z = R / (1 + R)`. -/
def P (z : ℝ) : ℝ := 9 * (1 - z) ^ 2 + z ^ 2

/-- `F z = (9 + R²) U²`, the square of the limiter's denominator. -/
noncomputable def F (z : ℝ) : ℝ := (9 + (z / (1 - z)) ^ 2) * U z ^ 2

/-- `K z = R² / ((9 + R²) U²) = (R λ_θ)²`. -/
noncomputable def K (z : ℝ) : ℝ := z ^ 2 / (P z * U z ^ 2)

/-- Settle every ReLU of `neuralMlp` from the cell bounds in context, then close the
affine identity. -/
local macro "settle_relus" : tactic =>
  `(tactic|
    (simp only [neuralMlp, relu]
     repeat (first | rw [max_eq_left (by linarith)] | rw [max_eq_right (by linarith)])
     ring))

theorem one_lt_U {z : ℝ} (h₀ : 0 ≤ z) (h₁ : z ≤ 1) : 1 < U z := by
  have := neuralMlp_pos h₀ h₁
  unfold U; linarith

theorem U_pos {z : ℝ} (h₀ : 0 ≤ z) (h₁ : z ≤ 1) : 0 < U z :=
  lt_trans one_pos (one_lt_U h₀ h₁)

theorem P_pos (z : ℝ) : 0 < P z := by
  unfold P; nlinarith [sq_nonneg (z - 9 / 10)]

/-- Monotone on `[a, b]` and on `[b, c)` is monotone on `[a, c)`. -/
theorem monotoneOn_glue {f : ℝ → ℝ} {a b c : ℝ} (hab : a ≤ b) (hbc : b < c)
    (h₁ : MonotoneOn f (Icc a b)) (h₂ : MonotoneOn f (Ico b c)) : MonotoneOn f (Ico a c) := by
  intro x hx y hy hxy
  rcases le_total y b with hyb | hby
  · exact h₁ ⟨hx.1, le_trans hxy hyb⟩ ⟨hy.1, hyb⟩ hxy
  · rcases le_total x b with hxb | hbx
    · exact le_trans (h₁ ⟨hx.1, hxb⟩ ⟨hab, le_refl b⟩ hxb) (h₂ ⟨le_refl b, hbc⟩ ⟨hby, hy.2⟩ hby)
    · exact h₂ ⟨hbx, hx.2⟩ ⟨hby, hy.2⟩ hxy

/-! ## The two-point steps -/

/-- Where `U` rises, `F` does: `9 + R²` rises with `z`. -/
theorem F_le_of_U_le {z₁ z₂ : ℝ} (h₀ : 0 ≤ z₁) (h₁₂ : z₁ ≤ z₂) (h₂ : z₂ < 1)
    (hU₀ : 0 < U z₁) (hU : U z₁ ≤ U z₂) : F z₁ ≤ F z₂ := by
  have e₁ : 0 < 1 - z₁ := by linarith
  have e₂ : 0 < 1 - z₂ := by linarith
  have q : z₁ / (1 - z₁) ≤ z₂ / (1 - z₂) := by
    rw [div_le_div_iff₀ e₁ e₂]; nlinarith
  have q₀ : 0 ≤ z₁ / (1 - z₁) := div_nonneg h₀ e₁.le
  have hq : (z₁ / (1 - z₁)) ^ 2 ≤ (z₂ / (1 - z₂)) ^ 2 := by nlinarith
  have hu : U z₁ ^ 2 ≤ U z₂ ^ 2 := by nlinarith
  unfold F
  exact mul_le_mul (by linarith) hu (sq_nonneg _) (by positivity)

theorem F_eq {z : ℝ} (h : z < 1) : F z = (P z / (1 - z)) * (U z ^ 2 / (1 - z)) := by
  have : (1 - z) ≠ 0 := by linarith
  unfold F P
  field_simp

/-- On the last cell `U` falls, but `F = (P / (1 - z)) (U² / (1 - z))` and both factors rise. -/
theorem F_le_last {z₁ z₂ : ℝ} (h₁ : (1162 : ℝ) / 1298 ≤ z₁) (h₁₂ : z₁ ≤ z₂) (h₂ : z₂ < 1)
    (hU₁ : U z₁ = ((1750487 : ℝ) / 1048576) + ((-86961 : ℝ) / 131072) * z₁) (hU₂ : U z₂ = ((1750487 : ℝ) / 1048576) + ((-86961 : ℝ) / 131072) * z₂) : F z₁ ≤ F z₂ := by
  have e₁ : 0 < 1 - z₁ := by linarith
  have e₂ : 0 < 1 - z₂ := by linarith
  rw [F_eq (by linarith), F_eq h₂]
  have hP : P z₁ / (1 - z₁) ≤ P z₂ / (1 - z₂) := by
    rw [div_le_div_iff₀ e₁ e₂]
    have key : P z₂ * (1 - z₁) - P z₁ * (1 - z₂)
        = (z₂ - z₁) * (1 - 10 * ((1 - z₁) * (1 - z₂))) := by
      unfold P; ring
    have a₁ : 1 - z₁ ≤ 136 / 1298 := by linarith
    have a₂ : 1 - z₂ ≤ 136 / 1298 := by linarith
    have hsmall : (1 - z₁) * (1 - z₂) ≤ 1 / 10 := by
      nlinarith [mul_le_mul a₁ a₂ e₂.le (by norm_num)]
    nlinarith [mul_nonneg (sub_nonneg.2 h₁₂)
      (by linarith : (0 : ℝ) ≤ 1 - 10 * ((1 - z₁) * (1 - z₂)))]
  have hQ : U z₁ ^ 2 / (1 - z₁) ≤ U z₂ ^ 2 / (1 - z₂) := by
    rw [div_le_div_iff₀ e₁ e₂, hU₁, hU₂]
    have key : (((1750487 : ℝ) / 1048576) + ((-86961 : ℝ) / 131072) * z₂) ^ 2 * (1 - z₁) - (((1750487 : ℝ) / 1048576) + ((-86961 : ℝ) / 131072) * z₁) ^ 2 * (1 - z₂)
        = (z₂ - z₁) * ((((1750487 : ℝ) / 1048576) + ((-86961 : ℝ) / 131072) * z₁) * (((1750487 : ℝ) / 1048576) + 2 * ((-86961 : ℝ) / 131072) - ((-86961 : ℝ) / 131072) * z₁)
          + ((-86961 : ℝ) / 131072) ^ 2 * (1 - z₁) * (z₂ - z₁)) := by
      ring
    have f₁ : 0 < ((1750487 : ℝ) / 1048576) + ((-86961 : ℝ) / 131072) * z₁ := by linarith
    have f₂ : 0 < ((1750487 : ℝ) / 1048576) + 2 * ((-86961 : ℝ) / 131072) - ((-86961 : ℝ) / 131072) * z₁ := by linarith
    have f₃ : 0 ≤ ((-86961 : ℝ) / 131072) ^ 2 * (1 - z₁) * (z₂ - z₁) :=
      mul_nonneg (mul_nonneg (sq_nonneg _) e₁.le) (sub_nonneg.2 h₁₂)
    have hbr : 0 ≤ (((1750487 : ℝ) / 1048576) + ((-86961 : ℝ) / 131072) * z₁) * (((1750487 : ℝ) / 1048576) + 2 * ((-86961 : ℝ) / 131072) - ((-86961 : ℝ) / 131072) * z₁)
        + ((-86961 : ℝ) / 131072) ^ 2 * (1 - z₁) * (z₂ - z₁) := by
      nlinarith [mul_pos f₁ f₂]
    nlinarith [mul_nonneg (sub_nonneg.2 h₁₂) hbr]
  have hP₀ : 0 ≤ P z₁ / (1 - z₁) := div_nonneg (P_pos _).le e₁.le
  have hQ₀ : 0 ≤ U z₁ ^ 2 / (1 - z₁) := div_nonneg (sq_nonneg _) e₁.le
  exact mul_le_mul hP hQ hQ₀ (le_trans hP₀ hP)

/-- Below `z = 9/10`, `P` falls and `U / z = A / z + b` falls, so `K = 1 / (P (U / z)²)`
rises. Only `A ≥ 0` matters, not the slope. -/
theorem K_le_of_affine_left {z₁ z₂ A b : ℝ} (h₀ : 0 ≤ z₁) (h₁₂ : z₁ ≤ z₂) (h₂ : z₂ ≤ 9 / 10)
    (hA : 0 ≤ A) (hU₁ : U z₁ = A + b * z₁) (hU₂ : U z₂ = A + b * z₂)
    (hp₁ : 0 < U z₁) (hp₂ : 0 < U z₂) : K z₁ ≤ K z₂ := by
  unfold K
  rw [div_le_div_iff₀ (mul_pos (P_pos _) (pow_pos hp₁ 2)) (mul_pos (P_pos _) (pow_pos hp₂ 2))]
  have hP : P z₂ ≤ P z₁ := by
    have key : P z₁ - P z₂ = (z₂ - z₁) * (18 - 10 * (z₁ + z₂)) := by unfold P; ring
    nlinarith [mul_nonneg (sub_nonneg.2 h₁₂) (by linarith : (0 : ℝ) ≤ 18 - 10 * (z₁ + z₂))]
  have hzu : z₁ * U z₂ ≤ z₂ * U z₁ := by
    rw [hU₁, hU₂]; nlinarith [mul_le_mul_of_nonneg_left h₁₂ hA]
  have hzu₀ : 0 ≤ z₁ * U z₂ := mul_nonneg h₀ hp₂.le
  have hsq : (z₁ * U z₂) ^ 2 ≤ (z₂ * U z₁) ^ 2 := by nlinarith
  calc z₁ ^ 2 * (P z₂ * U z₂ ^ 2) = P z₂ * (z₁ * U z₂) ^ 2 := by ring
    _ ≤ P z₁ * (z₁ * U z₂) ^ 2 := mul_le_mul_of_nonneg_right hP (sq_nonneg _)
    _ ≤ P z₁ * (z₂ * U z₁) ^ 2 := mul_le_mul_of_nonneg_left hsq (P_pos _).le
    _ = z₂ ^ 2 * (P z₁ * U z₁ ^ 2) := by ring

/-- Where `U` falls, `P / z²` falls too, so `K = 1 / ((P / z²) U²)` rises. -/
theorem K_le_of_affine_right {z₁ z₂ A b : ℝ} (h₀ : 0 ≤ z₁) (h₁₂ : z₁ ≤ z₂) (h₂ : z₂ ≤ 1)
    (hb : b ≤ 0) (hU₁ : U z₁ = A + b * z₁) (hU₂ : U z₂ = A + b * z₂)
    (hp₁ : 0 < U z₁) (hp₂ : 0 < U z₂) : K z₁ ≤ K z₂ := by
  unfold K
  rw [div_le_div_iff₀ (mul_pos (P_pos _) (pow_pos hp₁ 2)) (mul_pos (P_pos _) (pow_pos hp₂ 2))]
  have hPz : P z₂ * z₁ ^ 2 ≤ P z₁ * z₂ ^ 2 := by
    have key : P z₁ * z₂ ^ 2 - P z₂ * z₁ ^ 2
        = 9 * (z₂ - z₁) * (z₁ * (1 - z₂) + z₂ * (1 - z₁)) := by
      unfold P; ring
    have hm : 0 ≤ z₁ * (1 - z₂) + z₂ * (1 - z₁) :=
      add_nonneg (mul_nonneg h₀ (by linarith)) (mul_nonneg (by linarith) (by linarith))
    nlinarith [mul_nonneg (sub_nonneg.2 h₁₂) hm]
  have hU : U z₂ ≤ U z₁ := by
    rw [hU₁, hU₂]; nlinarith [mul_le_mul_of_nonpos_left h₁₂ hb]
  have hU2 : U z₂ ^ 2 ≤ U z₁ ^ 2 := by nlinarith
  calc z₁ ^ 2 * (P z₂ * U z₂ ^ 2) = (P z₂ * z₁ ^ 2) * U z₂ ^ 2 := by ring
    _ ≤ (P z₁ * z₂ ^ 2) * U z₂ ^ 2 := mul_le_mul_of_nonneg_right hPz (sq_nonneg _)
    _ ≤ (P z₁ * z₂ ^ 2) * U z₁ ^ 2 :=
        mul_le_mul_of_nonneg_left hU2 (mul_nonneg (P_pos _).le (sq_nonneg _))
    _ = z₂ ^ 2 * (P z₁ * U z₁ ^ 2) := by ring

/-! ## The nine cells: every ReLU settled, `U` affine -/
theorem U_cell1 {z : ℝ} (_h₀ : 0 ≤ z) (h₁ : z ≤ (304 : ℝ) / 886) :
    U z = ((524455 : ℝ) / 524288) + ((4477 : ℝ) / 1048576) * z := by
  unfold U; settle_relus
theorem U_cell2 {z : ℝ} (h₀ : (304 : ℝ) / 886 ≤ z) (h₁ : z ≤ (533 : ℝ) / 971) :
    U z = ((515183 : ℝ) / 524288) + ((58523 : ℝ) / 1048576) * z := by
  unfold U; settle_relus
theorem U_cell3 {z : ℝ} (h₀ : (533 : ℝ) / 971 ≤ z) (h₁ : z ≤ (631 : ℝ) / 976) :
    U z = ((972269 : ℝ) / 1048576) + ((82181 : ℝ) / 524288) * z := by
  unfold U; settle_relus
theorem U_cell4 {z : ℝ} (h₀ : (631 : ℝ) / 976 ≤ z) (h₁ : z ≤ (452 : ℝ) / 682) :
    U z = ((473199 : ℝ) / 524288) + ((102189 : ℝ) / 524288) * z := by
  unfold U; settle_relus
theorem U_cell5 {z : ℝ} (h₀ : (452 : ℝ) / 682 ≤ z) (h₁ : z ≤ (567 : ℝ) / 855) :
    U z = ((464837 : ℝ) / 524288) + ((57403 : ℝ) / 262144) * z := by
  unfold U; settle_relus
theorem U_cell6 {z : ℝ} (h₀ : (567 : ℝ) / 855 ≤ z) (h₁ : z ≤ (755 : ℝ) / 929) :
    U z = ((114083 : ℝ) / 131072) + ((127631 : ℝ) / 524288) * z := by
  unfold U; settle_relus
theorem U_cell7 {z : ℝ} (h₀ : (755 : ℝ) / 929 ≤ z) (h₁ : z ≤ (868 : ℝ) / 1067) :
    U z = ((970799 : ℝ) / 1048576) + ((183729 : ℝ) / 1048576) * z := by
  unfold U; settle_relus
theorem U_cell8 {z : ℝ} (h₀ : (868 : ℝ) / 1067 ≤ z) (h₁ : z ≤ (1162 : ℝ) / 1298) :
    U z = ((1046315 : ℝ) / 1048576) + ((22725 : ℝ) / 262144) * z := by
  unfold U; settle_relus
theorem U_cell9 {z : ℝ} (h₀ : (1162 : ℝ) / 1298 ≤ z) (_h₁ : z ≤ 1) :
    U z = ((1750487 : ℝ) / 1048576) + ((-86961 : ℝ) / 131072) * z := by
  unfold U; settle_relus
/-! ## `F = (9 + R²) U²` rises across `[0, 1)` -/
theorem F_cell1 : MonotoneOn F (Icc (0) ((304 : ℝ) / 886)) := by
  intro x hx y hy hxy
  refine F_le_of_U_le (by linarith [hx.1]) hxy (by linarith [hy.2])
    (U_pos (by linarith [hx.1]) (by linarith [hx.2])) ?_
  rw [U_cell1 hx.1 hx.2, U_cell1 hy.1 hy.2]; linarith
theorem F_cell2 : MonotoneOn F (Icc ((304 : ℝ) / 886) ((533 : ℝ) / 971)) := by
  intro x hx y hy hxy
  refine F_le_of_U_le (by linarith [hx.1]) hxy (by linarith [hy.2])
    (U_pos (by linarith [hx.1]) (by linarith [hx.2])) ?_
  rw [U_cell2 hx.1 hx.2, U_cell2 hy.1 hy.2]; linarith
theorem F_cell3 : MonotoneOn F (Icc ((533 : ℝ) / 971) ((631 : ℝ) / 976)) := by
  intro x hx y hy hxy
  refine F_le_of_U_le (by linarith [hx.1]) hxy (by linarith [hy.2])
    (U_pos (by linarith [hx.1]) (by linarith [hx.2])) ?_
  rw [U_cell3 hx.1 hx.2, U_cell3 hy.1 hy.2]; linarith
theorem F_cell4 : MonotoneOn F (Icc ((631 : ℝ) / 976) ((452 : ℝ) / 682)) := by
  intro x hx y hy hxy
  refine F_le_of_U_le (by linarith [hx.1]) hxy (by linarith [hy.2])
    (U_pos (by linarith [hx.1]) (by linarith [hx.2])) ?_
  rw [U_cell4 hx.1 hx.2, U_cell4 hy.1 hy.2]; linarith
theorem F_cell5 : MonotoneOn F (Icc ((452 : ℝ) / 682) ((567 : ℝ) / 855)) := by
  intro x hx y hy hxy
  refine F_le_of_U_le (by linarith [hx.1]) hxy (by linarith [hy.2])
    (U_pos (by linarith [hx.1]) (by linarith [hx.2])) ?_
  rw [U_cell5 hx.1 hx.2, U_cell5 hy.1 hy.2]; linarith
theorem F_cell6 : MonotoneOn F (Icc ((567 : ℝ) / 855) ((755 : ℝ) / 929)) := by
  intro x hx y hy hxy
  refine F_le_of_U_le (by linarith [hx.1]) hxy (by linarith [hy.2])
    (U_pos (by linarith [hx.1]) (by linarith [hx.2])) ?_
  rw [U_cell6 hx.1 hx.2, U_cell6 hy.1 hy.2]; linarith
theorem F_cell7 : MonotoneOn F (Icc ((755 : ℝ) / 929) ((868 : ℝ) / 1067)) := by
  intro x hx y hy hxy
  refine F_le_of_U_le (by linarith [hx.1]) hxy (by linarith [hy.2])
    (U_pos (by linarith [hx.1]) (by linarith [hx.2])) ?_
  rw [U_cell7 hx.1 hx.2, U_cell7 hy.1 hy.2]; linarith
theorem F_cell8 : MonotoneOn F (Icc ((868 : ℝ) / 1067) ((1162 : ℝ) / 1298)) := by
  intro x hx y hy hxy
  refine F_le_of_U_le (by linarith [hx.1]) hxy (by linarith [hy.2])
    (U_pos (by linarith [hx.1]) (by linarith [hx.2])) ?_
  rw [U_cell8 hx.1 hx.2, U_cell8 hy.1 hy.2]; linarith
theorem F_cell9 : MonotoneOn F (Ico ((1162 : ℝ) / 1298) 1) := by
  intro x hx y hy hxy
  exact F_le_last hx.1 hxy hy.2 (U_cell9 hx.1 hx.2.le) (U_cell9 (le_trans hx.1 hxy) hy.2.le)
/-- `F` rises across the whole compactified ray `z ∈ [0, 1)`. -/
theorem F_mono : MonotoneOn F (Ico 0 1) :=
  monotoneOn_glue (by norm_num) (by norm_num) F_cell1
      (monotoneOn_glue (by norm_num) (by norm_num) F_cell2
      (monotoneOn_glue (by norm_num) (by norm_num) F_cell3
      (monotoneOn_glue (by norm_num) (by norm_num) F_cell4
      (monotoneOn_glue (by norm_num) (by norm_num) F_cell5
      (monotoneOn_glue (by norm_num) (by norm_num) F_cell6
      (monotoneOn_glue (by norm_num) (by norm_num) F_cell7
      (monotoneOn_glue (by norm_num) (by norm_num) F_cell8
      (F_cell9))))))))
/-! ## `K = (R λ)²` rises across `[0, 1)` -/
theorem K_cell1 : MonotoneOn K (Icc (0) ((304 : ℝ) / 886)) := by
  intro x hx y hy hxy
  exact K_le_of_affine_left (by linarith [hx.1]) hxy (by linarith [hy.2]) (by norm_num)
    (U_cell1 hx.1 hx.2) (U_cell1 hy.1 hy.2)
    (U_pos (by linarith [hx.1]) (by linarith [hx.2])) (U_pos (by linarith [hy.1]) (by linarith [hy.2]))
theorem K_cell2 : MonotoneOn K (Icc ((304 : ℝ) / 886) ((533 : ℝ) / 971)) := by
  intro x hx y hy hxy
  exact K_le_of_affine_left (by linarith [hx.1]) hxy (by linarith [hy.2]) (by norm_num)
    (U_cell2 hx.1 hx.2) (U_cell2 hy.1 hy.2)
    (U_pos (by linarith [hx.1]) (by linarith [hx.2])) (U_pos (by linarith [hy.1]) (by linarith [hy.2]))
theorem K_cell3 : MonotoneOn K (Icc ((533 : ℝ) / 971) ((631 : ℝ) / 976)) := by
  intro x hx y hy hxy
  exact K_le_of_affine_left (by linarith [hx.1]) hxy (by linarith [hy.2]) (by norm_num)
    (U_cell3 hx.1 hx.2) (U_cell3 hy.1 hy.2)
    (U_pos (by linarith [hx.1]) (by linarith [hx.2])) (U_pos (by linarith [hy.1]) (by linarith [hy.2]))
theorem K_cell4 : MonotoneOn K (Icc ((631 : ℝ) / 976) ((452 : ℝ) / 682)) := by
  intro x hx y hy hxy
  exact K_le_of_affine_left (by linarith [hx.1]) hxy (by linarith [hy.2]) (by norm_num)
    (U_cell4 hx.1 hx.2) (U_cell4 hy.1 hy.2)
    (U_pos (by linarith [hx.1]) (by linarith [hx.2])) (U_pos (by linarith [hy.1]) (by linarith [hy.2]))
theorem K_cell5 : MonotoneOn K (Icc ((452 : ℝ) / 682) ((567 : ℝ) / 855)) := by
  intro x hx y hy hxy
  exact K_le_of_affine_left (by linarith [hx.1]) hxy (by linarith [hy.2]) (by norm_num)
    (U_cell5 hx.1 hx.2) (U_cell5 hy.1 hy.2)
    (U_pos (by linarith [hx.1]) (by linarith [hx.2])) (U_pos (by linarith [hy.1]) (by linarith [hy.2]))
theorem K_cell6 : MonotoneOn K (Icc ((567 : ℝ) / 855) ((755 : ℝ) / 929)) := by
  intro x hx y hy hxy
  exact K_le_of_affine_left (by linarith [hx.1]) hxy (by linarith [hy.2]) (by norm_num)
    (U_cell6 hx.1 hx.2) (U_cell6 hy.1 hy.2)
    (U_pos (by linarith [hx.1]) (by linarith [hx.2])) (U_pos (by linarith [hy.1]) (by linarith [hy.2]))
theorem K_cell7 : MonotoneOn K (Icc ((755 : ℝ) / 929) ((868 : ℝ) / 1067)) := by
  intro x hx y hy hxy
  exact K_le_of_affine_left (by linarith [hx.1]) hxy (by linarith [hy.2]) (by norm_num)
    (U_cell7 hx.1 hx.2) (U_cell7 hy.1 hy.2)
    (U_pos (by linarith [hx.1]) (by linarith [hx.2])) (U_pos (by linarith [hy.1]) (by linarith [hy.2]))
theorem K_cell8 : MonotoneOn K (Icc ((868 : ℝ) / 1067) ((1162 : ℝ) / 1298)) := by
  intro x hx y hy hxy
  exact K_le_of_affine_left (by linarith [hx.1]) hxy (by linarith [hy.2]) (by norm_num)
    (U_cell8 hx.1 hx.2) (U_cell8 hy.1 hy.2)
    (U_pos (by linarith [hx.1]) (by linarith [hx.2])) (U_pos (by linarith [hy.1]) (by linarith [hy.2]))
theorem K_cell9 : MonotoneOn K (Ico ((1162 : ℝ) / 1298) 1) := by
  intro x hx y hy hxy
  exact K_le_of_affine_right (by linarith [hx.1]) hxy hy.2.le (by norm_num)
    (U_cell9 hx.1 hx.2.le) (U_cell9 (le_trans hx.1 hxy) hy.2.le)
    (U_pos (by linarith [hx.1]) hx.2.le) (U_pos (by linarith [hx.1, hxy]) hy.2.le)

/-- `K` rises across the whole compactified ray `z ∈ [0, 1)`. -/
theorem K_mono : MonotoneOn K (Ico 0 1) :=
  monotoneOn_glue (by norm_num) (by norm_num) K_cell1
      (monotoneOn_glue (by norm_num) (by norm_num) K_cell2
      (monotoneOn_glue (by norm_num) (by norm_num) K_cell3
      (monotoneOn_glue (by norm_num) (by norm_num) K_cell4
      (monotoneOn_glue (by norm_num) (by norm_num) K_cell5
      (monotoneOn_glue (by norm_num) (by norm_num) K_cell6
      (monotoneOn_glue (by norm_num) (by norm_num) K_cell7
      (monotoneOn_glue (by norm_num) (by norm_num) K_cell8
      (K_cell9))))))))

/-! ## Back to `R = z / (1 - z)` -/

theorem z_mem {R : ℝ} (hR : 0 ≤ R) : R / (1 + R) ∈ Ico (0 : ℝ) 1 :=
  ⟨div_nonneg hR (by linarith), (div_lt_one (by linarith)).2 (by linarith)⟩

theorem z_le {R₁ R₂ : ℝ} (h₀ : 0 ≤ R₁) (h₁₂ : R₁ ≤ R₂) : R₁ / (1 + R₁) ≤ R₂ / (1 + R₂) := by
  rw [div_le_div_iff₀ (by linarith) (by linarith)]; nlinarith

theorem one_sub_z {R : ℝ} (hR : 0 ≤ R) : 1 - R / (1 + R) = 1 / (1 + R) := by
  have : (1 + R) ≠ 0 := by linarith
  field_simp
  ring

theorem ratio_eq {R : ℝ} (hR : 0 ≤ R) : R / (1 + R) / (1 - R / (1 + R)) = R := by
  have : (1 + R) ≠ 0 := by linarith
  rw [one_sub_z hR]
  field_simp

theorem lam_eq (R : ℝ) : neuralLam R = 1 / (Real.sqrt (9 + R ^ 2) * U (R / (1 + R))) := rfl

theorem lam_denom_pos {R : ℝ} (hR : 0 ≤ R) : 0 < Real.sqrt (9 + R ^ 2) * U (R / (1 + R)) :=
  mul_pos (Real.sqrt_pos.2 (by positivity)) (U_pos (z_mem hR).1 (z_mem hR).2.le)

theorem denom_sq {R : ℝ} (hR : 0 ≤ R) :
    (Real.sqrt (9 + R ^ 2) * U (R / (1 + R))) ^ 2 = F (R / (1 + R)) := by
  rw [mul_pow, Real.sq_sqrt (by positivity)]
  unfold F
  rw [ratio_eq hR]

theorem flux_sq {R : ℝ} (hR : 0 ≤ R) : (R * neuralLam R) ^ 2 = K (R / (1 + R)) := by
  have h₁ : (1 + R) ≠ 0 := by linarith
  have hU : U (R / (1 + R)) ≠ 0 := (U_pos (z_mem hR).1 (z_mem hR).2.le).ne'
  have h₉ : (9 + R ^ 2) ≠ 0 := by positivity
  rw [lam_eq, mul_one_div, div_pow, mul_pow, Real.sq_sqrt (by positivity)]
  unfold K P
  rw [one_sub_z hR]
  field_simp

end Shape

open Shape

theorem neuralLam_pos {R : ℝ} (hR : 0 ≤ R) : 0 < neuralLam R := by
  rw [lam_eq]; exact one_div_pos.2 (lam_denom_pos hR)

/-- **The neural limiter never rises:** `R₁ ≤ R₂ → λ_θ(R₂) ≤ λ_θ(R₁)` for all `0 ≤ R₁`. -/
theorem neuralLam_antitone {R₁ R₂ : ℝ} (h₀ : 0 ≤ R₁) (h₁₂ : R₁ ≤ R₂) :
    neuralLam R₂ ≤ neuralLam R₁ := by
  have h₀' : 0 ≤ R₂ := le_trans h₀ h₁₂
  have hF := F_mono (z_mem h₀) (z_mem h₀') (z_le h₀ h₁₂)
  rw [← denom_sq h₀, ← denom_sq h₀'] at hF
  have p₁ := lam_denom_pos h₀
  have p₂ := lam_denom_pos h₀'
  rw [lam_eq, lam_eq]
  exact one_div_le_one_div_of_le p₁ (by nlinarith)

/-- **The flux factor never falls:** `R₁ ≤ R₂ → R₁ λ_θ(R₁) ≤ R₂ λ_θ(R₂)` for all `0 ≤ R₁`. With
`R λ = |F| / (c E)`, a steeper gradient never drives a smaller flux. -/
theorem neuralFluxFactor_monotone {R₁ R₂ : ℝ} (h₀ : 0 ≤ R₁) (h₁₂ : R₁ ≤ R₂) :
    R₁ * neuralLam R₁ ≤ R₂ * neuralLam R₂ := by
  have h₀' : 0 ≤ R₂ := le_trans h₀ h₁₂
  have hK := K_mono (z_mem h₀) (z_mem h₀') (z_le h₀ h₁₂)
  rw [← flux_sq h₀, ← flux_sq h₀'] at hK
  have a := mul_nonneg h₀ (neuralLam_pos h₀).le
  have b := mul_nonneg h₀' (neuralLam_pos h₀').le
  nlinarith

/-- **Realizability (upper):** the Eddington factor `χ = λ_θ + (R λ_θ)²` is at most 1 for all
`R ≥ 0`. Up to `R = 8` this needs only `h_θ ≥ 0`; beyond, where the Larsen limiter itself
overshoots 1, it needs the network's last two cells, each closed by a polynomial in `R - R₀`
with positive coefficients. -/
theorem neuralEddington_le_one {R : ℝ} (hR : 0 ≤ R) :
    neuralLam R + (R * neuralLam R) ^ 2 ≤ 1 := by
  obtain ⟨hz₀, hz₁⟩ := z_mem hR
  have hv := lam_denom_pos hR
  have hu₁ : 1 < U (R / (1 + R)) := one_lt_U hz₀ hz₁.le
  rw [lam_eq]
  set s := Real.sqrt (9 + R ^ 2) with hsdef
  set u := U (R / (1 + R)) with hudef
  have hs : s ^ 2 = 9 + R ^ 2 := Real.sq_sqrt (by positivity)
  have hs₀ : 0 ≤ s := Real.sqrt_nonneg _
  have key : s * u ≤ (9 + R ^ 2) * u ^ 2 - R ^ 2 := by
    rcases le_total R 8 with h8 | h8
    · have hs9 : s ≤ 9 := by nlinarith [mul_le_mul h8 h8 hR (by norm_num : (0 : ℝ) ≤ 8)]
      have hu₀ : 0 ≤ u := by linarith
      nlinarith [mul_le_mul_of_nonneg_right hs9 hu₀,
        mul_nonneg (sq_nonneg R) (by nlinarith : (0 : ℝ) ≤ u ^ 2 - 1)]
    · have hz8 : (8 : ℝ) / 9 ≤ R / (1 + R) := by
        rw [div_le_div_iff₀ (by norm_num) (by linarith)]; linarith
      have h2s : 2 * R * s ≤ 2 * R ^ 2 + 9 := by
        have e : (2 * R * s) ^ 2 = 4 * R ^ 2 * (9 + R ^ 2) := by rw [mul_pow, hs]; ring
        nlinarith [mul_nonneg (mul_nonneg (by norm_num : (0 : ℝ) ≤ 2) hR) hs₀]
      have hu₀ : 0 < u := by linarith
      suffices h : (2 * R ^ 2 + 9) * u ≤ 2 * R * ((9 + R ^ 2) * u ^ 2 - R ^ 2) by
        have h4 : 2 * R * (s * u) ≤ 2 * R * ((9 + R ^ 2) * u ^ 2 - R ^ 2) := by
          nlinarith [mul_le_mul_of_nonneg_right h2s hu₀.le]
        exact le_of_mul_le_mul_left h4 (by linarith)
      have e₁ : (1 + R) ≠ 0 := by linarith
      have cell : ∀ A b : ℝ, u = A + b * (R / (1 + R)) → u * (1 + R) = A + (A + b) * R := by
        intro A b hu; rw [hu]; field_simp; ring
      have finish : ∀ N : ℝ, u * (1 + R) = N →
          0 ≤ 2 * R * ((9 + R ^ 2) * N ^ 2 - R ^ 2 * (1 + R) ^ 2) - (2 * R ^ 2 + 9) * (1 + R) * N →
          (2 * R ^ 2 + 9) * u ≤ 2 * R * ((9 + R ^ 2) * u ^ 2 - R ^ 2) := by
        intro N hN hQ
        refine le_of_mul_le_mul_right ?_ (by positivity : (0 : ℝ) < (1 + R) ^ 2)
        have e1 : (2 * R ^ 2 + 9) * u * (1 + R) ^ 2 = (2 * R ^ 2 + 9) * (1 + R) * (u * (1 + R)) := by
          ring
        have e2 : 2 * R * ((9 + R ^ 2) * u ^ 2 - R ^ 2) * (1 + R) ^ 2
            = 2 * R * ((9 + R ^ 2) * (u * (1 + R)) ^ 2 - R ^ 2 * (1 + R) ^ 2) := by
          ring
        rw [e1, e2, hN]; linarith
      rcases le_total (R / (1 + R)) ((1162 : ℝ) / 1298) with hk | hk
      · refine finish _ (cell _ _ (U_cell8 (by linarith) hk)) ?_
        have ht : 0 ≤ R - 8 := by linarith
        nlinarith [ht, pow_nonneg ht 2, pow_nonneg ht 3, pow_nonneg ht 4, pow_nonneg ht 5]
      · refine finish _ (cell _ _ (U_cell9 hk hz₁.le)) ?_
        have hR9 : (581 : ℝ) / 68 ≤ R := by
          rw [div_le_div_iff₀ (by norm_num) (by linarith)] at hk; linarith
        have ht : 0 ≤ R - 581 / 68 := by linarith
        nlinarith [ht, pow_nonneg ht 2, pow_nonneg ht 3, pow_nonneg ht 4, pow_nonneg ht 5]
  have hsq : (s * u) ^ 2 = (9 + R ^ 2) * u ^ 2 := by rw [mul_pow, hs]
  have e : 1 / (s * u) + (R * (1 / (s * u))) ^ 2 = (s * u + R ^ 2) / (s * u) ^ 2 := by
    field_simp
  rw [e, div_le_one (by positivity)]
  nlinarith [key, hsq]

/-- **Realizability (lower) fails at `R = 0`:** `χ(0) = λ_θ(0) = 1 / (3 (1 + h_θ(0))) < 1/3`.
The network misses the diffusion limit `λ(0) = 1/3` by the factor `1 + 167/524288`. -/
theorem neuralEddington_lt_third_at_zero : neuralLam 0 + (0 * neuralLam 0) ^ 2 < 1 / 3 := by
  have hU := U_cell1 (le_refl (0 : ℝ)) (by norm_num)
  have h9 : Real.sqrt (9 + (0 : ℝ) ^ 2) = 3 := by
    rw [show (9 + (0 : ℝ) ^ 2) = 3 ^ 2 by norm_num]; exact Real.sqrt_sq (by norm_num)
  rw [lam_eq, h9, show (0 : ℝ) / (1 + 0) = 0 by norm_num, hU]
  norm_num

/-- `λ_θ` is the limiter of `neuralDiff`: `σ D_θ(σ, g, c) / c = λ_θ(g / σ)`. -/
theorem neuralLimiter_eq_lam {σ g c : ℝ} (hσ : 0 < σ) (hg : 0 ≤ g) (hc : 0 < c) :
    σ * neuralDiff σ g c / c = neuralLam (g / σ) := by
  have hσ' : σ ≠ 0 := hσ.ne'
  have hσg : σ + g ≠ 0 := by linarith
  have hz : g / σ / (1 + g / σ) = g / (σ + g) := by
    field_simp
  have hs : Real.sqrt (9 * σ ^ 2 + g ^ 2) = σ * Real.sqrt (9 + (g / σ) ^ 2) := by
    rw [show 9 * σ ^ 2 + g ^ 2 = σ ^ 2 * (9 + (g / σ) ^ 2) by field_simp,
      Real.sqrt_mul (sq_nonneg σ), Real.sqrt_sq hσ.le]
  have hU := U_pos (z_mem (div_nonneg hg hσ.le)).1 (z_mem (div_nonneg hg hσ.le)).2.le
  have hsq : 0 < Real.sqrt (9 + (g / σ) ^ 2) := Real.sqrt_pos.2 (by positivity)
  unfold neuralDiff
  rw [lam_eq, hz, hs]
  unfold U
  field_simp

end Noether.Library.Crown


import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.LocalExtr.Basic
import Mathlib.Topology.Order.Compact
import Mathlib.Tactic

/-!
# Verified PINN Certification: Interval Bounds, ReLU³ Derivatives, and Parabolic Maximum Principle

This module provides a self-contained, zero-`sorry` Lean 4 verification stack for
Physics-Informed Neural Networks (PINNs):

1. **Sound Rational Interval Arithmetic (`Iv`)**: computable rational interval
   operations (`add`, `sub`, `scale`, `mul`, `relu1`, `relu2`, `relu3`) with
   machine-checked soundness theorems into `ℝ`.
2. **Exact $C^2$ Derivatives of `ReLU³`**: `HasDerivAt` proofs that
   $\sigma(z) = \max(z, 0)^3$ has continuous first derivative $3\max(z, 0)^2$
   and continuous second derivative $6\max(z, 0)$ everywhere on `ℝ`.
3. **1D Parabolic Maximum Principle (`parabolic_error_bound`)**: turns a global
   PDE residual bound $|\partial_t u_\theta - \alpha\,\partial_{xx} u_\theta| \le \varepsilon$
   on $[0, 1] \times [0, T]$ (with matching initial & Dirichlet boundary conditions)
   into a rigorous $L^\infty$ error bound against *every* true $C^{2,1}$ solution:
   $$\forall x \in [0, 1],\; \forall t \in [0, T], \quad |u_\theta(x, t) - u_{\mathrm{true}}(x, t)| \le \varepsilon \cdot t.$$
4. **Trained 1D Heat-Equation PINN (`heatPinn`)**: a real JAX-trained `ReLU³` PINN
   (6 hidden neurons, 4 switching across spacetime, quantized to exact dyadic
   rationals $k / 1024$) certified to satisfy:
   * Exact initial condition, Dirichlet BCs, and reflection symmetry,
   * Global physical maximum principle $0 \le u_\theta(x, t) \le 1$,
   * Global continuous PDE residual $|\partial_t u_\theta - \frac{1}{10}\partial_{xx} u_\theta| \le \frac{1}{10}$,
   * Global $L^\infty$ error bound $|u_\theta(x, t) - u_{\mathrm{true}}(x, t)| \le \frac{1}{20}$ ($5\%$).
-/

namespace Noether.Library.Pinn

-- ============================================================================
-- 1. Sound Rational Interval Arithmetic
-- ============================================================================

/-- A closed rational interval `[lo, hi]`. -/
structure Iv where
  lo : ℚ
  hi : ℚ
  deriving Repr, DecidableEq

/-- Real membership in a rational interval. -/
def Iv.mem (x : ℝ) (I : Iv) : Prop :=
  (I.lo : ℝ) ≤ x ∧ x ≤ (I.hi : ℝ)

def Iv.const (c : ℚ) : Iv := ⟨c, c⟩

def Iv.add (a b : Iv) : Iv := ⟨a.lo + b.lo, a.hi + b.hi⟩

def Iv.sub (a b : Iv) : Iv := ⟨a.lo - b.hi, a.hi - b.lo⟩

def Iv.scale (c : ℚ) (a : Iv) : Iv :=
  if 0 ≤ c.num then ⟨c * a.lo, c * a.hi⟩ else ⟨c * a.hi, c * a.lo⟩

def Iv.mul (a b : Iv) : Iv :=
  let p1 := a.lo * b.lo
  let p2 := a.lo * b.hi
  let p3 := a.hi * b.lo
  let p4 := a.hi * b.hi
  ⟨min (min p1 p2) (min p3 p4), max (max p1 p2) (max p3 p4)⟩

def Iv.relu1 (a : Iv) : Iv := ⟨max a.lo 0, max a.hi 0⟩

def Iv.relu2 (a : Iv) : Iv :=
  let r := Iv.relu1 a
  ⟨r.lo * r.lo, r.hi * r.hi⟩

def Iv.relu3 (a : Iv) : Iv :=
  let r := Iv.relu1 a
  ⟨r.lo * r.lo * r.lo, r.hi * r.hi * r.hi⟩

lemma Iv.mem_const (c : ℚ) : Iv.mem (c : ℝ) (Iv.const c) :=
  ⟨le_rfl, le_rfl⟩

lemma Iv.mem_add {x y : ℝ} {a b : Iv} (hx : a.mem x) (hy : b.mem y) :
    (a.add b).mem (x + y) := by
  simp only [Iv.mem, Iv.add, Rat.cast_add]
  exact ⟨add_le_add hx.1 hy.1, add_le_add hx.2 hy.2⟩

lemma Iv.mem_sub {x y : ℝ} {a b : Iv} (hx : a.mem x) (hy : b.mem y) :
    (a.sub b).mem (x - y) := by
  simp only [Iv.mem, Iv.sub, Rat.cast_sub]
  exact ⟨sub_le_sub hx.1 hy.2, sub_le_sub hx.2 hy.1⟩

lemma Iv.mem_scale (c : ℚ) {x : ℝ} {a : Iv} (hx : a.mem x) :
    (Iv.scale c a).mem ((c : ℝ) * x) := by
  unfold Iv.scale
  split_ifs with hc
  · have hcq : (0 : ℚ) ≤ c := Rat.num_nonneg.mp hc
    have hc' : (0 : ℝ) ≤ (c : ℝ) := by exact_mod_cast hcq
    simp only [Iv.mem, Rat.cast_mul]
    exact ⟨mul_le_mul_of_nonneg_left hx.1 hc', mul_le_mul_of_nonneg_left hx.2 hc'⟩
  · have hcq : c ≤ 0 := Rat.num_nonpos.mp (le_of_not_ge hc)
    have hc' : (c : ℝ) ≤ 0 := by exact_mod_cast hcq
    simp only [Iv.mem, Rat.cast_mul]
    exact ⟨mul_le_mul_of_nonpos_left hx.2 hc', mul_le_mul_of_nonpos_left hx.1 hc'⟩

private lemma mul_between_corners {x y a₁ a₂ b₁ b₂ : ℝ}
    (hx1 : a₁ ≤ x) (hx2 : x ≤ a₂) (hy1 : b₁ ≤ y) (hy2 : y ≤ b₂) :
    min (min (a₁ * b₁) (a₁ * b₂)) (min (a₂ * b₁) (a₂ * b₂)) ≤ x * y ∧
    x * y ≤ max (max (a₁ * b₁) (a₁ * b₂)) (max (a₂ * b₁) (a₂ * b₂)) := by
  have hlo : min (x * b₁) (x * b₂) ≤ x * y := by
    by_cases hx : 0 ≤ x
    · exact le_trans (min_le_left _ _) (mul_le_mul_of_nonneg_left hy1 hx)
    · exact le_trans (min_le_right _ _) (mul_le_mul_of_nonpos_left hy2 (le_of_not_ge hx))
  have hlo1 : min (a₁ * b₁) (a₂ * b₁) ≤ x * b₁ := by
    by_cases hb : 0 ≤ b₁
    · exact le_trans (min_le_left _ _) (mul_le_mul_of_nonneg_right hx1 hb)
    · exact le_trans (min_le_right _ _) (mul_le_mul_of_nonpos_right hx2 (le_of_not_ge hb))
  have hlo2 : min (a₁ * b₂) (a₂ * b₂) ≤ x * b₂ := by
    by_cases hb : 0 ≤ b₂
    · exact le_trans (min_le_left _ _) (mul_le_mul_of_nonneg_right hx1 hb)
    · exact le_trans (min_le_right _ _) (mul_le_mul_of_nonpos_right hx2 (le_of_not_ge hb))
  have hhi : x * y ≤ max (x * b₁) (x * b₂) := by
    by_cases hx : 0 ≤ x
    · exact le_trans (mul_le_mul_of_nonneg_left hy2 hx) (le_max_right _ _)
    · exact le_trans (mul_le_mul_of_nonpos_left hy1 (le_of_not_ge hx)) (le_max_left _ _)
  have hhi1 : x * b₁ ≤ max (a₁ * b₁) (a₂ * b₁) := by
    by_cases hb : 0 ≤ b₁
    · exact le_trans (mul_le_mul_of_nonneg_right hx2 hb) (le_max_right _ _)
    · exact le_trans (mul_le_mul_of_nonpos_right hx1 (le_of_not_ge hb)) (le_max_left _ _)
  have hhi2 : x * b₂ ≤ max (a₁ * b₂) (a₂ * b₂) := by
    by_cases hb : 0 ≤ b₂
    · exact le_trans (mul_le_mul_of_nonneg_right hx2 hb) (le_max_right _ _)
    · exact le_trans (mul_le_mul_of_nonpos_right hx1 (le_of_not_ge hb)) (le_max_left _ _)
  constructor
  · refine le_trans ?_ hlo
    exact le_min
      (le_trans (le_min (le_trans (min_le_left _ _) (min_le_left _ _))
        (le_trans (min_le_right _ _) (min_le_left _ _))) hlo1)
      (le_trans (le_min (le_trans (min_le_left _ _) (min_le_right _ _))
        (le_trans (min_le_right _ _) (min_le_right _ _))) hlo2)
  · refine le_trans hhi ?_
    exact max_le
      (le_trans hhi1 (max_le (le_trans (le_max_left _ _) (le_max_left _ _))
        (le_trans (le_max_left _ _) (le_max_right _ _))))
      (le_trans hhi2 (max_le (le_trans (le_max_right _ _) (le_max_left _ _))
        (le_trans (le_max_right _ _) (le_max_right _ _))))

lemma Iv.mem_mul {x y : ℝ} {a b : Iv} (hx : a.mem x) (hy : b.mem y) :
    (a.mul b).mem (x * y) := by
  simp only [Iv.mem, Iv.mul, Rat.cast_min, Rat.cast_max, Rat.cast_mul]
  exact mul_between_corners hx.1 hx.2 hy.1 hy.2

lemma Iv.mem_relu1 {x : ℝ} {a : Iv} (hx : a.mem x) :
    (a.relu1).mem (max x 0) := by
  simp only [Iv.mem, Iv.relu1, Rat.cast_max, Rat.cast_zero]
  exact ⟨max_le_max hx.1 le_rfl, max_le_max hx.2 le_rfl⟩

lemma Iv.mem_relu2 {x : ℝ} {a : Iv} (hx : a.mem x) :
    (a.relu2).mem ((max x 0) ^ 2) := by
  have hr := Iv.mem_relu1 hx
  simp only [Iv.mem, Iv.relu2, Iv.relu1, Rat.cast_mul, Rat.cast_max, Rat.cast_zero] at hr ⊢
  have hlo : (0 : ℝ) ≤ max (a.lo : ℝ) 0 := le_max_right _ _
  have hm : (0 : ℝ) ≤ max x 0 := le_max_right _ _
  constructor <;> nlinarith [hr.1, hr.2, hlo, hm]

lemma Iv.mem_relu3 {x : ℝ} {a : Iv} (hx : a.mem x) :
    (a.relu3).mem ((max x 0) ^ 3) := by
  have hr := Iv.mem_relu1 hx
  simp only [Iv.mem, Iv.relu3, Iv.relu1, Rat.cast_mul, Rat.cast_max, Rat.cast_zero] at hr ⊢
  have hlo : (0 : ℝ) ≤ max (a.lo : ℝ) 0 := le_max_right _ _
  have hm : (0 : ℝ) ≤ max x 0 := le_max_right _ _
  have hsq1 : max (a.lo : ℝ) 0 * max (a.lo : ℝ) 0 ≤ max x 0 * max x 0 := by
    nlinarith [hr.1, hlo, hm]
  have hsq2 : max x 0 * max x 0 ≤ max (a.hi : ℝ) 0 * max (a.hi : ℝ) 0 := by
    nlinarith [hr.2, hm]
  constructor <;> nlinarith [hr.1, hr.2, hlo, hm, hsq1, hsq2]

-- ============================================================================
-- 2. Exact C² Derivatives of ReLU³
-- ============================================================================

/-- `max x 0 ^ 2` is differentiable everywhere with derivative `2 * max x 0`. -/
theorem hasDerivAt_relu2 (z : ℝ) :
    HasDerivAt (fun x : ℝ => (max x 0) ^ 2) (2 * max z 0) z := by
  rcases lt_trichotomy z 0 with hz | rfl | hz
  · have hev : (fun x : ℝ => (max x 0) ^ 2) =ᶠ[nhds z] (fun _ => (0 : ℝ)) := by
      filter_upwards [Iio_mem_nhds hz] with x hx
      have hx' : x < 0 := hx
      simp [max_eq_right (le_of_lt hx')]
    have h0 : HasDerivAt (fun _ : ℝ => (0 : ℝ)) 0 z := hasDerivAt_const z 0
    have h1 := h0.congr_of_eventuallyEq hev
    simpa [max_eq_right (le_of_lt hz)] using h1
  · rw [max_self, mul_zero, hasDerivAt_iff_isLittleO_nhds_zero]
    rw [Asymptotics.isLittleO_iff]
    intro c hc
    filter_upwards [Metric.ball_mem_nhds 0 hc] with h hh
    rw [Metric.mem_ball, dist_zero_right, Real.norm_eq_abs] at hh
    simp only [zero_add, max_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
      sub_zero, smul_eq_mul, mul_zero, Real.norm_eq_abs]
    have hle : |max h 0| ≤ |h| := by
      rw [abs_of_nonneg (le_max_right _ _)]
      exact max_le (le_abs_self h) (abs_nonneg h)
    have hsq : |(max h 0) ^ 2| ≤ |h| * |h| := by
      rw [abs_pow, sq]
      exact mul_le_mul hle hle (abs_nonneg _) (abs_nonneg _)
    nlinarith [abs_nonneg h]
  · have hev : (fun x : ℝ => (max x 0) ^ 2) =ᶠ[nhds z] (fun x : ℝ => x ^ 2) := by
      filter_upwards [Ioi_mem_nhds hz] with x hx
      have hx' : 0 < x := hx
      simp [max_eq_left (le_of_lt hx')]
    have h1 : HasDerivAt (fun x : ℝ => x ^ 2) (2 * z) z := by
      simpa using (hasDerivAt_pow 2 z)
    have h2 := h1.congr_of_eventuallyEq hev
    simpa [max_eq_left (le_of_lt hz)] using h2

/-- `max x 0 ^ 3` is differentiable everywhere with derivative `3 * max x 0 ^ 2`. -/
theorem hasDerivAt_relu3 (z : ℝ) :
    HasDerivAt (fun x : ℝ => (max x 0) ^ 3) (3 * (max z 0) ^ 2) z := by
  rcases lt_trichotomy z 0 with hz | rfl | hz
  · have hev : (fun x : ℝ => (max x 0) ^ 3) =ᶠ[nhds z] (fun _ => (0 : ℝ)) := by
      filter_upwards [Iio_mem_nhds hz] with x hx
      have hx' : x < 0 := hx
      simp [max_eq_right (le_of_lt hx')]
    have h0 : HasDerivAt (fun _ : ℝ => (0 : ℝ)) 0 z := hasDerivAt_const z 0
    have h1 := h0.congr_of_eventuallyEq hev
    simpa [max_eq_right (le_of_lt hz)] using h1
  · rw [max_self, hasDerivAt_iff_isLittleO_nhds_zero]
    rw [Asymptotics.isLittleO_iff]
    intro c hc
    have hδ : (0 : ℝ) < min 1 c := lt_min zero_lt_one hc
    filter_upwards [Metric.ball_mem_nhds 0 hδ] with h hh
    rw [Metric.mem_ball, dist_zero_right, Real.norm_eq_abs] at hh
    have h1 : |h| < 1 := lt_of_lt_of_le hh (min_le_left _ _)
    have h2 : |h| < c := lt_of_lt_of_le hh (min_le_right _ _)
    simp only [zero_add, max_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
      mul_zero, sub_zero, smul_eq_mul, Real.norm_eq_abs]
    have hle : |max h 0| ≤ |h| := by
      rw [abs_of_nonneg (le_max_right _ _)]
      exact max_le (le_abs_self h) (abs_nonneg h)
    have hcu : |(max h 0) ^ 3| ≤ |h| ^ 3 := by
      rw [abs_pow]
      exact pow_le_pow_left₀ (abs_nonneg _) hle 3
    have hsq : |h| ^ 2 ≤ |h| := by nlinarith [abs_nonneg h]
    nlinarith [abs_nonneg h, pow_nonneg (abs_nonneg h) 2]
  · have hev : (fun x : ℝ => (max x 0) ^ 3) =ᶠ[nhds z] (fun x : ℝ => x ^ 3) := by
      filter_upwards [Ioi_mem_nhds hz] with x hx
      have hx' : 0 < x := hx
      simp [max_eq_left (le_of_lt hx')]
    have h1 : HasDerivAt (fun x : ℝ => x ^ 3) (3 * z ^ 2) z := by
      simpa using (hasDerivAt_pow 3 z)
    have h2 := h1.congr_of_eventuallyEq hev
    simpa [max_eq_left (le_of_lt hz)] using h2

-- ============================================================================
-- 3. 1D Parabolic Maximum Principle (Global L∞ Error Bound from PDE Residual)
-- ============================================================================

/-- Second-derivative test at an interior local maximum: if `f` has a local max
at `x₀` with `f''(x₀)` existing, then `f''(x₀) ≤ 0`. -/
private lemma second_deriv_nonpos_of_isLocalMax
    {f f' : ℝ → ℝ} {x₀ d₂ : ℝ}
    (hmax : IsLocalMax f x₀)
    (hf : ∀ᶠ x in nhds x₀, HasDerivAt f (f' x) x)
    (hf' : HasDerivAt f' d₂ x₀) :
    d₂ ≤ 0 := by
  by_contra hpos
  push Not at hpos
  have hf0 : f' x₀ = 0 := hmax.hasDerivAt_eq_zero hf.self_of_nhds
  have hslope := hf'.tendsto_slope_zero_right
  have hpos_ev : ∀ᶠ t in nhdsWithin (0 : ℝ) (Set.Ioi 0), (0 : ℝ) < t⁻¹ * (f' (x₀ + t) - f' x₀) :=
    hslope.eventually (Ioi_mem_nhds hpos)
  rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff] at hpos_ev
  obtain ⟨δ₁, hδ₁, h1⟩ := hpos_ev
  rw [Metric.eventually_nhds_iff] at hf
  obtain ⟨δ₂, hδ₂, h2⟩ := hf
  have hmax_ev : ∀ᶠ x in nhds x₀, f x ≤ f x₀ := hmax
  rw [Metric.eventually_nhds_iff] at hmax_ev
  obtain ⟨δ₃, hδ₃, h3⟩ := hmax_ev
  set δ := min (min δ₁ δ₂) δ₃ / 2 with hδ_def
  have hδ : 0 < δ := by positivity
  have hδ_lt1 : δ < δ₁ := by
    have : min (min δ₁ δ₂) δ₃ ≤ δ₁ := le_trans (min_le_left _ _) (min_le_left _ _)
    linarith
  have hδ_lt2 : δ < δ₂ := by
    have : min (min δ₁ δ₂) δ₃ ≤ δ₂ := le_trans (min_le_left _ _) (min_le_right _ _)
    linarith
  have hδ_lt3 : δ < δ₃ := by
    have : min (min δ₁ δ₂) δ₃ ≤ δ₃ := min_le_right _ _
    linarith
  have hcont : ContinuousOn f (Set.Icc x₀ (x₀ + δ)) := by
    intro y hy
    have hdist : dist y x₀ < δ₂ := by
      rw [Real.dist_eq, abs_of_nonneg (by linarith [hy.1])]
      linarith [hy.2]
    exact (h2 hdist).continuousAt.continuousWithinAt
  have hdiff : ∀ y ∈ Set.Ioo x₀ (x₀ + δ), HasDerivAt f (f' y) y := by
    intro y hy
    have hdist : dist y x₀ < δ₂ := by
      rw [Real.dist_eq, abs_of_nonneg (by linarith [hy.1])]
      linarith [hy.2]
    exact h2 hdist
  obtain ⟨c, hc, hcmvt⟩ := exists_hasDerivAt_eq_slope f f' (by linarith : x₀ < x₀ + δ) hcont hdiff
  have hc_pos : 0 < c - x₀ := by linarith [hc.1]
  have hc_ball : dist (c - x₀) 0 < δ₁ := by
    rw [Real.dist_eq, sub_zero, abs_of_pos hc_pos]
    linarith [hc.2]
  have hf'c_pos : 0 < f' c := by
    have hq := h1 hc_ball hc_pos
    rw [hf0, sub_zero, add_sub_cancel] at hq
    have : 0 < (c - x₀) * ((c - x₀)⁻¹ * f' c) := mul_pos hc_pos hq
    rwa [mul_inv_cancel_left₀ (ne_of_gt hc_pos)] at this
  have hf_gt : f x₀ < f (x₀ + δ) := by
    have hdiv : 0 < (f (x₀ + δ) - f x₀) / (x₀ + δ - x₀) := by rw [← hcmvt]; exact hf'c_pos
    have hden : 0 < x₀ + δ - x₀ := by linarith
    have := mul_pos hdiv hden
    rw [div_mul_cancel₀ _ (ne_of_gt hden)] at this
    linarith
  have hf_le : f (x₀ + δ) ≤ f x₀ := by
    apply h3
    rw [Real.dist_eq, add_sub_cancel_left, abs_of_pos hδ]
    exact hδ_lt3
  linarith

/-- Left-hand first-derivative test at a maximum on `[0, T]` with `t₀ ∈ (0, T]`:
if `g` attains its maximum on `[0, T]` at `t₀ > 0`, then `g'(t₀) ≥ 0`. -/
private lemma deriv_nonneg_of_isMaxOn_Icc_pos
    {g : ℝ → ℝ} {T t₀ d : ℝ}
    (ht₀ : t₀ ∈ Set.Ioc 0 T)
    (hmax : IsMaxOn g (Set.Icc 0 T) t₀)
    (hg : HasDerivAt g d t₀) :
    0 ≤ d := by
  by_contra hneg
  push Not at hneg
  have hslope := hg.tendsto_slope_zero_left
  have hneg_ev : ∀ᶠ h in nhdsWithin (0 : ℝ) (Set.Iio 0), h⁻¹ * (g (t₀ + h) - g t₀) < 0 :=
    hslope.eventually (Iio_mem_nhds hneg)
  rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff] at hneg_ev
  obtain ⟨δ, hδ, h1⟩ := hneg_ev
  set s := min δ t₀ / 2 with hs_def
  have hs : 0 < s := by
    have h := lt_min hδ ht₀.1
    linarith
  have hneg_s : -s < 0 := by linarith
  have hball : dist (-s) 0 < δ := by
    rw [Real.dist_eq, sub_zero, abs_neg, abs_of_pos hs]
    have : min δ t₀ ≤ δ := min_le_left _ _
    linarith
  have hq := h1 hball hneg_s
  have hmul : 0 < (-s) * ((-s)⁻¹ * (g (t₀ + -s) - g t₀)) := mul_pos_of_neg_of_neg hneg_s hq
  rw [mul_inv_cancel_left₀ (ne_of_lt hneg_s)] at hmul
  have hmem : t₀ + -s ∈ Set.Icc 0 T := by
    have : min δ t₀ ≤ t₀ := min_le_right _ _
    exact ⟨by linarith, by linarith [ht₀.2]⟩
  have hle : g (t₀ + -s) ≤ g t₀ := hmax hmem
  linarith

/-- One-sided parabolic comparison: if `e ≤ 0` on the parabolic boundary
(`t = 0`, `x = 0`, `x = 1`) and `e_t - α e_xx ≤ ε` on `(0, 1) × (0, T]` with `ε ≥ 0`,
then `e(x, t) ≤ ε * t` everywhere on `[0, 1] × [0, T]`. -/
private theorem parabolic_upper_bound
    {α T ε : ℝ} (hα : 0 < α) (hT : 0 < T) (hε : 0 ≤ ε)
    {e e_x e_xx e_t : ℝ → ℝ → ℝ}
    (hcont : ContinuousOn (fun p : ℝ × ℝ => e p.1 p.2) (Set.Icc 0 1 ×ˢ Set.Icc 0 T))
    (hic : ∀ x ∈ Set.Icc (0 : ℝ) 1, e x 0 ≤ 0)
    (hbc0 : ∀ t ∈ Set.Icc (0 : ℝ) T, e 0 t ≤ 0)
    (hbc1 : ∀ t ∈ Set.Icc (0 : ℝ) T, e 1 t ≤ 0)
    (hdx : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ t ∈ Set.Ioc (0 : ℝ) T, HasDerivAt (fun y => e y t) (e_x x t) x)
    (hdxx : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ t ∈ Set.Ioc (0 : ℝ) T, HasDerivAt (fun y => e_x y t) (e_xx x t) x)
    (hdt : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ t ∈ Set.Ioc (0 : ℝ) T, HasDerivAt (fun s => e x s) (e_t x t) t)
    (hpde : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ t ∈ Set.Ioc (0 : ℝ) T, e_t x t - α * e_xx x t ≤ ε) :
    ∀ x ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) T, e x t ≤ ε * t := by
  intro x hx t ht
  suffices hδ_all : ∀ δ : ℝ, 0 < δ → e x t ≤ (ε + δ) * t by
    by_contra hgt
    push Not at hgt
    by_cases ht0 : t = 0
    · subst ht0; linarith [hic x hx]
    · have htpos : 0 < t := lt_of_le_of_ne ht.1 (Ne.symm ht0)
      set δ := (e x t - ε * t) / (2 * t)
      have hδpos : 0 < δ := by positivity
      have hle := hδ_all δ hδpos
      have hcalc : (ε + δ) * t = ε * t + (e x t - ε * t) / 2 := by
        dsimp [δ]; field_simp
      linarith
  intro δ hδ
  let S : Set (ℝ × ℝ) := Set.Icc 0 1 ×ˢ Set.Icc 0 T
  let w : ℝ × ℝ → ℝ := fun p => e p.1 p.2 - (ε + δ) * p.2
  have hS_comp : IsCompact S := isCompact_Icc.prod isCompact_Icc
  have hS_ne : S.Nonempty := ⟨(0, 0), ⟨le_rfl, zero_le_one⟩, ⟨le_rfl, le_of_lt hT⟩⟩
  have hw_cont : ContinuousOn w S :=
    hcont.sub ((continuous_const.mul continuous_snd).continuousOn)
  obtain ⟨⟨x₀, t₀⟩, hmem, hmax⟩ := hS_comp.exists_isMaxOn hS_ne hw_cont
  have hw_le_zero : w (x₀, t₀) ≤ 0 := by
    by_cases ht0 : t₀ = 0
    · simp only [w, ht0, mul_zero, sub_zero]
      exact hic x₀ hmem.1
    · by_cases hx0 : x₀ = 0
      · simp only [w, hx0]
        have := hbc0 t₀ hmem.2
        have hnonneg : 0 ≤ (ε + δ) * t₀ := mul_nonneg (by linarith) hmem.2.1
        linarith
      · by_cases hx1 : x₀ = 1
        · simp only [w, hx1]
          have := hbc1 t₀ hmem.2
          have hnonneg : 0 ≤ (ε + δ) * t₀ := mul_nonneg (by linarith) hmem.2.1
          linarith
        · exfalso
          have hx₀_oo : x₀ ∈ Set.Ioo (0 : ℝ) 1 :=
            ⟨lt_of_le_of_ne hmem.1.1 (Ne.symm hx0), lt_of_le_of_ne hmem.1.2 hx1⟩
          have ht₀_oc : t₀ ∈ Set.Ioc (0 : ℝ) T :=
            ⟨lt_of_le_of_ne hmem.2.1 (Ne.symm ht0), hmem.2.2⟩
          have hlocal_x : IsLocalMax (fun y => w (y, t₀)) x₀ := by
            filter_upwards [Ioo_mem_nhds hx₀_oo.1 hx₀_oo.2] with y hy
            exact hmax ⟨⟨le_of_lt hy.1, le_of_lt hy.2⟩, hmem.2⟩
          have hwx_deriv : ∀ᶠ y in nhds x₀, HasDerivAt (fun z => w (z, t₀)) (e_x y t₀) y := by
            filter_upwards [Ioo_mem_nhds hx₀_oo.1 hx₀_oo.2] with y hy
            simpa [w] using (hdx y hy t₀ ht₀_oc).sub_const ((ε + δ) * t₀)
          have hexx_nonpos : e_xx x₀ t₀ ≤ 0 :=
            second_deriv_nonpos_of_isLocalMax hlocal_x hwx_deriv (hdxx x₀ hx₀_oo t₀ ht₀_oc)
          have hmax_t : IsMaxOn (fun s => w (x₀, s)) (Set.Icc 0 T) t₀ := by
            intro s hs
            exact hmax ⟨hmem.1, hs⟩
          have hwt_deriv : HasDerivAt (fun s => w (x₀, s)) (e_t x₀ t₀ - (ε + δ)) t₀ := by
            have h1 := hdt x₀ hx₀_oo t₀ ht₀_oc
            have h2 : HasDerivAt (fun s : ℝ => (ε + δ) * s) (ε + δ) t₀ := by
              simpa using (hasDerivAt_id t₀).const_mul (ε + δ)
            exact h1.sub h2
          have hwt_nonneg : 0 ≤ e_t x₀ t₀ - (ε + δ) :=
            deriv_nonneg_of_isMaxOn_Icc_pos ht₀_oc hmax_t hwt_deriv
          have hp := hpde x₀ hx₀_oo t₀ ht₀_oc
          nlinarith
  have hle : w (x, t) ≤ w (x₀, t₀) := hmax ⟨hx, ht⟩
  simp only [w] at hle
  linarith

/-- **1D Parabolic Maximum Principle (Two-Sided Global L∞ Error Bound).**
If `u` (e.g., a trained PINN) and `v` (any true C^{2,1} solution of the heat equation)
agree on the initial slice `t = 0` and Dirichlet boundaries `x = 0, 1`, and the
residual difference satisfies `|u_t - α u_xx| ≤ ε` everywhere on `(0, 1) × (0, T]`,
then `∀ x ∈ [0, 1], ∀ t ∈ [0, T], |u(x, t) - v(x, t)| ≤ ε * t`. -/
theorem parabolic_error_bound
    {α T ε : ℝ} (hα : 0 < α) (hT : 0 < T) (hε : 0 ≤ ε)
    {u u_x u_xx u_t v v_x v_xx v_t : ℝ → ℝ → ℝ}
    (hu_cont : ContinuousOn (fun p : ℝ × ℝ => u p.1 p.2) (Set.Icc 0 1 ×ˢ Set.Icc 0 T))
    (hv_cont : ContinuousOn (fun p : ℝ × ℝ => v p.1 p.2) (Set.Icc 0 1 ×ˢ Set.Icc 0 T))
    (hic : ∀ x ∈ Set.Icc (0 : ℝ) 1, u x 0 = v x 0)
    (hbc0 : ∀ t ∈ Set.Icc (0 : ℝ) T, u 0 t = v 0 t)
    (hbc1 : ∀ t ∈ Set.Icc (0 : ℝ) T, u 1 t = v 1 t)
    (hudx : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ t ∈ Set.Ioc (0 : ℝ) T, HasDerivAt (fun y => u y t) (u_x x t) x)
    (hudxx : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ t ∈ Set.Ioc (0 : ℝ) T, HasDerivAt (fun y => u_x y t) (u_xx x t) x)
    (hudt : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ t ∈ Set.Ioc (0 : ℝ) T, HasDerivAt (fun s => u x s) (u_t x t) t)
    (hvdx : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ t ∈ Set.Ioc (0 : ℝ) T, HasDerivAt (fun y => v y t) (v_x x t) x)
    (hvdxx : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ t ∈ Set.Ioc (0 : ℝ) T, HasDerivAt (fun y => v_x y t) (v_xx x t) x)
    (hvdt : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ t ∈ Set.Ioc (0 : ℝ) T, HasDerivAt (fun s => v x s) (v_t x t) t)
    (hu_res : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ t ∈ Set.Ioc (0 : ℝ) T, |u_t x t - α * u_xx x t| ≤ ε)
    (hv_pde : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ t ∈ Set.Ioc (0 : ℝ) T, v_t x t - α * v_xx x t = 0) :
    ∀ x ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) T, |u x t - v x t| ≤ ε * t := by
  intro x hx t ht
  have hup : u x t - v x t ≤ ε * t :=
    parabolic_upper_bound hα hT hε
      (e := fun a b => u a b - v a b)
      (e_x := fun a b => u_x a b - v_x a b)
      (e_xx := fun a b => u_xx a b - v_xx a b)
      (e_t := fun a b => u_t a b - v_t a b)
      (hu_cont.sub hv_cont)
      (fun a ha => by linarith [hic a ha])
      (fun b hb => by linarith [hbc0 b hb])
      (fun b hb => by linarith [hbc1 b hb])
      (fun a ha b hb => (hudx a ha b hb).sub (hvdx a ha b hb))
      (fun a ha b hb => (hudxx a ha b hb).sub (hvdxx a ha b hb))
      (fun a ha b hb => (hudt a ha b hb).sub (hvdt a ha b hb))
      (fun a ha b hb => by
        have hr := (abs_le.mp (hu_res a ha b hb)).2
        have hv := hv_pde a ha b hb
        linarith)
      x hx t ht
  have hlo : v x t - u x t ≤ ε * t :=
    parabolic_upper_bound hα hT hε
      (e := fun a b => v a b - u a b)
      (e_x := fun a b => v_x a b - u_x a b)
      (e_xx := fun a b => v_xx a b - u_xx a b)
      (e_t := fun a b => v_t a b - u_t a b)
      (hv_cont.sub hu_cont)
      (fun a ha => by linarith [hic a ha])
      (fun b hb => by linarith [hbc0 b hb])
      (fun b hb => by linarith [hbc1 b hb])
      (fun a ha b hb => (hvdx a ha b hb).sub (hudx a ha b hb))
      (fun a ha b hb => (hvdxx a ha b hb).sub (hudxx a ha b hb))
      (fun a ha b hb => (hvdt a ha b hb).sub (hudt a ha b hb))
      (fun a ha b hb => by
        have hr := (abs_le.mp (hu_res a ha b hb)).1
        have hv := hv_pde a ha b hb
        linarith)
      x hx t ht
  exact abs_le.mpr ⟨by linarith, hup⟩

-- ============================================================================
-- 4. Trained ReLU³ Heat-Equation PINN & Verified 2D Interval Certificate
-- ============================================================================

/-- Exact dyadic-rational weights (`k / 1024`) of the JAX-trained 2→6→1 ReLU³ PINN.
4 of the 6 neurons switch active/inactive across `[0, 1] × [0, 1/2]`. -/
def pinnNeurons : List (ℚ × ℚ × ℚ × ℚ) :=
  [ (  924 / 1024, -2385 / 1024,  204 / 1024,   988 / 1024)
  , ( -336 / 1024,   878 / 1024,  119 / 1024,   -88 / 1024)
  , (  262 / 1024,    72 / 1024, 1339 / 1024,   438 / 1024)
  , (   39 / 1024,  -299 / 1024, 1313 / 1024, -1130 / 1024)
  , (  770 / 1024, -2411 / 1024,  294 / 1024, -1276 / 1024)
  , ( -652 / 1024,  1101 / 1024, -549 / 1024,  -151 / 1024)
  ]

def pinnB2 : ℚ := -2561 / 1024

/-- Corner-compatible initial temperature profile `u₀(x) = (16/5)(x - 2x³ + x⁴)`. -/
noncomputable def heatU0 (x : ℝ) : ℝ := (16 / 5 : ℝ) * (x - 2 * x ^ 3 + x ^ 4)

/-- Real-valued ReLU³ MLP core `N_θ(s, t)` where `s = (2x - 1)²`. -/
noncomputable def pinnCore (s t : ℝ) : ℝ :=
  (pinnB2 : ℝ) +
    (pinnNeurons.map fun p =>
      (p.2.2.2 : ℝ) * (max ((p.1 : ℝ) * s + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) ^ 3).sum

/-- Exact `∂_t N_θ(s, t)`. -/
noncomputable def pinnCoreDt (s t : ℝ) : ℝ :=
  (pinnNeurons.map fun p =>
    3 * (p.2.2.2 : ℝ) * (p.2.1 : ℝ) *
      (max ((p.1 : ℝ) * s + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) ^ 2).sum

/-- Exact `∂_s N_θ(s, t)`. -/
noncomputable def pinnCoreDs (s t : ℝ) : ℝ :=
  (pinnNeurons.map fun p =>
    3 * (p.2.2.2 : ℝ) * (p.1 : ℝ) *
      (max ((p.1 : ℝ) * s + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) ^ 2).sum

/-- Exact `∂_ss N_θ(s, t)`. -/
noncomputable def pinnCoreDss (s t : ℝ) : ℝ :=
  (pinnNeurons.map fun p =>
    6 * (p.2.2.2 : ℝ) * (p.1 : ℝ) * (p.1 : ℝ) *
      max ((p.1 : ℝ) * s + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0).sum

/-- The trained boundary/initial-hardened 1D heat-equation PINN `u_θ(x, t)`. -/
noncomputable def heatPinn (x t : ℝ) : ℝ :=
  heatU0 x + t * x * (1 - x) * pinnCore ((2 * x - 1) ^ 2) t

/-- Exact spatial first derivative `∂_x u_θ(x, t)`. -/
noncomputable def heatPinnDx (x t : ℝ) : ℝ :=
  (16 / 5 : ℝ) * (1 - 6 * x ^ 2 + 4 * x ^ 3)
  + t * ((1 - 2 * x) * pinnCore ((2 * x - 1) ^ 2) t
    + x * (1 - x) * (4 * (2 * x - 1) * pinnCoreDs ((2 * x - 1) ^ 2) t))

/-- Exact spatial second derivative `∂_xx u_θ(x, t)`. -/
noncomputable def heatPinnDxx (x t : ℝ) : ℝ :=
  -(192 / 5 : ℝ) * (x * (1 - x))
  + t * (-2 * pinnCore ((2 * x - 1) ^ 2) t
    + 2 * (1 - 2 * x) * (4 * (2 * x - 1) * pinnCoreDs ((2 * x - 1) ^ 2) t)
    + x * (1 - x) * (8 * pinnCoreDs ((2 * x - 1) ^ 2) t
      + 16 * (2 * x - 1) ^ 2 * pinnCoreDss ((2 * x - 1) ^ 2) t))

/-- Exact time derivative `∂_t u_θ(x, t)`. -/
noncomputable def heatPinnDt (x t : ℝ) : ℝ :=
  x * (1 - x) * (pinnCore ((2 * x - 1) ^ 2) t + t * pinnCoreDt ((2 * x - 1) ^ 2) t)

/-- Exact heat-equation PDE residual `∂_t u_θ - (1/10) ∂_xx u_θ`. -/
noncomputable def heatPinnResidual (x t : ℝ) : ℝ :=
  heatPinnDt x t - (1 / 10 : ℝ) * heatPinnDxx x t

-- Exact structural physics laws (hold unconditionally on all ℝ):

theorem heatPinn_ic (x : ℝ) : heatPinn x 0 = heatU0 x := by
  simp [heatPinn]

theorem heatPinn_bc_left (t : ℝ) : heatPinn 0 t = 0 := by
  simp [heatPinn, heatU0]

theorem heatPinn_bc_right (t : ℝ) : heatPinn 1 t = 0 := by
  simp [heatPinn, heatU0]; ring

theorem heatPinn_symm (x t : ℝ) : heatPinn (1 - x) t = heatPinn x t := by
  unfold heatPinn heatU0
  have hs : (2 * (1 - x) - 1) ^ 2 = (2 * x - 1) ^ 2 := by ring
  rw [hs]
  ring

theorem heatPinnResidual_symm (x t : ℝ) : heatPinnResidual (1 - x) t = heatPinnResidual x t := by
  unfold heatPinnResidual heatPinnDt heatPinnDxx
  have hs : (2 * (1 - x) - 1) ^ 2 = (2 * x - 1) ^ 2 := by ring
  rw [hs]
  ring

-- Exact derivative soundness for the ReLU³ PINN:

private lemma list_mul_sum {α : Type*} (c : ℝ) (l : List α) (f : α → ℝ) :
    c * (l.map f).sum = (l.map fun a => c * f a).sum := by
  induction l with
  | nil => simp
  | cons a tl ih => simp [mul_add, ih]

private lemma hasDerivAt_list_sum {α : Type*} (l : List α) (f f' : α → ℝ → ℝ) (z : ℝ)
    (h : ∀ a ∈ l, HasDerivAt (f a) (f' a z) z) :
    HasDerivAt (fun x => (l.map fun a => f a x).sum) ((l.map fun a => f' a z).sum) z := by
  induction l with
  | nil => simpa using hasDerivAt_const z (0 : ℝ)
  | cons a tl ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (h a (by simp)).add (ih fun b hb => h b (by simp [hb]))

theorem heatPinn_hasDerivAt_t (x t : ℝ) :
    HasDerivAt (fun s => heatPinn x s) (heatPinnDt x t) t := by
  have hcore : HasDerivAt (fun s => pinnCore ((2 * x - 1) ^ 2) s)
      (pinnCoreDt ((2 * x - 1) ^ 2) t) t := by
    unfold pinnCore pinnCoreDt
    have hsum := hasDerivAt_list_sum pinnNeurons
      (fun p s => (p.2.2.2 : ℝ) * (max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * s + (p.2.2.1 : ℝ)) 0) ^ 3)
      (fun p s => 3 * (p.2.2.2 : ℝ) * (p.2.1 : ℝ) * (max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * s + (p.2.2.1 : ℝ)) 0) ^ 2)
      t (fun p _ => by
        have hlin : HasDerivAt (fun s : ℝ => (p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * s + (p.2.2.1 : ℝ)) (p.2.1 : ℝ) t := by
          have := ((hasDerivAt_id t).const_mul (p.2.1 : ℝ)).const_add ((p.1 : ℝ) * (2 * x - 1) ^ 2)
          simpa using this.add_const (p.2.2.1 : ℝ)
        have hcomp : HasDerivAt
            (fun s : ℝ => (max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * s + (p.2.2.1 : ℝ)) 0) ^ 3)
            (3 * (max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) ^ 2 * (p.2.1 : ℝ)) t :=
          (hasDerivAt_relu3 _).comp t hlin
        have hmul := hcomp.const_mul (p.2.2.2 : ℝ)
        have heq : (p.2.2.2 : ℝ) * (3 * (max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) ^ 2 * (p.2.1 : ℝ)) =
            3 * (p.2.2.2 : ℝ) * (p.2.1 : ℝ) * (max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) ^ 2 := by ring
        rwa [heq] at hmul)
    simpa using hsum.const_add (pinnB2 : ℝ)
  unfold heatPinn heatPinnDt
  have hprod : HasDerivAt (fun s => s * pinnCore ((2 * x - 1) ^ 2) s)
      (1 * pinnCore ((2 * x - 1) ^ 2) t + t * pinnCoreDt ((2 * x - 1) ^ 2) t) t :=
    (hasDerivAt_id t).mul hcore
  have hscaled := (hprod.const_mul (x * (1 - x))).const_add (heatU0 x)
  have hf : (fun s => heatU0 x + x * (1 - x) * (s * pinnCore ((2 * x - 1) ^ 2) s)) =
      (fun s => heatU0 x + s * x * (1 - x) * pinnCore ((2 * x - 1) ^ 2) s) := by
    ext s; ring
  have hd : x * (1 - x) * (1 * pinnCore ((2 * x - 1) ^ 2) t + t * pinnCoreDt ((2 * x - 1) ^ 2) t) =
      x * (1 - x) * (pinnCore ((2 * x - 1) ^ 2) t + t * pinnCoreDt ((2 * x - 1) ^ 2) t) := by ring
  rw [hf, hd] at hscaled
  exact hscaled

private lemma hasDerivAt_s_of_x (x : ℝ) :
    HasDerivAt (fun y : ℝ => (2 * y - 1) ^ 2) (4 * (2 * x - 1)) x := by
  have h1 : HasDerivAt (fun y : ℝ => 2 * y - 1) 2 x := by
    have := ((hasDerivAt_id' x).const_mul (2 : ℝ)).sub_const (1 : ℝ)
    convert this using 1; norm_num
  have h2 := h1.pow 2
  convert h2 using 1; norm_num; ring

private lemma hasDerivAt_pinnCore_x (x t : ℝ) :
    HasDerivAt (fun y => pinnCore ((2 * y - 1) ^ 2) t)
      (4 * (2 * x - 1) * pinnCoreDs ((2 * x - 1) ^ 2) t) x := by
  have hs_deriv := hasDerivAt_s_of_x x
  unfold pinnCore pinnCoreDs
  have hsum := hasDerivAt_list_sum pinnNeurons
    (fun p y => (p.2.2.2 : ℝ) * (max ((p.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) ^ 3)
    (fun p y => 4 * (2 * y - 1) * (3 * (p.2.2.2 : ℝ) * (p.1 : ℝ) *
      (max ((p.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) ^ 2))
    x (fun p _ => by
      have hlin : HasDerivAt (fun y : ℝ => (p.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ))
          ((p.1 : ℝ) * (4 * (2 * x - 1))) x :=
        ((hs_deriv.const_mul (p.1 : ℝ)).add_const _).add_const _
      have hcomp : HasDerivAt
          (fun y : ℝ => (max ((p.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) ^ 3)
          (3 * (max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) ^ 2 *
            ((p.1 : ℝ) * (4 * (2 * x - 1)))) x :=
        (hasDerivAt_relu3 _).comp x hlin
      have hmul := hcomp.const_mul (p.2.2.2 : ℝ)
      have heq : (p.2.2.2 : ℝ) * (3 * (max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) ^ 2 *
          ((p.1 : ℝ) * (4 * (2 * x - 1)))) =
          4 * (2 * x - 1) * (3 * (p.2.2.2 : ℝ) * (p.1 : ℝ) *
            (max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) ^ 2) := by ring
      rwa [heq] at hmul)
  have hsum' := hsum.const_add (pinnB2 : ℝ)
  rw [← list_mul_sum] at hsum'
  exact hsum'

theorem heatPinn_hasDerivAt_x (x t : ℝ) :
    HasDerivAt (fun y => heatPinn y t) (heatPinnDx x t) x := by
  have hcore := hasDerivAt_pinnCore_x x t
  have hu0 : HasDerivAt heatU0 ((16 / 5 : ℝ) * (1 - 6 * x ^ 2 + 4 * x ^ 3)) x := by
    unfold heatU0
    have h1 := hasDerivAt_id x
    have h3 := (hasDerivAt_pow 3 x).const_mul (2 : ℝ)
    have h4 := hasDerivAt_pow 4 x
    have hall := (((h1.sub h3).add h4).const_mul (16 / 5 : ℝ))
    have heq : (16 / 5 : ℝ) * (1 - 2 * (((3 : ℕ) : ℝ) * x ^ (3 - 1)) + ((4 : ℕ) : ℝ) * x ^ (4 - 1)) =
        (16 / 5 : ℝ) * (1 - 6 * x ^ 2 + 4 * x ^ 3) := by norm_num; ring
    rwa [heq] at hall
  have hp : HasDerivAt (fun y : ℝ => y * (1 - y)) (1 - 2 * x) x := by
    have h1 : HasDerivAt (fun y : ℝ => y) 1 x := hasDerivAt_id' x
    have h2 : HasDerivAt (fun y : ℝ => 1 - y) (-1) x := by
      have := (hasDerivAt_const x (1 : ℝ)).sub (hasDerivAt_id' x)
      convert this using 1; norm_num
    have hm := h1.mul h2
    convert hm using 1; ring
  unfold heatPinn heatPinnDx
  have hprod := hu0.add ((hp.mul hcore).const_mul t)
  convert hprod using 1
  ext y; simp only [Pi.add_apply, Pi.mul_apply]; ring

theorem heatPinn_hasDerivAt_xx (x t : ℝ) :
    HasDerivAt (fun y => heatPinnDx y t) (heatPinnDxx x t) x := by
  have hs_deriv := hasDerivAt_s_of_x x
  have hcore := hasDerivAt_pinnCore_x x t
  have hds : HasDerivAt (fun y => pinnCoreDs ((2 * y - 1) ^ 2) t)
      (4 * (2 * x - 1) * pinnCoreDss ((2 * x - 1) ^ 2) t) x := by
    unfold pinnCoreDs pinnCoreDss
    have hsum := hasDerivAt_list_sum pinnNeurons
      (fun p y => 3 * (p.2.2.2 : ℝ) * (p.1 : ℝ) *
        (max ((p.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) ^ 2)
      (fun p y => 4 * (2 * y - 1) * (6 * (p.2.2.2 : ℝ) * (p.1 : ℝ) * (p.1 : ℝ) *
        max ((p.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0))
      x (fun p _ => by
        have hlin : HasDerivAt (fun y : ℝ => (p.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ))
            ((p.1 : ℝ) * (4 * (2 * x - 1))) x :=
          ((hs_deriv.const_mul (p.1 : ℝ)).add_const _).add_const _
        have hcomp : HasDerivAt
            (fun y : ℝ => (max ((p.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) ^ 2)
            (2 * max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0 *
              ((p.1 : ℝ) * (4 * (2 * x - 1)))) x :=
          (hasDerivAt_relu2 _).comp x hlin
        have hmul := hcomp.const_mul (3 * (p.2.2.2 : ℝ) * (p.1 : ℝ))
        have heq : 3 * (p.2.2.2 : ℝ) * (p.1 : ℝ) *
            (2 * max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0 *
              ((p.1 : ℝ) * (4 * (2 * x - 1)))) =
            4 * (2 * x - 1) * (6 * (p.2.2.2 : ℝ) * (p.1 : ℝ) * (p.1 : ℝ) *
              max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) := by ring
        rwa [heq] at hmul)
    rw [← list_mul_sum] at hsum
    exact hsum
  have hu0' : HasDerivAt (fun y : ℝ => (16 / 5 : ℝ) * (1 - 6 * y ^ 2 + 4 * y ^ 3))
      (-(192 / 5 : ℝ) * (x * (1 - x))) x := by
    have h2 := (hasDerivAt_pow 2 x).const_mul (6 : ℝ)
    have h3 := (hasDerivAt_pow 3 x).const_mul (4 : ℝ)
    have hall := ((((hasDerivAt_const x (1 : ℝ)).sub h2).add h3).const_mul (16 / 5 : ℝ))
    have heq : (16 / 5 : ℝ) * (0 - 6 * (((2 : ℕ) : ℝ) * x ^ (2 - 1)) + 4 * (((3 : ℕ) : ℝ) * x ^ (3 - 1))) =
        -(192 / 5 : ℝ) * (x * (1 - x)) := by norm_num; ring
    rwa [heq] at hall
  have hdp : HasDerivAt (fun y : ℝ => 1 - 2 * y) (-2) x := by
    have := (hasDerivAt_const x (1 : ℝ)).sub ((hasDerivAt_id' x).const_mul (2 : ℝ))
    convert this using 1; norm_num
  have hp : HasDerivAt (fun y : ℝ => y * (1 - y)) (1 - 2 * x) x := by
    have h1 : HasDerivAt (fun y : ℝ => y) 1 x := hasDerivAt_id' x
    have h2 : HasDerivAt (fun y : ℝ => 1 - y) (-1) x := by
      have := (hasDerivAt_const x (1 : ℝ)).sub (hasDerivAt_id' x)
      convert this using 1; norm_num
    have hm := h1.mul h2
    convert hm using 1; ring
  have h4y : HasDerivAt (fun y : ℝ => 4 * (2 * y - 1)) 8 x := by
    have h1 : HasDerivAt (fun y : ℝ => 2 * y - 1) 2 x := by
      simpa using ((hasDerivAt_id x).const_mul (2 : ℝ)).sub_const (1 : ℝ)
    have hm := h1.const_mul (4 : ℝ)
    have heq : (4 : ℝ) * 2 = 8 := by norm_num
    rwa [heq] at hm
  have hterm1 := hdp.mul hcore
  have hterm2 := hp.mul (h4y.mul hds)
  unfold heatPinnDx heatPinnDxx
  have hall := hu0'.add ((hterm1.add hterm2).const_mul t)
  simp only [Pi.add_apply, Pi.mul_apply] at hall
  have hd :
      -(192 / 5 : ℝ) * (x * (1 - x)) +
        t * (-2 * pinnCore ((2 * x - 1) ^ 2) t + (1 - 2 * x) * (4 * (2 * x - 1) * pinnCoreDs ((2 * x - 1) ^ 2) t) +
          ((1 - 2 * x) * (4 * (2 * x - 1) * pinnCoreDs ((2 * x - 1) ^ 2) t) +
            x * (1 - x) * (8 * pinnCoreDs ((2 * x - 1) ^ 2) t + 4 * (2 * x - 1) * (4 * (2 * x - 1) * pinnCoreDss ((2 * x - 1) ^ 2) t)))) =
      -(192 / 5 : ℝ) * (x * (1 - x)) +
        t * (-2 * pinnCore ((2 * x - 1) ^ 2) t +
          2 * (1 - 2 * x) * (4 * (2 * x - 1) * pinnCoreDs ((2 * x - 1) ^ 2) t) +
          x * (1 - x) * (8 * pinnCoreDs ((2 * x - 1) ^ 2) t + 16 * (2 * x - 1) ^ 2 * pinnCoreDss ((2 * x - 1) ^ 2) t)) := by ring
  rw [hd] at hall
  exact hall

theorem heatPinn_continuous : Continuous (fun p : ℝ × ℝ => heatPinn p.1 p.2) := by
  unfold heatPinn heatU0 pinnCore
  have hlist : Continuous (fun p : ℝ × ℝ =>
      (pinnNeurons.map fun n =>
        (n.2.2.2 : ℝ) * (max ((n.1 : ℝ) * (2 * p.1 - 1) ^ 2 + (n.2.1 : ℝ) * p.2 + (n.2.2.1 : ℝ)) 0) ^ 3).sum) := by
    apply continuous_list_sum
    intro n _
    fun_prop
  fun_prop

-- ============================================================================
-- 5. Verified Rational Interval Evaluators & Global Certificates
-- ============================================================================

/-- Interval evaluator for `(N, N_t, N_s, N_ss)` on a box `(s_iv, t_iv)`. -/
def evalCoreIv (s_iv t_iv : Iv) : Iv × Iv × Iv × Iv :=
  pinnNeurons.foldl
    (fun acc p =>
      let z := ((Iv.scale p.1 s_iv).add (Iv.scale p.2.1 t_iv)).add (Iv.const p.2.2.1)
      let N' := acc.1.add (Iv.scale p.2.2.2 z.relu3)
      let Nt' := acc.2.1.add (Iv.scale (3 * p.2.2.2 * p.2.1) z.relu2)
      let Ns' := acc.2.2.1.add (Iv.scale (3 * p.2.2.2 * p.1) z.relu2)
      let Nss' := acc.2.2.2.add (Iv.scale (6 * p.2.2.2 * p.1 * p.1) z.relu1)
      (N', Nt', Ns', Nss'))
    (Iv.const pinnB2, Iv.const 0, Iv.const 0, Iv.const 0)

private lemma evalCoreIv_foldl_sound (l : List (ℚ × ℚ × ℚ × ℚ)) (s t : ℝ) (s_iv t_iv : Iv)
    (hs : s_iv.mem s) (ht : t_iv.mem t)
    (acc : Iv × Iv × Iv × Iv) (a1 a2 a3 a4 : ℝ)
    (ha1 : acc.1.mem a1) (ha2 : acc.2.1.mem a2) (ha3 : acc.2.2.1.mem a3) (ha4 : acc.2.2.2.mem a4) :
    let res := l.foldl
      (fun acc p =>
        let z := ((Iv.scale p.1 s_iv).add (Iv.scale p.2.1 t_iv)).add (Iv.const p.2.2.1)
        let N' := acc.1.add (Iv.scale p.2.2.2 z.relu3)
        let Nt' := acc.2.1.add (Iv.scale (3 * p.2.2.2 * p.2.1) z.relu2)
        let Ns' := acc.2.2.1.add (Iv.scale (3 * p.2.2.2 * p.1) z.relu2)
        let Nss' := acc.2.2.2.add (Iv.scale (6 * p.2.2.2 * p.1 * p.1) z.relu1)
        (N', Nt', Ns', Nss'))
      acc
    res.1.mem (a1 + (l.map fun p => (p.2.2.2 : ℝ) * (max ((p.1 : ℝ) * s + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) ^ 3).sum) ∧
    res.2.1.mem (a2 + (l.map fun p => 3 * (p.2.2.2 : ℝ) * (p.2.1 : ℝ) * (max ((p.1 : ℝ) * s + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) ^ 2).sum) ∧
    res.2.2.1.mem (a3 + (l.map fun p => 3 * (p.2.2.2 : ℝ) * (p.1 : ℝ) * (max ((p.1 : ℝ) * s + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) ^ 2).sum) ∧
    res.2.2.2.mem (a4 + (l.map fun p => 6 * (p.2.2.2 : ℝ) * (p.1 : ℝ) * (p.1 : ℝ) * max ((p.1 : ℝ) * s + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0).sum) := by
  induction l generalizing acc a1 a2 a3 a4 with
  | nil => simp [ha1, ha2, ha3, ha4]
  | cons p tl ih =>
    simp only [List.foldl_cons, List.map_cons, List.sum_cons]
    let z := ((Iv.scale p.1 s_iv).add (Iv.scale p.2.1 t_iv)).add (Iv.const p.2.2.1)
    have hz : z.mem ((p.1 : ℝ) * s + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) :=
      Iv.mem_add (Iv.mem_add (Iv.mem_scale p.1 hs) (Iv.mem_scale p.2.1 ht)) (Iv.mem_const p.2.2.1)
    have h1 := Iv.mem_add ha1 (Iv.mem_scale p.2.2.2 (Iv.mem_relu3 hz))
    have h2 : (acc.2.1.add (Iv.scale (3 * p.2.2.2 * p.2.1) z.relu2)).mem
        (a2 + 3 * (p.2.2.2 : ℝ) * (p.2.1 : ℝ) * (max ((p.1 : ℝ) * s + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) ^ 2) := by
      simpa [Rat.cast_mul, Rat.cast_ofNat] using Iv.mem_add ha2 (Iv.mem_scale (3 * p.2.2.2 * p.2.1) (Iv.mem_relu2 hz))
    have h3 : (acc.2.2.1.add (Iv.scale (3 * p.2.2.2 * p.1) z.relu2)).mem
        (a3 + 3 * (p.2.2.2 : ℝ) * (p.1 : ℝ) * (max ((p.1 : ℝ) * s + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) ^ 2) := by
      simpa [Rat.cast_mul, Rat.cast_ofNat] using Iv.mem_add ha3 (Iv.mem_scale (3 * p.2.2.2 * p.1) (Iv.mem_relu2 hz))
    have h4 : (acc.2.2.2.add (Iv.scale (6 * p.2.2.2 * p.1 * p.1) z.relu1)).mem
        (a4 + 6 * (p.2.2.2 : ℝ) * (p.1 : ℝ) * (p.1 : ℝ) * max ((p.1 : ℝ) * s + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) := by
      simpa [Rat.cast_mul, Rat.cast_ofNat] using Iv.mem_add ha4 (Iv.mem_scale (6 * p.2.2.2 * p.1 * p.1) (Iv.mem_relu1 hz))
    let acc' : Iv × Iv × Iv × Iv :=
      ( acc.1.add (Iv.scale p.2.2.2 z.relu3)
      , acc.2.1.add (Iv.scale (3 * p.2.2.2 * p.2.1) z.relu2)
      , acc.2.2.1.add (Iv.scale (3 * p.2.2.2 * p.1) z.relu2)
      , acc.2.2.2.add (Iv.scale (6 * p.2.2.2 * p.1 * p.1) z.relu1) )
    have hrec := ih acc'
      (a1 + (p.2.2.2 : ℝ) * (max ((p.1 : ℝ) * s + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) ^ 3)
      (a2 + 3 * (p.2.2.2 : ℝ) * (p.2.1 : ℝ) * (max ((p.1 : ℝ) * s + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) ^ 2)
      (a3 + 3 * (p.2.2.2 : ℝ) * (p.1 : ℝ) * (max ((p.1 : ℝ) * s + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0) ^ 2)
      (a4 + 6 * (p.2.2.2 : ℝ) * (p.1 : ℝ) * (p.1 : ℝ) * max ((p.1 : ℝ) * s + (p.2.1 : ℝ) * t + (p.2.2.1 : ℝ)) 0)
      h1 h2 h3 h4
    simpa [acc', z, add_assoc] using hrec

theorem evalCoreIv_sound (s t : ℝ) (s_iv t_iv : Iv) (hs : s_iv.mem s) (ht : t_iv.mem t) :
    let res := evalCoreIv s_iv t_iv
    res.1.mem (pinnCore s t) ∧
    res.2.1.mem (pinnCoreDt s t) ∧
    res.2.2.1.mem (pinnCoreDs s t) ∧
    res.2.2.2.mem (pinnCoreDss s t) := by
  have h := evalCoreIv_foldl_sound pinnNeurons s t s_iv t_iv hs ht
    (Iv.const pinnB2, Iv.const 0, Iv.const 0, Iv.const 0)
    (pinnB2 : ℝ) 0 0 0
    (Iv.mem_const pinnB2) (by simpa using Iv.mem_const 0)
    (by simpa using Iv.mem_const 0) (by simpa using Iv.mem_const 0)
  simpa [evalCoreIv, pinnCore, pinnCoreDt, pinnCoreDs, pinnCoreDss] using h

/-- 1×1 single-cell certificate: `N_θ(s, t) ∈ [-6, -1]` everywhere on `[0, 1] × [0, 1/2]`. -/
private lemma coreBox_bounds :
    (-6 : ℚ) ≤ (evalCoreIv ⟨0, 1⟩ ⟨0, 1 / 2⟩).1.lo ∧
    (evalCoreIv ⟨0, 1⟩ ⟨0, 1 / 2⟩).1.hi ≤ (-1 : ℚ) := by
  constructor <;> norm_num [evalCoreIv, pinnNeurons, pinnB2, Iv.const, Iv.add, Iv.scale, Iv.relu1, Iv.relu2, Iv.relu3]

theorem pinnCore_bounds {s t : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1) (ht0 : 0 ≤ t) (ht1 : t ≤ 1 / 2) :
    (-6 : ℝ) ≤ pinnCore s t ∧ pinnCore s t ≤ (-1 : ℝ) := by
  have hmem := (evalCoreIv_sound s t ⟨0, 1⟩ ⟨0, 1 / 2⟩
    ⟨by simpa using hs0, by simpa using hs1⟩
    ⟨by simpa using ht0, by simpa using ht1⟩).1
  have hck := coreBox_bounds
  have hlo : (-6 : ℝ) ≤ ((evalCoreIv ⟨0, 1⟩ ⟨0, 1 / 2⟩).1.lo : ℝ) := by exact_mod_cast hck.1
  have hhi : ((evalCoreIv ⟨0, 1⟩ ⟨0, 1 / 2⟩).1.hi : ℝ) ≤ (-1 : ℝ) := by exact_mod_cast hck.2
  exact ⟨le_trans hlo hmem.1, le_trans hmem.2 hhi⟩

/-- **Certified Global Positivity**: `0 ≤ u_θ(x, t)` everywhere on `[0, 1] × [0, 1/2]`. -/
theorem heatPinn_nonneg {x t : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) (ht0 : 0 ≤ t) (ht1 : t ≤ 1 / 2) :
    0 ≤ heatPinn x t := by
  have hs0 : 0 ≤ (2 * x - 1) ^ 2 := sq_nonneg _
  have hs1 : (2 * x - 1) ^ 2 ≤ 1 := by nlinarith
  have hN := (pinnCore_bounds hs0 hs1 ht0 ht1).1
  have hp : 0 ≤ x * (1 - x) := by nlinarith
  have hfac : heatPinn x t = x * (1 - x) * ((16 / 5 : ℝ) * (1 + x - x ^ 2) + t * pinnCore ((2 * x - 1) ^ 2) t) := by
    unfold heatPinn heatU0; ring
  rw [hfac]
  apply mul_nonneg hp
  have hpoly : (1 : ℝ) ≤ 1 + x - x ^ 2 := by nlinarith
  nlinarith

/-- **Certified Global Maximum Principle Ceiling**: `u_θ(x, t) ≤ 1` everywhere on `[0, 1] × [0, 1/2]`. -/
theorem heatPinn_le_one {x t : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) (ht0 : 0 ≤ t) (ht1 : t ≤ 1 / 2) :
    heatPinn x t ≤ 1 := by
  have hs0 : 0 ≤ (2 * x - 1) ^ 2 := sq_nonneg _
  have hs1 : (2 * x - 1) ^ 2 ≤ 1 := by nlinarith
  have hN := (pinnCore_bounds hs0 hs1 ht0 ht1).2
  have hp : 0 ≤ x * (1 - x) := by nlinarith
  have hu0_le : heatU0 x ≤ 1 := by
    unfold heatU0
    have hdiff : 1 - (16 / 5 : ℝ) * (x - 2 * x ^ 3 + x ^ 4) =
        (1 / 5 : ℝ) * (2 * x - 1) ^ 2 * (6 - (2 * x - 1) ^ 2) := by ring
    have hnn : 0 ≤ (1 / 5 : ℝ) * (2 * x - 1) ^ 2 * (6 - (2 * x - 1) ^ 2) := by nlinarith
    linarith
  unfold heatPinn
  have hcool : t * x * (1 - x) * pinnCore ((2 * x - 1) ^ 2) t ≤ 0 := by
    have : 0 ≤ t * x * (1 - x) := by nlinarith
    nlinarith
  linarith

-- Factored 2D interval evaluator for the continuous PDE residual on a sub-box of [0, 1/2] × [0, 1/2]:

def evalResidualIv (x_iv t_iv : Iv) : Iv :=
  let y_iv : Iv := ⟨2 * x_iv.lo - 1, 2 * x_iv.hi - 1⟩
  let s_iv : Iv := ⟨y_iv.hi * y_iv.hi, y_iv.lo * y_iv.lo⟩
  let p_iv : Iv := ⟨x_iv.lo * (1 - x_iv.lo), x_iv.hi * (1 - x_iv.hi)⟩
  let dp_iv : Iv := ⟨1 - 2 * x_iv.hi, 1 - 2 * x_iv.lo⟩
  let (N_iv, Nt_iv, Ns_iv, Nss_iv) := evalCoreIv s_iv t_iv
  let Nx_iv := (Iv.scale 4 y_iv).mul Ns_iv
  let Nxx_iv := (Iv.scale 8 Ns_iv).add ((Iv.scale 16 s_iv).mul Nss_iv)
  let inner_p := (N_iv.add (Iv.const (96 / 25))).add (t_iv.mul (Nt_iv.sub (Iv.scale (1 / 10) Nxx_iv)))
  let term1 := p_iv.mul inner_p
  let term2 := (Iv.scale (1 / 5) t_iv).mul (N_iv.sub (dp_iv.mul Nx_iv))
  term1.add term2

theorem evalResidualIv_sound {x t : ℝ} {x_iv t_iv : Iv}
    (hx : x_iv.mem x) (ht : t_iv.mem t)
    (hx0 : (0 : ℚ) ≤ x_iv.lo) (hx_half : x_iv.hi ≤ 1 / 2) :
    (evalResidualIv x_iv t_iv).mem (heatPinnResidual x t) := by
  have hx0r : (0 : ℝ) ≤ x_iv.lo := by exact_mod_cast hx0
  have hxhr : (x_iv.hi : ℝ) ≤ 1 / 2 := by
    have : ((x_iv.hi : ℚ) : ℝ) ≤ ((1 / 2 : ℚ) : ℝ) := by exact_mod_cast hx_half
    simpa using this
  let y_iv : Iv := ⟨2 * x_iv.lo - 1, 2 * x_iv.hi - 1⟩
  let s_iv : Iv := ⟨y_iv.hi * y_iv.hi, y_iv.lo * y_iv.lo⟩
  let p_iv : Iv := ⟨x_iv.lo * (1 - x_iv.lo), x_iv.hi * (1 - x_iv.hi)⟩
  let dp_iv : Iv := ⟨1 - 2 * x_iv.hi, 1 - 2 * x_iv.lo⟩
  have hy : y_iv.mem (2 * x - 1) := by
    simp only [y_iv, Iv.mem, Rat.cast_sub, Rat.cast_mul, Rat.cast_ofNat, Rat.cast_one]
    constructor <;> linarith [hx.1, hx.2]
  have hs : s_iv.mem ((2 * x - 1) ^ 2) := by
    simp only [s_iv, y_iv, Iv.mem, Rat.cast_mul, Rat.cast_sub, Rat.cast_ofNat, Rat.cast_one]
    constructor <;> nlinarith [hx.1, hx.2, hx0r, hxhr]
  have hp : p_iv.mem (x * (1 - x)) := by
    simp only [p_iv, Iv.mem, Rat.cast_mul, Rat.cast_sub, Rat.cast_one]
    constructor <;> nlinarith [hx.1, hx.2, hx0r, hxhr]
  have hdp : dp_iv.mem (1 - 2 * x) := by
    simp only [dp_iv, Iv.mem, Rat.cast_sub, Rat.cast_mul, Rat.cast_ofNat, Rat.cast_one]
    constructor <;> linarith [hx.1, hx.2]
  have hcore := evalCoreIv_sound ((2 * x - 1) ^ 2) t s_iv t_iv hs ht
  have hN := hcore.1
  have hNt := hcore.2.1
  have hNs := hcore.2.2.1
  have hNss := hcore.2.2.2
  have hNx : ((Iv.scale 4 y_iv).mul (evalCoreIv s_iv t_iv).2.2.1).mem
      (4 * (2 * x - 1) * pinnCoreDs ((2 * x - 1) ^ 2) t) := by
    simpa [Rat.cast_ofNat] using Iv.mem_mul (Iv.mem_scale 4 hy) hNs
  have hNxx : ((Iv.scale 8 (evalCoreIv s_iv t_iv).2.2.1).add
      ((Iv.scale 16 s_iv).mul (evalCoreIv s_iv t_iv).2.2.2)).mem
      (8 * pinnCoreDs ((2 * x - 1) ^ 2) t + 16 * (2 * x - 1) ^ 2 * pinnCoreDss ((2 * x - 1) ^ 2) t) := by
    simpa [Rat.cast_ofNat] using Iv.mem_add (Iv.mem_scale 8 hNs) (Iv.mem_mul (Iv.mem_scale 16 hs) hNss)
  have hinner :
      (((evalCoreIv s_iv t_iv).1.add (Iv.const (96 / 25))).add
        (t_iv.mul ((evalCoreIv s_iv t_iv).2.1.sub (Iv.scale (1 / 10)
          ((Iv.scale 8 (evalCoreIv s_iv t_iv).2.2.1).add ((Iv.scale 16 s_iv).mul (evalCoreIv s_iv t_iv).2.2.2)))))).mem
      (pinnCore ((2 * x - 1) ^ 2) t + (96 / 25 : ℝ) +
        t * (pinnCoreDt ((2 * x - 1) ^ 2) t - (1 / 10 : ℝ) *
          (8 * pinnCoreDs ((2 * x - 1) ^ 2) t + 16 * (2 * x - 1) ^ 2 * pinnCoreDss ((2 * x - 1) ^ 2) t))) := by
    have hc : (Iv.const (96 / 25)).mem (96 / 25 : ℝ) := by
      simpa [Rat.cast_div, Rat.cast_ofNat] using Iv.mem_const (96 / 25)
    have h10 := Iv.mem_scale (1 / 10) hNxx
    simp only [Rat.cast_div, Rat.cast_one, Rat.cast_ofNat] at h10
    exact Iv.mem_add (Iv.mem_add hN hc) (Iv.mem_mul ht (Iv.mem_sub hNt h10))
  have ht1 := Iv.mem_mul hp hinner
  have ht2 : ((Iv.scale (1 / 5) t_iv).mul ((evalCoreIv s_iv t_iv).1.sub
      (dp_iv.mul ((Iv.scale 4 y_iv).mul (evalCoreIv s_iv t_iv).2.2.1)))).mem
      ((1 / 5 : ℝ) * t * (pinnCore ((2 * x - 1) ^ 2) t - (1 - 2 * x) * (4 * (2 * x - 1) * pinnCoreDs ((2 * x - 1) ^ 2) t))) := by
    have h5 := Iv.mem_scale (1 / 5) ht
    simp only [Rat.cast_div, Rat.cast_one, Rat.cast_ofNat] at h5
    exact Iv.mem_mul h5 (Iv.mem_sub hN (Iv.mem_mul hdp hNx))
  have hsum := Iv.mem_add ht1 ht2
  have halg :
      x * (1 - x) * (pinnCore ((2 * x - 1) ^ 2) t + (96 / 25 : ℝ) +
        t * (pinnCoreDt ((2 * x - 1) ^ 2) t - (1 / 10 : ℝ) *
          (8 * pinnCoreDs ((2 * x - 1) ^ 2) t + 16 * (2 * x - 1) ^ 2 * pinnCoreDss ((2 * x - 1) ^ 2) t))) +
      (1 / 5 : ℝ) * t * (pinnCore ((2 * x - 1) ^ 2) t - (1 - 2 * x) * (4 * (2 * x - 1) * pinnCoreDs ((2 * x - 1) ^ 2) t)) =
      heatPinnResidual x t := by
    unfold heatPinnResidual heatPinnDt heatPinnDxx
    ring
  rw [← halg]
  simpa [evalResidualIv] using hsum

/-- Check every cell of the `32 × 16` uniform grid covering `[0, 1/2] × [0, 1/2]`. -/
def residualGridCheck (nx nt : ℕ) (eps : ℚ) : Bool :=
  (List.range nx).all fun ix =>
    let x_iv : Iv := ⟨(ix : ℚ) / (2 * (nx : ℚ)), ((ix + 1 : ℕ) : ℚ) / (2 * (nx : ℚ))⟩
    (List.range nt).all fun it =>
      let t_iv : Iv := ⟨(it : ℚ) / (2 * (nt : ℚ)), ((it + 1 : ℕ) : ℚ) / (2 * (nt : ℚ))⟩
      let r := evalResidualIv x_iv t_iv
      decide (-eps ≤ r.lo ∧ r.hi ≤ eps)

set_option maxRecDepth 200000 in
private lemma residualGridCheck_true : residualGridCheck 32 16 (1 / 10) = true := by
  native_decide

private lemma grid_locate {n : ℕ} (hn : 0 < n) {v : ℝ} (hv0 : 0 ≤ v) (hv1 : v ≤ 1 / 2) :
    ∃ i < n, ((i : ℚ) / (2 * n : ℚ) : ℝ) ≤ v ∧ v ≤ (((i + 1 : ℕ) : ℚ) / (2 * n : ℚ) : ℝ) := by
  have hn_pos : (0 : ℝ) < n := by exact_mod_cast hn
  by_cases htop : v = 1 / 2
  · refine ⟨n - 1, Nat.sub_lt hn Nat.one_pos, ?_, ?_⟩
    · rw [htop]
      have h1 : ((n - 1 : ℕ) : ℝ) ≤ (n : ℝ) := by exact_mod_cast Nat.sub_le n 1
      push_cast
      rw [div_le_div_iff₀ (by positivity) (by norm_num)]
      linarith
    · rw [htop]
      have h2 : (n - 1) + 1 = n := Nat.sub_add_cancel hn
      rw [h2]
      push_cast
      have : (n : ℝ) / (2 * (n : ℝ)) = 1 / 2 := by field_simp
      linarith
  · have hv_lt : v < 1 / 2 := lt_of_le_of_ne hv1 htop
    set k : ℕ := Nat.floor (2 * (n : ℝ) * v)
    have hk_lt : k < n := by
      have hprod : 2 * (n : ℝ) * v < (n : ℝ) := by nlinarith
      exact (Nat.floor_lt (by positivity)).mpr hprod
    refine ⟨k, hk_lt, ?_, ?_⟩
    · have hle : (k : ℝ) ≤ 2 * (n : ℝ) * v := Nat.floor_le (by positivity)
      push_cast
      rw [div_le_iff₀ (by positivity)]
      linarith
    · have hlt : 2 * (n : ℝ) * v < (k : ℝ) + 1 := Nat.lt_floor_add_one (2 * (n : ℝ) * v)
      push_cast
      rw [le_div_iff₀ (by positivity)]
      linarith

/-- **Certified Global Continuous PDE Residual Bound**:
`∀ x ∈ [0, 1], ∀ t ∈ [0, 1/2], |∂_t u_θ(x, t) - (1/10) ∂_xx u_θ(x, t)| ≤ 1/10`. -/
theorem heatPinn_residual_bound {x t : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1)
    (ht0 : 0 ≤ t) (ht1 : t ≤ 1 / 2) :
    |heatPinnResidual x t| ≤ (1 / 10 : ℝ) := by
  suffices hhalf : ∀ x' : ℝ, 0 ≤ x' → x' ≤ 1 / 2 → |heatPinnResidual x' t| ≤ (1 / 10 : ℝ) by
    by_cases hx : x ≤ 1 / 2
    · exact hhalf x hx0 hx
    · rw [← heatPinnResidual_symm]
      exact hhalf (1 - x) (by linarith) (by linarith)
  intro x' hx'0 hx'1
  obtain ⟨ix, hix, hix_lo, hix_hi⟩ := grid_locate (n := 32) (by norm_num) hx'0 hx'1
  obtain ⟨it, hit, hit_lo, hit_hi⟩ := grid_locate (n := 16) (by norm_num) ht0 ht1
  have hck := residualGridCheck_true
  simp only [residualGridCheck, List.all_eq_true, List.mem_range, decide_eq_true_eq] at hck
  have hcell := hck ix hix it hit
  let x_iv : Iv := ⟨(ix : ℚ) / (2 * (32 : ℕ) : ℚ), ((ix + 1 : ℕ) : ℚ) / (2 * (32 : ℕ) : ℚ)⟩
  let t_iv : Iv := ⟨(it : ℚ) / (2 * (16 : ℕ) : ℚ), ((it + 1 : ℕ) : ℚ) / (2 * (16 : ℕ) : ℚ)⟩
  have hmem := evalResidualIv_sound (x := x') (t := t) (x_iv := x_iv) (t_iv := t_iv)
    ⟨by simpa [x_iv] using hix_lo, by simpa [x_iv] using hix_hi⟩
    ⟨by simpa [t_iv] using hit_lo, by simpa [t_iv] using hit_hi⟩
    (by dsimp [x_iv]; positivity)
    (by
      dsimp [x_iv]
      have hle : ((ix + 1 : ℕ) : ℚ) ≤ 32 := by exact_mod_cast hix
      norm_num at *
      linarith)
  have hlo : ((-(1 / 10 : ℚ)) : ℝ) ≤ ((evalResidualIv x_iv t_iv).lo : ℝ) := by
    dsimp [x_iv, t_iv]; exact_mod_cast hcell.1
  have hhi : ((evalResidualIv x_iv t_iv).hi : ℝ) ≤ ((1 / 10 : ℚ) : ℝ) := by
    dsimp [x_iv, t_iv]; exact_mod_cast hcell.2
  rw [abs_le]
  constructor
  · have : (-(1 / 10 : ℝ)) = ((-(1 / 10 : ℚ)) : ℝ) := by norm_num
    linarith [hmem.1]
  · have : (1 / 10 : ℝ) = ((1 / 10 : ℚ) : ℝ) := by norm_num
    linarith [hmem.2]

/-- **Flagship PINN Theorem — Certified Global L∞ Error Against the True PDE Solution**:
For *every* true `C^{2,1}` solution `u_true` of the 1D heat equation
`∂_t u = (1/10) ∂_xx u` with `u(x, 0) = heatU0 x` and `u(0, t) = u(1, t) = 0`,
our trained ReLU³ PINN satisfies:
`∀ x ∈ [0, 1], ∀ t ∈ [0, 1/2], |heatPinn x t - u_true x t| ≤ (1/10) * t ≤ 1/20`. -/
theorem heatPinn_true_solution_error_bound
    {v v_x v_xx v_t : ℝ → ℝ → ℝ}
    (hv_cont : ContinuousOn (fun p : ℝ × ℝ => v p.1 p.2) (Set.Icc 0 1 ×ˢ Set.Icc 0 (1 / 2)))
    (hic : ∀ x ∈ Set.Icc (0 : ℝ) 1, v x 0 = heatU0 x)
    (hbc0 : ∀ t ∈ Set.Icc (0 : ℝ) (1 / 2), v 0 t = 0)
    (hbc1 : ∀ t ∈ Set.Icc (0 : ℝ) (1 / 2), v 1 t = 0)
    (hvdx : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ t ∈ Set.Ioc (0 : ℝ) (1 / 2), HasDerivAt (fun y => v y t) (v_x x t) x)
    (hvdxx : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ t ∈ Set.Ioc (0 : ℝ) (1 / 2), HasDerivAt (fun y => v_x y t) (v_xx x t) x)
    (hvdt : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ t ∈ Set.Ioc (0 : ℝ) (1 / 2), HasDerivAt (fun s => v x s) (v_t x t) t)
    (hv_pde : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ t ∈ Set.Ioc (0 : ℝ) (1 / 2), v_t x t - (1 / 10 : ℝ) * v_xx x t = 0) :
    ∀ x ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) (1 / 2),
      |heatPinn x t - v x t| ≤ (1 / 10 : ℝ) * t ∧ |heatPinn x t - v x t| ≤ (1 / 20 : ℝ) := by
  intro x hx t ht
  have herr := parabolic_error_bound
    (α := 1 / 10) (T := 1 / 2) (ε := 1 / 10)
    (by norm_num) (by norm_num) (by norm_num)
    (u := heatPinn) (u_x := heatPinnDx) (u_xx := heatPinnDxx) (u_t := heatPinnDt)
    (v := v) (v_x := v_x) (v_xx := v_xx) (v_t := v_t)
    heatPinn_continuous.continuousOn hv_cont
    (fun a ha => by rw [heatPinn_ic, hic a ha])
    (fun b hb => by rw [heatPinn_bc_left, hbc0 b hb])
    (fun b hb => by rw [heatPinn_bc_right, hbc1 b hb])
    (fun a _ b _ => heatPinn_hasDerivAt_x a b)
    (fun a _ b _ => heatPinn_hasDerivAt_xx a b)
    (fun a _ b _ => heatPinn_hasDerivAt_t a b)
    hvdx hvdxx hvdt
    (fun a ha b hb =>
      heatPinn_residual_bound (le_of_lt ha.1) (le_of_lt ha.2) (le_of_lt hb.1) hb.2)
    hv_pde
    x hx t ht
  exact ⟨herr, by linarith [ht.2]⟩

end Noether.Library.Pinn

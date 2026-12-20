import Noether.Library.Pinn2D

/-!
# Certified 2D Toroidal Grad–Shafranov Tokamak Equilibrium PINN

Formal verification of a JAX-trained `2→8→1` `ReLU³` PINN solving the axisymmetric
toroidal Grad–Shafranov MHD equilibrium equation on a tokamak cross-section
`(R, Z) ∈ [1, 2] × [-1/2, 1/2]` (aspect ratio `R₀ / a = 3`):

    -R ∂_RR Ψ + ∂_R Ψ - R ∂_ZZ Ψ = R · S(R, Z),    Ψ|_{∂Ω} = 0

with confined non-separable toroidal plasma current profile:

    S(R, Z) = 16 (R - 1)(2 - R)(1/4 - Z²)(R² + 1 + 2(1/4 - Z²)).

This file proves, with **zero `sorry`s**:
1. **Toroidal Grad–Shafranov Elliptic Maximum Principle** (`gradShafranov_barrier_error_bound`):
   proved from scratch for pure `κ = 0` Grad–Shafranov (including the toroidal curvature
   term `+∂_R Ψ / R`) using the quadratic barrier `B(Z) = (1/4 - Z²) / 2`, which satisfies
   `-R B_RR + B_R - R B_ZZ = R` identically and `0 ≤ B ≤ 1/8`.
2. **Exact Continuous Cylindrical `∇·B_p = 0`** (`gsPinn_divB_zero`): for the poloidal
   magnetic field `B_R = -(1/R) ∂_Z Ψ_θ`, `B_Z = (1/R) ∂_R Ψ_θ`, Lean proves
   `∂_R(R B_R) + ∂_Z(R B_Z) = 0` identically everywhere for all `R > 0, Z ∈ ℝ`.
3. **Exact 4-Wall Conducting BCs, Up-Down Symmetry, and Flux Bounds** (`0 ≤ Ψ_θ ≤ 1/4`).
4. **1,152-Cell `R`-Weighted 2D Affine-Arithmetic (`Aff2`) Residual Certificate**:
   `|-R Ψ_RR + Ψ_R - R Ψ_ZZ - R S(R, Z)| ≤ (1/30) R` on `[1, 2] × [-1/2, 1/2]`.
5. **Certified Global `L∞` True-Solution Error Bound** (`gsPinn_true_solution_error_bound`):
   `|Ψ_θ(R, Z) - Ψ_true(R, Z)| ≤ (1/60)(1/4 - Z²) ≤ 1/240` (**2.11% of peak**) against
   *every* true `C^{2,2}` solution `Ψ_true`.
6. **Certified Outward Shafranov Shift of the Unknown True Solution**
   (`gsPinn_true_shafranov_shift`): `Ψ_true(8/5, 0) > Ψ_true(7/5, 0)` for *every* true
   solution `Ψ_true`.
-/

namespace Noether.Library.GradShafranov

open Noether.Library.Pinn
open Noether.Library.Pinn2D

-- ============================================================================
-- 1. Pure Toroidal Grad–Shafranov Elliptic Maximum Principle (κ = 0)
-- ============================================================================

/-- Strict maximum principle for the toroidal Grad–Shafranov operator
`L w = -R w_RR + w_R - R w_ZZ` on `[1, 2] × [-1/2, 1/2]`:
if `w ≤ 0` on all 4 walls and `L w < 0` in the interior, then `w ≤ 0` everywhere. -/
theorem gradShafranov_nonpos_of_strict
    {w w_R w_RR w_Z w_ZZ : ℝ → ℝ → ℝ}
    (hw_cont : ContinuousOn (fun p : ℝ × ℝ => w p.1 p.2)
      (Set.Icc (1 : ℝ) 2 ×ˢ Set.Icc (-1 / 2 : ℝ) (1 / 2)))
    (hbR1 : ∀ Z ∈ Set.Icc (-1 / 2 : ℝ) (1 / 2), w 1 Z ≤ 0)
    (hbR2 : ∀ Z ∈ Set.Icc (-1 / 2 : ℝ) (1 / 2), w 2 Z ≤ 0)
    (hbZlo : ∀ R ∈ Set.Icc (1 : ℝ) 2, w R (-1 / 2) ≤ 0)
    (hbZhi : ∀ R ∈ Set.Icc (1 : ℝ) 2, w R (1 / 2) ≤ 0)
    (hwdR : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      HasDerivAt (fun r => w r Z) (w_R R Z) R)
    (hwdRR : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      HasDerivAt (fun r => w_R r Z) (w_RR R Z) R)
    (hwdZ : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      HasDerivAt (fun z => w R z) (w_Z R Z) Z)
    (hwdZZ : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      HasDerivAt (fun z => w_Z R z) (w_ZZ R Z) Z)
    (hstrict : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      -R * w_RR R Z + w_R R Z - R * w_ZZ R Z < 0) :
    ∀ R ∈ Set.Icc (1 : ℝ) 2, ∀ Z ∈ Set.Icc (-1 / 2 : ℝ) (1 / 2), w R Z ≤ 0 := by
  let S : Set (ℝ × ℝ) := Set.Icc (1 : ℝ) 2 ×ˢ Set.Icc (-1 / 2 : ℝ) (1 / 2)
  have hcomp : IsCompact S := isCompact_Icc.prod isCompact_Icc
  have hne : S.Nonempty := ⟨(1, 0), ⟨by norm_num, by norm_num⟩, ⟨by norm_num, by norm_num⟩⟩
  obtain ⟨⟨R₀, Z₀⟩, hmem, hmax⟩ := hcomp.exists_isMaxOn hne hw_cont
  have hmax_le : w R₀ Z₀ ≤ 0 := by
    by_contra hpos
    push Not at hpos
    have hR₀_gt : 1 < R₀ := lt_of_le_of_ne hmem.1.1 (fun h => by
      subst h; linarith [hbR1 Z₀ hmem.2])
    have hR₀_lt : R₀ < 2 := lt_of_le_of_ne hmem.1.2 (fun h => by
      subst h; linarith [hbR2 Z₀ hmem.2])
    have hZ₀_gt : -1 / 2 < Z₀ := lt_of_le_of_ne hmem.2.1 (fun h => by
      subst h; linarith [hbZlo R₀ hmem.1])
    have hZ₀_lt : Z₀ < 1 / 2 := lt_of_le_of_ne hmem.2.2 (fun h => by
      subst h; linarith [hbZhi R₀ hmem.1])
    have hR₀_ioo : R₀ ∈ Set.Ioo (1 : ℝ) 2 := ⟨hR₀_gt, hR₀_lt⟩
    have hZ₀_ioo : Z₀ ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2) := ⟨hZ₀_gt, hZ₀_lt⟩
    have hlm_R : IsLocalMax (fun r => w r Z₀) R₀ := by
      filter_upwards [Ioo_mem_nhds hR₀_gt hR₀_lt] with r hr
      exact hmax (⟨⟨le_of_lt hr.1, le_of_lt hr.2⟩, hmem.2⟩ : (r, Z₀) ∈ S)
    have hlm_Z : IsLocalMax (fun z => w R₀ z) Z₀ := by
      filter_upwards [Ioo_mem_nhds hZ₀_gt hZ₀_lt] with z hz
      exact hmax (⟨hmem.1, ⟨le_of_lt hz.1, le_of_lt hz.2⟩⟩ : (R₀, z) ∈ S)
    have hwdR_ev : ∀ᶠ r in nhds R₀, HasDerivAt (fun s => w s Z₀) (w_R r Z₀) r := by
      filter_upwards [Ioo_mem_nhds hR₀_gt hR₀_lt] with r hr
      exact hwdR r hr Z₀ hZ₀_ioo
    have hwdZ_ev : ∀ᶠ z in nhds Z₀, HasDerivAt (fun t => w R₀ t) (w_Z R₀ z) z := by
      filter_upwards [Ioo_mem_nhds hZ₀_gt hZ₀_lt] with z hz
      exact hwdZ R₀ hR₀_ioo z hz
    have hwR0 : w_R R₀ Z₀ = 0 := hlm_R.hasDerivAt_eq_zero (hwdR R₀ hR₀_ioo Z₀ hZ₀_ioo)
    have hwRR : w_RR R₀ Z₀ ≤ 0 :=
      second_deriv_nonpos_of_isLocalMax hlm_R hwdR_ev (hwdRR R₀ hR₀_ioo Z₀ hZ₀_ioo)
    have hwZZ : w_ZZ R₀ Z₀ ≤ 0 :=
      second_deriv_nonpos_of_isLocalMax hlm_Z hwdZ_ev (hwdZZ R₀ hR₀_ioo Z₀ hZ₀_ioo)
    have hstr := hstrict R₀ hR₀_ioo Z₀ hZ₀_ioo
    nlinarith
  intro R hR Z hZ
  exact le_trans (hmax (⟨hR, hZ⟩ : (R, Z) ∈ S)) hmax_le

set_option maxHeartbeats 400000 in
/-- **Quadratic-Barrier Toroidal Grad–Shafranov Maximum Principle**:
Using `B(Z) = (1/4 - Z²) / 2` (which satisfies `-R B_RR + B_R - R B_ZZ = R` and `0 ≤ B ≤ 1/8`),
any `C^{2,2}` approximation `u` with `|-R u_RR + u_R - R u_ZZ - R S(R, Z)| ≤ ε R` and exact
Dirichlet BCs satisfies:
`|u R Z - v R Z| ≤ (ε / 2) * (1/4 - Z²) ≤ ε / 8`
against *every* true `C^{2,2}` solution `v` of `-R v_RR + v_R - R v_ZZ = R S(R, Z)`. -/
theorem gradShafranov_barrier_error_bound
    {ε : ℝ} (hε : 0 ≤ ε)
    {S u u_R u_RR u_Z u_ZZ v v_R v_RR v_Z v_ZZ : ℝ → ℝ → ℝ}
    (hu_cont : ContinuousOn (fun p : ℝ × ℝ => u p.1 p.2)
      (Set.Icc (1 : ℝ) 2 ×ˢ Set.Icc (-1 / 2 : ℝ) (1 / 2)))
    (hv_cont : ContinuousOn (fun p : ℝ × ℝ => v p.1 p.2)
      (Set.Icc (1 : ℝ) 2 ×ˢ Set.Icc (-1 / 2 : ℝ) (1 / 2)))
    (hbR1 : ∀ Z ∈ Set.Icc (-1 / 2 : ℝ) (1 / 2), u 1 Z = v 1 Z)
    (hbR2 : ∀ Z ∈ Set.Icc (-1 / 2 : ℝ) (1 / 2), u 2 Z = v 2 Z)
    (hbZlo : ∀ R ∈ Set.Icc (1 : ℝ) 2, u R (-1 / 2) = v R (-1 / 2))
    (hbZhi : ∀ R ∈ Set.Icc (1 : ℝ) 2, u R (1 / 2) = v R (1 / 2))
    (hudR : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      HasDerivAt (fun r => u r Z) (u_R R Z) R)
    (hudRR : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      HasDerivAt (fun r => u_R r Z) (u_RR R Z) R)
    (hudZ : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      HasDerivAt (fun z => u R z) (u_Z R Z) Z)
    (hudZZ : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      HasDerivAt (fun z => u_Z R z) (u_ZZ R Z) Z)
    (hvdR : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      HasDerivAt (fun r => v r Z) (v_R R Z) R)
    (hvdRR : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      HasDerivAt (fun r => v_R r Z) (v_RR R Z) R)
    (hvdZ : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      HasDerivAt (fun z => v R z) (v_Z R Z) Z)
    (hvdZZ : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      HasDerivAt (fun z => v_Z R z) (v_ZZ R Z) Z)
    (hu_res : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      |-R * u_RR R Z + u_R R Z - R * u_ZZ R Z - R * S R Z| ≤ ε * R)
    (hv_pde : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      -R * v_RR R Z + v_R R Z - R * v_ZZ R Z - R * S R Z = 0) :
    ∀ R ∈ Set.Icc (1 : ℝ) 2, ∀ Z ∈ Set.Icc (-1 / 2 : ℝ) (1 / 2),
      |u R Z - v R Z| ≤ (ε / 2) * (1 / 4 - Z ^ 2) ∧ |u R Z - v R Z| ≤ ε / 8 := by
  have hB_cont : ∀ c : ℝ, ContinuousOn (fun p : ℝ × ℝ => (c / 2) * (1 / 4 - p.2 ^ 2))
      (Set.Icc (1 : ℝ) 2 ×ˢ Set.Icc (-1 / 2 : ℝ) (1 / 2)) :=
    fun c => (continuous_const.mul (continuous_const.sub (continuous_snd.pow 2))).continuousOn
  have hB_dZ : ∀ c Z : ℝ,
      HasDerivAt (fun z : ℝ => (c / 2) * (1 / 4 - z ^ 2)) (-c * Z) Z := by
    intro c Z
    have h1 : HasDerivAt (fun z : ℝ => 1 / 4 - z ^ 2) (-(2 * Z)) Z := by
      have := (hasDerivAt_const Z (1 / 4 : ℝ)).sub ((hasDerivAt_id' Z).pow 2)
      convert this using 1; ring
    convert h1.const_mul (c / 2) using 1; ring
  have hB_dZZ : ∀ c Z : ℝ, HasDerivAt (fun z : ℝ => -c * z) (-c) Z := by
    intro c Z
    convert (hasDerivAt_id' Z).const_mul (-c) using 1; ring
  have hup_delta : ∀ δ : ℝ, 0 < δ → ∀ R ∈ Set.Icc (1 : ℝ) 2, ∀ Z ∈ Set.Icc (-1 / 2 : ℝ) (1 / 2),
      u R Z - v R Z ≤ ((ε + δ) / 2) * (1 / 4 - Z ^ 2) := by
    intro δ hδ R hR Z hZ
    have hle := gradShafranov_nonpos_of_strict
      (w := fun r z => u r z - v r z - ((ε + δ) / 2) * (1 / 4 - z ^ 2))
      (w_R := fun r z => u_R r z - v_R r z)
      (w_RR := fun r z => u_RR r z - v_RR r z)
      (w_Z := fun r z => u_Z r z - v_Z r z - (-(ε + δ) * z))
      (w_ZZ := fun r z => u_ZZ r z - v_ZZ r z - (-(ε + δ)))
      ((hu_cont.sub hv_cont).sub (hB_cont (ε + δ)))
      (fun z hz => by
        rw [hbR1 z hz]
        have hz2 : 0 ≤ 1 / 4 - z ^ 2 := by nlinarith [hz.1, hz.2]
        nlinarith)
      (fun z hz => by
        rw [hbR2 z hz]
        have hz2 : 0 ≤ 1 / 4 - z ^ 2 := by nlinarith [hz.1, hz.2]
        nlinarith)
      (fun r hr => by rw [hbZlo r hr]; norm_num)
      (fun r hr => by rw [hbZhi r hr]; norm_num)
      (fun r hr z hz => ((hudR r hr z hz).sub (hvdR r hr z hz)).sub_const _)
      (fun r hr z hz => (hudRR r hr z hz).sub (hvdRR r hr z hz))
      (fun r hr z hz => ((hudZ r hr z hz).sub (hvdZ r hr z hz)).sub (hB_dZ (ε + δ) z))
      (fun r hr z hz => ((hudZZ r hr z hz).sub (hvdZZ r hr z hz)).sub (hB_dZZ (ε + δ) z))
      (fun r hr z hz => by
        have h1 := (abs_le.mp (hu_res r hr z hz)).2
        have h2 := hv_pde r hr z hz
        nlinarith [hr.1])
      R hR Z hZ
    linarith
  have hlo_delta : ∀ δ : ℝ, 0 < δ → ∀ R ∈ Set.Icc (1 : ℝ) 2, ∀ Z ∈ Set.Icc (-1 / 2 : ℝ) (1 / 2),
      v R Z - u R Z ≤ ((ε + δ) / 2) * (1 / 4 - Z ^ 2) := by
    intro δ hδ R hR Z hZ
    have hle := gradShafranov_nonpos_of_strict
      (w := fun r z => v r z - u r z - ((ε + δ) / 2) * (1 / 4 - z ^ 2))
      (w_R := fun r z => v_R r z - u_R r z)
      (w_RR := fun r z => v_RR r z - u_RR r z)
      (w_Z := fun r z => v_Z r z - u_Z r z - (-(ε + δ) * z))
      (w_ZZ := fun r z => v_ZZ r z - u_ZZ r z - (-(ε + δ)))
      ((hv_cont.sub hu_cont).sub (hB_cont (ε + δ)))
      (fun z hz => by
        rw [hbR1 z hz]
        have hz2 : 0 ≤ 1 / 4 - z ^ 2 := by nlinarith [hz.1, hz.2]
        nlinarith)
      (fun z hz => by
        rw [hbR2 z hz]
        have hz2 : 0 ≤ 1 / 4 - z ^ 2 := by nlinarith [hz.1, hz.2]
        nlinarith)
      (fun r hr => by rw [hbZlo r hr]; norm_num)
      (fun r hr => by rw [hbZhi r hr]; norm_num)
      (fun r hr z hz => ((hvdR r hr z hz).sub (hudR r hr z hz)).sub_const _)
      (fun r hr z hz => (hvdRR r hr z hz).sub (hudRR r hr z hz))
      (fun r hr z hz => ((hvdZ r hr z hz).sub (hudZ r hr z hz)).sub (hB_dZ (ε + δ) z))
      (fun r hr z hz => ((hvdZZ r hr z hz).sub (hudZZ r hr z hz)).sub (hB_dZZ (ε + δ) z))
      (fun r hr z hz => by
        have h1 := (abs_le.mp (hu_res r hr z hz)).1
        have h2 := hv_pde r hr z hz
        nlinarith [hr.1])
      R hR Z hZ
    linarith
  intro R hR Z hZ
  have hup : u R Z - v R Z ≤ (ε / 2) * (1 / 4 - Z ^ 2) := by
    by_contra hgt
    push Not at hgt
    set gap := u R Z - v R Z - (ε / 2) * (1 / 4 - Z ^ 2) with hgap_def
    have hgap : 0 < gap := by linarith
    have hδ := hup_delta gap hgap R hR Z hZ
    have hZ_le : 1 / 4 - Z ^ 2 ≤ 1 / 4 := by nlinarith [sq_nonneg Z]
    nlinarith
  have hlo : v R Z - u R Z ≤ (ε / 2) * (1 / 4 - Z ^ 2) := by
    by_contra hgt
    push Not at hgt
    set gap := v R Z - u R Z - (ε / 2) * (1 / 4 - Z ^ 2) with hgap_def
    have hgap : 0 < gap := by linarith
    have hδ := hlo_delta gap hgap R hR Z hZ
    have hZ_le : 1 / 4 - Z ^ 2 ≤ 1 / 4 := by nlinarith [sq_nonneg Z]
    nlinarith
  have habs : |u R Z - v R Z| ≤ (ε / 2) * (1 / 4 - Z ^ 2) :=
    abs_le.mpr ⟨by linarith, by linarith⟩
  have hZ_le : 1 / 4 - Z ^ 2 ≤ 1 / 4 := by nlinarith [sq_nonneg Z]
  have hbound : (ε / 2) * (1 / 4 - Z ^ 2) ≤ ε / 8 := by
    have h1 : (ε / 2) * (1 / 4 - Z ^ 2) ≤ (ε / 2) * (1 / 4) :=
      mul_le_mul_of_nonneg_left hZ_le (by linarith)
    linarith
  exact ⟨habs, le_trans habs hbound⟩

-- ============================================================================
-- 2. Trained 2D ReLU³ Tokamak Grad–Shafranov PINN & Exact Partial Derivatives
-- ============================================================================

/-- Exact dyadic-rational weights (`k / 1024`) of the JAX-trained `2→8→1` ReLU³
Grad–Shafranov PINN (4 of 8 neurons switching active/inactive across `[1, 2] × [-1/2, 1/2]`). -/
def gsNeurons : List (ℚ × ℚ × ℚ × ℚ) :=
  [ (  284 / 1024,  133 / 1024, 1913 / 1024, -309 / 1024)
  , ( -520 / 1024,  -79 / 1024, 1618 / 1024, -608 / 1024)
  , ( -203 / 1024, -918 / 1024, -151 / 1024, -532 / 1024)
  , (  179 / 1024, -164 / 1024, 1385 / 1024,  711 / 1024)
  , ( 1540 / 1024, -137 / 1024,  401 / 1024, -490 / 1024)
  , ( 1554 / 1024,  -97 / 1024, -215 / 1024, -635 / 1024)
  , ( -252 / 1024,  -35 / 1024, -112 / 1024,   66 / 1024)
  , ( -738 / 1024, -730 / 1024, -201 / 1024,  159 / 1024) ]

def gsB2 : ℚ := 5868 / 1024

/-- Core network `N_θ(sr, sz)`. -/
noncomputable def gsCore (sr sz : ℝ) : ℝ :=
  (gsB2 : ℝ) + (gsNeurons.map fun ⟨wr, wz, b1, w2⟩ =>
    (w2 : ℝ) * (max ((wr : ℝ) * sr + (wz : ℝ) * sz + (b1 : ℝ)) 0) ^ 3).sum

noncomputable def gsCoreDsr (sr sz : ℝ) : ℝ :=
  (gsNeurons.map fun ⟨wr, wz, b1, w2⟩ =>
    3 * (w2 : ℝ) * (wr : ℝ) * (max ((wr : ℝ) * sr + (wz : ℝ) * sz + (b1 : ℝ)) 0) ^ 2).sum

noncomputable def gsCoreDsz (sr sz : ℝ) : ℝ :=
  (gsNeurons.map fun ⟨wr, wz, b1, w2⟩ =>
    3 * (w2 : ℝ) * (wz : ℝ) * (max ((wr : ℝ) * sr + (wz : ℝ) * sz + (b1 : ℝ)) 0) ^ 2).sum

noncomputable def gsCoreDsrr (sr sz : ℝ) : ℝ :=
  (gsNeurons.map fun ⟨wr, wz, b1, w2⟩ =>
    6 * (w2 : ℝ) * (wr : ℝ) * (wr : ℝ) * max ((wr : ℝ) * sr + (wz : ℝ) * sz + (b1 : ℝ)) 0).sum

noncomputable def gsCoreDszz (sr sz : ℝ) : ℝ :=
  (gsNeurons.map fun ⟨wr, wz, b1, w2⟩ =>
    6 * (w2 : ℝ) * (wz : ℝ) * (wz : ℝ) * max ((wr : ℝ) * sr + (wz : ℝ) * sz + (b1 : ℝ)) 0).sum

noncomputable def gsCoreDsrz (sr sz : ℝ) : ℝ :=
  (gsNeurons.map fun ⟨wr, wz, b1, w2⟩ =>
    6 * (w2 : ℝ) * (wr : ℝ) * (wz : ℝ) * max ((wr : ℝ) * sr + (wz : ℝ) * sz + (b1 : ℝ)) 0).sum

/-- Trained 2D Tokamak Grad–Shafranov PINN poloidal flux `Ψ_θ(R, Z)`. -/
noncomputable def gsPinn (R Z : ℝ) : ℝ :=
  ((R - 1) * (2 - R)) * (1 / 4 - Z ^ 2) * gsCore (R - 3 / 2) (4 * Z ^ 2)

/-- Exact partial derivatives of `Ψ_θ(R, Z)`. -/
noncomputable def gsPinnDR (R Z : ℝ) : ℝ :=
  let sr := R - 3 / 2
  let sz := 4 * Z ^ 2
  let pr := (R - 1) * (2 - R)
  let pz := 1 / 4 - Z ^ 2
  let dpr := 3 - 2 * R
  pz * (dpr * gsCore sr sz + pr * gsCoreDsr sr sz)

noncomputable def gsPinnDRR (R Z : ℝ) : ℝ :=
  let sr := R - 3 / 2
  let sz := 4 * Z ^ 2
  let pr := (R - 1) * (2 - R)
  let pz := 1 / 4 - Z ^ 2
  let dpr := 3 - 2 * R
  pz * (-2 * gsCore sr sz + 2 * dpr * gsCoreDsr sr sz + pr * gsCoreDsrr sr sz)

noncomputable def gsPinnDZ (R Z : ℝ) : ℝ :=
  let sr := R - 3 / 2
  let sz := 4 * Z ^ 2
  let pr := (R - 1) * (2 - R)
  let pz := 1 / 4 - Z ^ 2
  pr * (-2 * Z * gsCore sr sz + pz * (8 * Z * gsCoreDsz sr sz))

noncomputable def gsPinnDZZ (R Z : ℝ) : ℝ :=
  let sr := R - 3 / 2
  let sz := 4 * Z ^ 2
  let pr := (R - 1) * (2 - R)
  let pz := 1 / 4 - Z ^ 2
  pr * (-2 * gsCore sr sz - 8 * sz * gsCoreDsz sr sz
    + pz * (8 * gsCoreDsz sr sz + 16 * sz * gsCoreDszz sr sz))

/-- Exact mixed partial `∂_R ∂_Z Ψ_θ = ∂_Z ∂_R Ψ_θ`. -/
noncomputable def gsPinnDRZ (R Z : ℝ) : ℝ :=
  let sr := R - 3 / 2
  let sz := 4 * Z ^ 2
  let pr := (R - 1) * (2 - R)
  let pz := 1 / 4 - Z ^ 2
  let dpr := 3 - 2 * R
  ((-2 * Z) * (dpr * gsCore sr sz + pr * gsCoreDsr sr sz)) +
    pz * (dpr * (8 * Z * gsCoreDsz sr sz) + pr * (8 * Z * gsCoreDsrz sr sz))

/-- Confined non-separable toroidal plasma current source `S(R, Z)`. -/
noncomputable def gsSource (R Z : ℝ) : ℝ :=
  let pr := (R - 1) * (2 - R)
  let pz := 1 / 4 - Z ^ 2
  16 * pr * pz * (R ^ 2 + 1 + 2 * pz)

/-- Exact `R`-multiplied Grad–Shafranov PDE residual
`-R ∂_RR Ψ_θ + ∂_R Ψ_θ - R ∂_ZZ Ψ_θ - R S(R, Z)`. -/
noncomputable def gsPinnResidual (R Z : ℝ) : ℝ :=
  -R * gsPinnDRR R Z + gsPinnDR R Z - R * gsPinnDZZ R Z - R * gsSource R Z

/-- Poloidal magnetic field components `B_R = -(1/R) ∂_Z Ψ_θ`, `B_Z = (1/R) ∂_R Ψ_θ`. -/
noncomputable def gsBR (R Z : ℝ) : ℝ := -(gsPinnDZ R Z) / R
noncomputable def gsBZ (R Z : ℝ) : ℝ := gsPinnDR R Z / R

-- Exact HasDerivAt proofs for core & PINN

private lemma list_sum_hasDerivAt {α : Type*} (l : List α) (f f' : α → ℝ → ℝ) (x : ℝ)
    (h : ∀ a ∈ l, HasDerivAt (f a) (f' a x) x) :
    HasDerivAt (fun s => (l.map (fun a => f a s)).sum) ((l.map (fun a => f' a x)).sum) x := by
  induction l with
  | nil => simpa using hasDerivAt_const x (0 : ℝ)
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (h a (List.mem_cons_self ..)).add
      (ih (fun b hb => h b (List.mem_cons_of_mem a hb)))

lemma gsCore_hasDerivAt_sr (sr sz : ℝ) :
    HasDerivAt (fun s => gsCore s sz) (gsCoreDsr sr sz) sr := by
  unfold gsCore gsCoreDsr
  have hsum := list_sum_hasDerivAt gsNeurons
    (fun ⟨wr, wz, b1, w2⟩ s => (w2 : ℝ) * (max ((wr : ℝ) * s + (wz : ℝ) * sz + (b1 : ℝ)) 0) ^ 3)
    (fun ⟨wr, wz, b1, w2⟩ s => 3 * (w2 : ℝ) * (wr : ℝ) * (max ((wr : ℝ) * s + (wz : ℝ) * sz + (b1 : ℝ)) 0) ^ 2)
    sr (fun ⟨wr, wz, b1, w2⟩ _ => by
      have hz : HasDerivAt (fun s => (wr : ℝ) * s + (wz : ℝ) * sz + (b1 : ℝ)) (wr : ℝ) sr := by
        have h1 := ((hasDerivAt_id' sr).const_mul (wr : ℝ)).add_const ((wz : ℝ) * sz)
        have h2 := h1.add_const (b1 : ℝ)
        convert h2 using 1; ring
      have hc := (hasDerivAt_relu3 _).comp sr hz
      have hm := hc.const_mul (w2 : ℝ)
      exact hm.congr_deriv (by dsimp; ring))
  simpa using hsum.const_add (gsB2 : ℝ)

lemma gsCore_hasDerivAt_sz (sr sz : ℝ) :
    HasDerivAt (fun s => gsCore sr s) (gsCoreDsz sr sz) sz := by
  unfold gsCore gsCoreDsz
  have hsum := list_sum_hasDerivAt gsNeurons
    (fun ⟨wr, wz, b1, w2⟩ s => (w2 : ℝ) * (max ((wr : ℝ) * sr + (wz : ℝ) * s + (b1 : ℝ)) 0) ^ 3)
    (fun ⟨wr, wz, b1, w2⟩ s => 3 * (w2 : ℝ) * (wz : ℝ) * (max ((wr : ℝ) * sr + (wz : ℝ) * s + (b1 : ℝ)) 0) ^ 2)
    sz (fun ⟨wr, wz, b1, w2⟩ _ => by
      have hz : HasDerivAt (fun s => (wr : ℝ) * sr + (wz : ℝ) * s + (b1 : ℝ)) (wz : ℝ) sz := by
        have h1 := ((hasDerivAt_id' sz).const_mul (wz : ℝ)).const_add ((wr : ℝ) * sr)
        have h2 := h1.add_const (b1 : ℝ)
        convert h2 using 1; ring
      have hc := (hasDerivAt_relu3 _).comp sz hz
      have hm := hc.const_mul (w2 : ℝ)
      exact hm.congr_deriv (by dsimp; ring))
  simpa using hsum.const_add (gsB2 : ℝ)

lemma gsCoreDsr_hasDerivAt_sr (sr sz : ℝ) :
    HasDerivAt (fun s => gsCoreDsr s sz) (gsCoreDsrr sr sz) sr := by
  unfold gsCoreDsr gsCoreDsrr
  exact list_sum_hasDerivAt gsNeurons
    (fun ⟨wr, wz, b1, w2⟩ s => 3 * (w2 : ℝ) * (wr : ℝ) * (max ((wr : ℝ) * s + (wz : ℝ) * sz + (b1 : ℝ)) 0) ^ 2)
    (fun ⟨wr, wz, b1, w2⟩ s => 6 * (w2 : ℝ) * (wr : ℝ) * (wr : ℝ) * max ((wr : ℝ) * s + (wz : ℝ) * sz + (b1 : ℝ)) 0)
    sr (fun ⟨wr, wz, b1, w2⟩ _ => by
      have hz : HasDerivAt (fun s => (wr : ℝ) * s + (wz : ℝ) * sz + (b1 : ℝ)) (wr : ℝ) sr := by
        have h1 := ((hasDerivAt_id' sr).const_mul (wr : ℝ)).add_const ((wz : ℝ) * sz)
        have h2 := h1.add_const (b1 : ℝ)
        convert h2 using 1; ring
      have hc := (hasDerivAt_relu2 _).comp sr hz
      have hm := hc.const_mul (3 * (w2 : ℝ) * (wr : ℝ))
      exact hm.congr_deriv (by dsimp; ring))

lemma gsCoreDsz_hasDerivAt_sz (sr sz : ℝ) :
    HasDerivAt (fun s => gsCoreDsz sr s) (gsCoreDszz sr sz) sz := by
  unfold gsCoreDsz gsCoreDszz
  exact list_sum_hasDerivAt gsNeurons
    (fun ⟨wr, wz, b1, w2⟩ s => 3 * (w2 : ℝ) * (wz : ℝ) * (max ((wr : ℝ) * sr + (wz : ℝ) * s + (b1 : ℝ)) 0) ^ 2)
    (fun ⟨wr, wz, b1, w2⟩ s => 6 * (w2 : ℝ) * (wz : ℝ) * (wz : ℝ) * max ((wr : ℝ) * sr + (wz : ℝ) * s + (b1 : ℝ)) 0)
    sz (fun ⟨wr, wz, b1, w2⟩ _ => by
      have hz : HasDerivAt (fun s => (wr : ℝ) * sr + (wz : ℝ) * s + (b1 : ℝ)) (wz : ℝ) sz := by
        have h1 := ((hasDerivAt_id' sz).const_mul (wz : ℝ)).const_add ((wr : ℝ) * sr)
        have h2 := h1.add_const (b1 : ℝ)
        convert h2 using 1; ring
      have hc := (hasDerivAt_relu2 _).comp sz hz
      have hm := hc.const_mul (3 * (w2 : ℝ) * (wz : ℝ))
      exact hm.congr_deriv (by dsimp; ring))

lemma gsCoreDsr_hasDerivAt_sz (sr sz : ℝ) :
    HasDerivAt (fun s => gsCoreDsr sr s) (gsCoreDsrz sr sz) sz := by
  unfold gsCoreDsr gsCoreDsrz
  exact list_sum_hasDerivAt gsNeurons
    (fun ⟨wr, wz, b1, w2⟩ s => 3 * (w2 : ℝ) * (wr : ℝ) * (max ((wr : ℝ) * sr + (wz : ℝ) * s + (b1 : ℝ)) 0) ^ 2)
    (fun ⟨wr, wz, b1, w2⟩ s => 6 * (w2 : ℝ) * (wr : ℝ) * (wz : ℝ) * max ((wr : ℝ) * sr + (wz : ℝ) * s + (b1 : ℝ)) 0)
    sz (fun ⟨wr, wz, b1, w2⟩ _ => by
      have hz : HasDerivAt (fun s => (wr : ℝ) * sr + (wz : ℝ) * s + (b1 : ℝ)) (wz : ℝ) sz := by
        have h1 := ((hasDerivAt_id' sz).const_mul (wz : ℝ)).const_add ((wr : ℝ) * sr)
        have h2 := h1.add_const (b1 : ℝ)
        convert h2 using 1; ring
      have hc := (hasDerivAt_relu2 _).comp sz hz
      have hm := hc.const_mul (3 * (w2 : ℝ) * (wr : ℝ))
      exact hm.congr_deriv (by dsimp; ring))

lemma gsCoreDsz_hasDerivAt_sr (sr sz : ℝ) :
    HasDerivAt (fun s => gsCoreDsz s sz) (gsCoreDsrz sr sz) sr := by
  unfold gsCoreDsz gsCoreDsrz
  exact list_sum_hasDerivAt gsNeurons
    (fun ⟨wr, wz, b1, w2⟩ s => 3 * (w2 : ℝ) * (wz : ℝ) * (max ((wr : ℝ) * s + (wz : ℝ) * sz + (b1 : ℝ)) 0) ^ 2)
    (fun ⟨wr, wz, b1, w2⟩ s => 6 * (w2 : ℝ) * (wr : ℝ) * (wz : ℝ) * max ((wr : ℝ) * s + (wz : ℝ) * sz + (b1 : ℝ)) 0)
    sr (fun ⟨wr, wz, b1, w2⟩ _ => by
      have hz : HasDerivAt (fun s => (wr : ℝ) * s + (wz : ℝ) * sz + (b1 : ℝ)) (wr : ℝ) sr := by
        have h1 := ((hasDerivAt_id' sr).const_mul (wr : ℝ)).add_const ((wz : ℝ) * sz)
        have h2 := h1.add_const (b1 : ℝ)
        convert h2 using 1; ring
      have hc := (hasDerivAt_relu2 _).comp sr hz
      have hm := hc.const_mul (3 * (w2 : ℝ) * (wz : ℝ))
      exact hm.congr_deriv (by dsimp; ring))

lemma gsPinn_hasDerivAt_R (R Z : ℝ) :
    HasDerivAt (fun r => gsPinn r Z) (gsPinnDR R Z) R := by
  unfold gsPinn gsPinnDR
  have hpr : HasDerivAt (fun r : ℝ => (r - 1) * (2 - r)) (3 - 2 * R) R := by
    have h1 := (hasDerivAt_id' R).sub_const (1 : ℝ)
    have h2 : HasDerivAt (fun r : ℝ => 2 - r) (-1) R := by
      simpa using (hasDerivAt_const R (2 : ℝ)).fun_sub (hasDerivAt_id' R)
    exact (h1.fun_mul h2).congr_deriv (by ring)
  have hsr : HasDerivAt (fun r : ℝ => r - 3 / 2) 1 R :=
    (hasDerivAt_id' R).sub_const (3 / 2 : ℝ)
  have hN : HasDerivAt (fun r => gsCore (r - 3 / 2) (4 * Z ^ 2))
      (gsCoreDsr (R - 3 / 2) (4 * Z ^ 2)) R := by
    have hc := (gsCore_hasDerivAt_sr (R - 3 / 2) (4 * Z ^ 2)).comp R hsr
    simpa [Function.comp_def] using hc
  have hm := (hpr.mul_const (1 / 4 - Z ^ 2)).mul hN
  convert hm using 1; ring

lemma gsPinnDR_hasDerivAt_R (R Z : ℝ) :
    HasDerivAt (fun r => gsPinnDR r Z) (gsPinnDRR R Z) R := by
  unfold gsPinnDR gsPinnDRR
  have hpr : HasDerivAt (fun r : ℝ => (r - 1) * (2 - r)) (3 - 2 * R) R := by
    have h1 := (hasDerivAt_id' R).sub_const (1 : ℝ)
    have h2 : HasDerivAt (fun r : ℝ => 2 - r) (-1) R := by
      simpa using (hasDerivAt_const R (2 : ℝ)).fun_sub (hasDerivAt_id' R)
    exact (h1.fun_mul h2).congr_deriv (by ring)
  have hdpr : HasDerivAt (fun r : ℝ => 3 - 2 * r) (-2) R := by
    have := (hasDerivAt_const R (3 : ℝ)).sub ((hasDerivAt_id' R).const_mul (2 : ℝ))
    convert this using 1; norm_num
  have hsr : HasDerivAt (fun r : ℝ => r - 3 / 2) 1 R :=
    (hasDerivAt_id' R).sub_const (3 / 2 : ℝ)
  have hN : HasDerivAt (fun r => gsCore (r - 3 / 2) (4 * Z ^ 2))
      (gsCoreDsr (R - 3 / 2) (4 * Z ^ 2)) R := by
    have hc := (gsCore_hasDerivAt_sr (R - 3 / 2) (4 * Z ^ 2)).comp R hsr
    simpa [Function.comp_def] using hc
  have hNs : HasDerivAt (fun r => gsCoreDsr (r - 3 / 2) (4 * Z ^ 2))
      (gsCoreDsrr (R - 3 / 2) (4 * Z ^ 2)) R := by
    have hc := (gsCoreDsr_hasDerivAt_sr (R - 3 / 2) (4 * Z ^ 2)).comp R hsr
    simpa [Function.comp_def] using hc
  have htot := ((hdpr.mul hN).add (hpr.mul hNs)).const_mul (1 / 4 - Z ^ 2)
  convert htot using 1; ring

lemma gsPinn_hasDerivAt_Z (R Z : ℝ) :
    HasDerivAt (fun z => gsPinn R z) (gsPinnDZ R Z) Z := by
  unfold gsPinn gsPinnDZ
  have hpz : HasDerivAt (fun z : ℝ => 1 / 4 - z ^ 2) (-2 * Z) Z := by
    have := (hasDerivAt_const Z (1 / 4 : ℝ)).sub ((hasDerivAt_id' Z).pow 2)
    convert this using 1; ring
  have hsz : HasDerivAt (fun z : ℝ => 4 * z ^ 2) (8 * Z) Z := by
    convert ((hasDerivAt_id' Z).pow 2).const_mul (4 : ℝ) using 1; ring
  have hN : HasDerivAt (fun z => gsCore (R - 3 / 2) (4 * z ^ 2))
      (8 * Z * gsCoreDsz (R - 3 / 2) (4 * Z ^ 2)) Z := by
    have hc := (gsCore_hasDerivAt_sz (R - 3 / 2) (4 * Z ^ 2)).comp Z hsz
    exact hc.congr_deriv (by ring)
  have hm := (hpz.mul hN).const_mul ((R - 1) * (2 - R))
  have heq : (fun z => ((R - 1) * (2 - R)) * (1 / 4 - z ^ 2) * gsCore (R - 3 / 2) (4 * z ^ 2)) =
      (fun z => ((R - 1) * (2 - R)) * ((1 / 4 - z ^ 2) * gsCore (R - 3 / 2) (4 * z ^ 2))) := by
    ext z; ring
  rw [heq]
  exact hm

set_option maxHeartbeats 400000 in
lemma gsPinnDZ_hasDerivAt_Z (R Z : ℝ) :
    HasDerivAt (fun z => gsPinnDZ R z) (gsPinnDZZ R Z) Z := by
  unfold gsPinnDZ gsPinnDZZ
  have hpz : HasDerivAt (fun z : ℝ => 1 / 4 - z ^ 2) (-2 * Z) Z := by
    have := (hasDerivAt_const Z (1 / 4 : ℝ)).sub ((hasDerivAt_id' Z).pow 2)
    convert this using 1; ring
  have hsz : HasDerivAt (fun z : ℝ => 4 * z ^ 2) (8 * Z) Z := by
    convert ((hasDerivAt_id' Z).pow 2).const_mul (4 : ℝ) using 1; ring
  have hN : HasDerivAt (fun z => gsCore (R - 3 / 2) (4 * z ^ 2))
      (8 * Z * gsCoreDsz (R - 3 / 2) (4 * Z ^ 2)) Z := by
    have hc := (gsCore_hasDerivAt_sz (R - 3 / 2) (4 * Z ^ 2)).comp Z hsz
    exact hc.congr_deriv (by ring)
  have hNs : HasDerivAt (fun z => gsCoreDsz (R - 3 / 2) (4 * z ^ 2))
      (8 * Z * gsCoreDszz (R - 3 / 2) (4 * Z ^ 2)) Z := by
    have hc := (gsCoreDsz_hasDerivAt_sz (R - 3 / 2) (4 * Z ^ 2)).comp Z hsz
    exact hc.congr_deriv (by ring)
  have hm1 : HasDerivAt (fun z => -2 * z) (-2) Z := by
    convert (hasDerivAt_id' Z).const_mul (-2 : ℝ) using 1; ring
  have hm2 : HasDerivAt (fun z => 8 * z) 8 Z := by
    convert (hasDerivAt_id' Z).const_mul (8 : ℝ) using 1; ring
  have htot := ((hm1.fun_mul hN).fun_add (hpz.fun_mul (hm2.fun_mul hNs))).const_mul ((R - 1) * (2 - R))
  exact htot.congr_deriv (by ring)

set_option maxHeartbeats 400000 in
lemma gsPinnDR_hasDerivAt_Z (R Z : ℝ) :
    HasDerivAt (fun z => gsPinnDR R z) (gsPinnDRZ R Z) Z := by
  unfold gsPinnDR gsPinnDRZ
  have hpz : HasDerivAt (fun z : ℝ => 1 / 4 - z ^ 2) (-2 * Z) Z := by
    have := (hasDerivAt_const Z (1 / 4 : ℝ)).sub ((hasDerivAt_id' Z).pow 2)
    convert this using 1; ring
  have hsz : HasDerivAt (fun z : ℝ => 4 * z ^ 2) (8 * Z) Z := by
    convert ((hasDerivAt_id' Z).pow 2).const_mul (4 : ℝ) using 1; ring
  have hN : HasDerivAt (fun z => gsCore (R - 3 / 2) (4 * z ^ 2))
      (8 * Z * gsCoreDsz (R - 3 / 2) (4 * Z ^ 2)) Z := by
    have hc := (gsCore_hasDerivAt_sz (R - 3 / 2) (4 * Z ^ 2)).comp Z hsz
    exact hc.congr_deriv (by ring)
  have hNr : HasDerivAt (fun z => gsCoreDsr (R - 3 / 2) (4 * z ^ 2))
      (8 * Z * gsCoreDsrz (R - 3 / 2) (4 * Z ^ 2)) Z := by
    have hc := (gsCoreDsr_hasDerivAt_sz (R - 3 / 2) (4 * Z ^ 2)).comp Z hsz
    exact hc.congr_deriv (by ring)
  have htot := hpz.fun_mul ((hN.const_mul (3 - 2 * R)).fun_add (hNr.const_mul ((R - 1) * (2 - R))))
  exact htot.congr_deriv (by ring)

lemma gsPinnDZ_hasDerivAt_R (R Z : ℝ) :
    HasDerivAt (fun r => gsPinnDZ r Z) (gsPinnDRZ R Z) R := by
  unfold gsPinnDZ gsPinnDRZ
  have hpr : HasDerivAt (fun r : ℝ => (r - 1) * (2 - r)) (3 - 2 * R) R := by
    have h1 := (hasDerivAt_id' R).sub_const (1 : ℝ)
    have h2 : HasDerivAt (fun r : ℝ => 2 - r) (-1) R := by
      simpa using (hasDerivAt_const R (2 : ℝ)).fun_sub (hasDerivAt_id' R)
    exact (h1.fun_mul h2).congr_deriv (by ring)
  have hsr : HasDerivAt (fun r : ℝ => r - 3 / 2) 1 R :=
    (hasDerivAt_id' R).sub_const (3 / 2 : ℝ)
  have hN : HasDerivAt (fun r => gsCore (r - 3 / 2) (4 * Z ^ 2))
      (gsCoreDsr (R - 3 / 2) (4 * Z ^ 2)) R := by
    have hc := (gsCore_hasDerivAt_sr (R - 3 / 2) (4 * Z ^ 2)).comp R hsr
    simpa [Function.comp_def] using hc
  have hNz : HasDerivAt (fun r => gsCoreDsz (r - 3 / 2) (4 * Z ^ 2))
      (gsCoreDsrz (R - 3 / 2) (4 * Z ^ 2)) R := by
    have hc := (gsCoreDsz_hasDerivAt_sr (R - 3 / 2) (4 * Z ^ 2)).comp R hsr
    simpa [Function.comp_def] using hc
  have htot := hpr.fun_mul ((hN.const_mul (-2 * Z)).fun_add ((hNz.const_mul (8 * Z)).const_mul (1 / 4 - Z ^ 2)))
  exact htot.congr_deriv (by ring)

/-- **Exact Continuous Cylindrical `∇·B_p = 0` Theorem**:
For the poloidal magnetic field `B_R = -(1/R) ∂_Z Ψ_θ`, `B_Z = (1/R) ∂_R Ψ_θ`,
everywhere on `R > 0, Z ∈ ℝ`, `∂_R (R B_R) + ∂_Z (R B_Z) = 0` identically! -/
theorem gsPinn_divB_zero (R Z : ℝ) (hR : 0 < R) :
    HasDerivAt (fun r => r * gsBR r Z) (-gsPinnDRZ R Z) R ∧
    HasDerivAt (fun z => R * gsBZ R z) (gsPinnDRZ R Z) Z ∧
    (-gsPinnDRZ R Z) + (gsPinnDRZ R Z) = 0 := by
  have h1 : HasDerivAt (fun r => r * gsBR r Z) (-gsPinnDRZ R Z) R := by
    have hfun : (fun r => r * gsBR r Z) =ᶠ[nhds R] (fun r => -gsPinnDZ r Z) := by
      filter_upwards [lt_mem_nhds hR] with r hr
      unfold gsBR
      field_simp [ne_of_gt hr]
    exact (gsPinnDZ_hasDerivAt_R R Z).neg.congr_of_eventuallyEq hfun
  have h2 : HasDerivAt (fun z => R * gsBZ R z) (gsPinnDRZ R Z) Z := by
    have hfun : (fun z => R * gsBZ R z) = (fun z => gsPinnDR R z) := by
      ext z; unfold gsBZ; field_simp [ne_of_gt hR]
    rw [hfun]
    exact gsPinnDR_hasDerivAt_Z R Z
  exact ⟨h1, h2, by ring⟩

lemma gsPinn_continuous : Continuous (fun p : ℝ × ℝ => gsPinn p.1 p.2) := by
  have hcore : Continuous (fun p : ℝ × ℝ => gsCore (p.1 - 3 / 2) (4 * p.2 ^ 2)) := by
    unfold gsCore gsNeurons
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
    fun_prop
  unfold gsPinn
  fun_prop

lemma gsPinn_symm_Z (R Z : ℝ) : gsPinn R (-Z) = gsPinn R Z := by
  unfold gsPinn; ring_nf

lemma gsPinnResidual_symm_Z (R Z : ℝ) : gsPinnResidual R (-Z) = gsPinnResidual R Z := by
  unfold gsPinnResidual gsPinnDRR gsPinnDR gsPinnDZZ gsSource
  ring_nf

-- ============================================================================
-- 3. Verified 2D Affine Arithmetic (`Aff2`) Certificates
-- ============================================================================

def evalGsCoreAff (sr sz : Aff2) : Aff2 :=
  gsNeurons.foldl (fun acc ⟨wr, wz, b1, w2⟩ =>
    let z := ((Aff2.scale wr sr).add (Aff2.scale wz sz)).add (Aff2.const b1)
    acc.add (Aff2.scale w2 z.relu3)) (Aff2.const gsB2)

def evalGsCoreDsrAff (sr sz : Aff2) : Aff2 :=
  gsNeurons.foldl (fun acc ⟨wr, wz, b1, w2⟩ =>
    let z := ((Aff2.scale wr sr).add (Aff2.scale wz sz)).add (Aff2.const b1)
    acc.add (Aff2.scale (3 * w2 * wr) z.relu2)) (Aff2.const 0)

def evalGsCoreDszAff (sr sz : Aff2) : Aff2 :=
  gsNeurons.foldl (fun acc ⟨wr, wz, b1, w2⟩ =>
    let z := ((Aff2.scale wr sr).add (Aff2.scale wz sz)).add (Aff2.const b1)
    acc.add (Aff2.scale (3 * w2 * wz) z.relu2)) (Aff2.const 0)

def evalGsCoreDsrrAff (sr sz : Aff2) : Aff2 :=
  gsNeurons.foldl (fun acc ⟨wr, wz, b1, w2⟩ =>
    let z := ((Aff2.scale wr sr).add (Aff2.scale wz sz)).add (Aff2.const b1)
    acc.add (Aff2.scale (6 * w2 * wr * wr) z.relu1)) (Aff2.const 0)

def evalGsCoreDszzAff (sr sz : Aff2) : Aff2 :=
  gsNeurons.foldl (fun acc ⟨wr, wz, b1, w2⟩ =>
    let z := ((Aff2.scale wr sr).add (Aff2.scale wz sz)).add (Aff2.const b1)
    acc.add (Aff2.scale (6 * w2 * wz * wz) z.relu1)) (Aff2.const 0)

def evalGsResidualAff (Rc rR Zc rZ : ℚ) : Aff2 :=
  let Ra : Aff2 := ⟨Rc, rR, 0, 0⟩
  let Za : Aff2 := ⟨Zc, 0, rZ, 0⟩
  let sr := Ra.sub (Aff2.const (3 / 2))
  let sz := Aff2.scale 4 (Za.mul Za)
  let pr := (Ra.sub (Aff2.const 1)).mul ((Aff2.const 2).sub Ra)
  let pz := (Aff2.const (1 / 4)).sub (Za.mul Za)
  let dpr := (Aff2.const 3).sub (Aff2.scale 2 Ra)
  let N := evalGsCoreAff sr sz
  let Nsr := evalGsCoreDsrAff sr sz
  let Nsz := evalGsCoreDszAff sr sz
  let Nsrr := evalGsCoreDsrrAff sr sz
  let Nszz := evalGsCoreDszzAff sr sz
  let Psi_R := pz.mul ((dpr.mul N).add (pr.mul Nsr))
  let Psi_RR := pz.mul (((Aff2.scale (-2) N).add ((Aff2.scale 2 dpr).mul Nsr)).add (pr.mul Nsrr))
  let Psi_ZZ := pr.mul ((((Aff2.scale (-2) N).sub ((Aff2.scale 8 sz).mul Nsz)).add
    (pz.mul ((Aff2.scale 8 Nsz).add ((Aff2.scale 16 sz).mul Nszz)))))
  let src := Ra.mul (((Aff2.scale 16 pr).mul pz).mul (((Ra.mul Ra).add (Aff2.const 1)).add (Aff2.scale 2 pz)))
  (((Aff2.scale (-1) (Ra.mul Psi_RR)).add Psi_R).sub (Ra.mul Psi_ZZ)).sub src

private lemma foldl_aff2_sound {α : Type*} (l : List α)
    (f : α → ℝ) (g : α → Aff2) (ξ η : ℝ)
    (h : ∀ a ∈ l, (g a).mem ξ η (f a))
    (init_v : ℝ) (init_a : Aff2) (hinit : init_a.mem ξ η init_v) :
    (l.foldl (fun acc a => acc.add (g a)) init_a).mem ξ η (init_v + (l.map f).sum) := by
  induction l generalizing init_v init_a with
  | nil => simpa using hinit
  | cons a t ih =>
    simp only [List.foldl_cons, List.map_cons, List.sum_cons]
    have h1 := ih (fun b hb => h b (List.mem_cons_of_mem a hb))
      (init_v + f a) (init_a.add (g a)) (Aff2.mem_add hinit (h a (List.mem_cons_self ..)))
    rwa [add_assoc] at h1

lemma evalGsCoreAff_sound {ξ η sr sz : ℝ} {sra sza : Aff2}
    (hξ : |ξ| ≤ 1) (hη : |η| ≤ 1) (hsr : sra.mem ξ η sr) (hsz : sza.mem ξ η sz) :
    (evalGsCoreAff sra sza).mem ξ η (gsCore sr sz) := by
  unfold evalGsCoreAff gsCore
  exact foldl_aff2_sound gsNeurons _ _ ξ η (fun ⟨wr, wz, b1, w2⟩ _ => by
    have hz := Aff2.mem_add (Aff2.mem_add (Aff2.mem_scale wr hsr) (Aff2.mem_scale wz hsz)) (Aff2.mem_const ξ η b1)
    exact Aff2.mem_scale w2 (Aff2.mem_relu3 hξ hη hz)) _ _ (Aff2.mem_const ξ η gsB2)

lemma evalGsCoreDsrAff_sound {ξ η sr sz : ℝ} {sra sza : Aff2}
    (hξ : |ξ| ≤ 1) (hη : |η| ≤ 1) (hsr : sra.mem ξ η sr) (hsz : sza.mem ξ η sz) :
    (evalGsCoreDsrAff sra sza).mem ξ η (gsCoreDsr sr sz) := by
  unfold evalGsCoreDsrAff gsCoreDsr
  have h := foldl_aff2_sound gsNeurons
    (fun ⟨wr, wz, b1, w2⟩ => 3 * (w2 : ℝ) * (wr : ℝ) * (max ((wr : ℝ) * sr + (wz : ℝ) * sz + (b1 : ℝ)) 0) ^ 2)
    (fun ⟨wr, wz, b1, w2⟩ => Aff2.scale (3 * w2 * wr) (((Aff2.scale wr sra).add (Aff2.scale wz sza)).add (Aff2.const b1)).relu2)
    ξ η (fun ⟨wr, wz, b1, w2⟩ _ => by
      have hz := Aff2.mem_add (Aff2.mem_add (Aff2.mem_scale wr hsr) (Aff2.mem_scale wz hsz)) (Aff2.mem_const ξ η b1)
      have hs := Aff2.mem_scale (3 * w2 * wr) (Aff2.mem_relu2 hξ hη hz)
      simpa [Rat.cast_mul, Rat.cast_ofNat, mul_assoc] using hs) 0 (Aff2.const 0) (by simpa using Aff2.mem_const ξ η 0)
  simpa using h

lemma evalGsCoreDszAff_sound {ξ η sr sz : ℝ} {sra sza : Aff2}
    (hξ : |ξ| ≤ 1) (hη : |η| ≤ 1) (hsr : sra.mem ξ η sr) (hsz : sza.mem ξ η sz) :
    (evalGsCoreDszAff sra sza).mem ξ η (gsCoreDsz sr sz) := by
  unfold evalGsCoreDszAff gsCoreDsz
  have h := foldl_aff2_sound gsNeurons
    (fun ⟨wr, wz, b1, w2⟩ => 3 * (w2 : ℝ) * (wz : ℝ) * (max ((wr : ℝ) * sr + (wz : ℝ) * sz + (b1 : ℝ)) 0) ^ 2)
    (fun ⟨wr, wz, b1, w2⟩ => Aff2.scale (3 * w2 * wz) (((Aff2.scale wr sra).add (Aff2.scale wz sza)).add (Aff2.const b1)).relu2)
    ξ η (fun ⟨wr, wz, b1, w2⟩ _ => by
      have hz := Aff2.mem_add (Aff2.mem_add (Aff2.mem_scale wr hsr) (Aff2.mem_scale wz hsz)) (Aff2.mem_const ξ η b1)
      have hs := Aff2.mem_scale (3 * w2 * wz) (Aff2.mem_relu2 hξ hη hz)
      simpa [Rat.cast_mul, Rat.cast_ofNat, mul_assoc] using hs) 0 (Aff2.const 0) (by simpa using Aff2.mem_const ξ η 0)
  simpa using h

lemma evalGsCoreDsrrAff_sound {ξ η sr sz : ℝ} {sra sza : Aff2}
    (hξ : |ξ| ≤ 1) (hη : |η| ≤ 1) (hsr : sra.mem ξ η sr) (hsz : sza.mem ξ η sz) :
    (evalGsCoreDsrrAff sra sza).mem ξ η (gsCoreDsrr sr sz) := by
  unfold evalGsCoreDsrrAff gsCoreDsrr
  have h := foldl_aff2_sound gsNeurons
    (fun ⟨wr, wz, b1, w2⟩ => 6 * (w2 : ℝ) * (wr : ℝ) * (wr : ℝ) * max ((wr : ℝ) * sr + (wz : ℝ) * sz + (b1 : ℝ)) 0)
    (fun ⟨wr, wz, b1, w2⟩ => Aff2.scale (6 * w2 * wr * wr) (((Aff2.scale wr sra).add (Aff2.scale wz sza)).add (Aff2.const b1)).relu1)
    ξ η (fun ⟨wr, wz, b1, w2⟩ _ => by
      have hz := Aff2.mem_add (Aff2.mem_add (Aff2.mem_scale wr hsr) (Aff2.mem_scale wz hsz)) (Aff2.mem_const ξ η b1)
      have hs := Aff2.mem_scale (6 * w2 * wr * wr) (Aff2.mem_relu1 hξ hη hz)
      simpa [Rat.cast_mul, Rat.cast_ofNat, mul_assoc] using hs) 0 (Aff2.const 0) (by simpa using Aff2.mem_const ξ η 0)
  simpa using h

lemma evalGsCoreDszzAff_sound {ξ η sr sz : ℝ} {sra sza : Aff2}
    (hξ : |ξ| ≤ 1) (hη : |η| ≤ 1) (hsr : sra.mem ξ η sr) (hsz : sza.mem ξ η sz) :
    (evalGsCoreDszzAff sra sza).mem ξ η (gsCoreDszz sr sz) := by
  unfold evalGsCoreDszzAff gsCoreDszz
  have h := foldl_aff2_sound gsNeurons
    (fun ⟨wr, wz, b1, w2⟩ => 6 * (w2 : ℝ) * (wz : ℝ) * (wz : ℝ) * max ((wr : ℝ) * sr + (wz : ℝ) * sz + (b1 : ℝ)) 0)
    (fun ⟨wr, wz, b1, w2⟩ => Aff2.scale (6 * w2 * wz * wz) (((Aff2.scale wr sra).add (Aff2.scale wz sza)).add (Aff2.const b1)).relu1)
    ξ η (fun ⟨wr, wz, b1, w2⟩ _ => by
      have hz := Aff2.mem_add (Aff2.mem_add (Aff2.mem_scale wr hsr) (Aff2.mem_scale wz hsz)) (Aff2.mem_const ξ η b1)
      have hs := Aff2.mem_scale (6 * w2 * wz * wz) (Aff2.mem_relu1 hξ hη hz)
      simpa [Rat.cast_mul, Rat.cast_ofNat, mul_assoc] using hs) 0 (Aff2.const 0) (by simpa using Aff2.mem_const ξ η 0)
  simpa using h

lemma evalGsResidualAff_sound {Rc rR Zc rZ : ℚ} {ξ η R Z : ℝ}
    (hξ : |ξ| ≤ 1) (hη : |η| ≤ 1)
    (hR : R = (Rc : ℝ) + (rR : ℝ) * ξ) (hZ : Z = (Zc : ℝ) + (rZ : ℝ) * η) :
    (evalGsResidualAff Rc rR Zc rZ).mem ξ η (gsPinnResidual R Z) := by
  let Ra : Aff2 := ⟨Rc, rR, 0, 0⟩
  let Za : Aff2 := ⟨Zc, 0, rZ, 0⟩
  have hRa : Ra.mem ξ η R := by simp [Ra, Aff2.mem, hR]
  have hZa : Za.mem ξ η Z := by simp [Za, Aff2.mem, hZ]
  have hsr : (Ra.sub (Aff2.const (3 / 2))).mem ξ η (R - 3 / 2) := by
    simpa [Rat.cast_div, Rat.cast_ofNat] using Aff2.mem_sub hRa (Aff2.mem_const ξ η (3 / 2))
  have hsz : (Aff2.scale 4 (Za.mul Za)).mem ξ η (4 * Z ^ 2) := by
    simpa [sq, Rat.cast_ofNat] using Aff2.mem_scale 4 (Aff2.mem_mul hξ hη hZa hZa)
  have hpr : ((Ra.sub (Aff2.const 1)).mul ((Aff2.const 2).sub Ra)).mem ξ η ((R - 1) * (2 - R)) := by
    have h1 : (Ra.sub (Aff2.const 1)).mem ξ η (R - 1) := by
      simpa using Aff2.mem_sub hRa (Aff2.mem_const ξ η 1)
    have h2 : ((Aff2.const 2).sub Ra).mem ξ η (2 - R) := by
      simpa using Aff2.mem_sub (Aff2.mem_const ξ η 2) hRa
    exact Aff2.mem_mul hξ hη h1 h2
  have hpz : ((Aff2.const (1 / 4)).sub (Za.mul Za)).mem ξ η (1 / 4 - Z ^ 2) := by
    simpa [sq, Rat.cast_div, Rat.cast_ofNat] using
      Aff2.mem_sub (Aff2.mem_const ξ η (1 / 4)) (Aff2.mem_mul hξ hη hZa hZa)
  have hdpr : ((Aff2.const 3).sub (Aff2.scale 2 Ra)).mem ξ η (3 - 2 * R) := by
    simpa [Rat.cast_ofNat] using Aff2.mem_sub (Aff2.mem_const ξ η 3) (Aff2.mem_scale 2 hRa)
  have hN := evalGsCoreAff_sound hξ hη hsr hsz
  have hNsr := evalGsCoreDsrAff_sound hξ hη hsr hsz
  have hNsz := evalGsCoreDszAff_sound hξ hη hsr hsz
  have hNsrr := evalGsCoreDsrrAff_sound hξ hη hsr hsz
  have hNszz := evalGsCoreDszzAff_sound hξ hη hsr hsz
  have hPsiR := Aff2.mem_mul hξ hη hpz
    (Aff2.mem_add (Aff2.mem_mul hξ hη hdpr hN) (Aff2.mem_mul hξ hη hpr hNsr))
  have hPsiRR := Aff2.mem_mul hξ hη hpz
    (Aff2.mem_add
      (Aff2.mem_add (Aff2.mem_scale (-2) hN) (Aff2.mem_mul hξ hη (Aff2.mem_scale 2 hdpr) hNsr))
      (Aff2.mem_mul hξ hη hpr hNsrr))
  have hPsiZZ := Aff2.mem_mul hξ hη hpr
    (Aff2.mem_add
      (Aff2.mem_sub (Aff2.mem_scale (-2) hN) (Aff2.mem_mul hξ hη (Aff2.mem_scale 8 hsz) hNsz))
      (Aff2.mem_mul hξ hη hpz
        (Aff2.mem_add (Aff2.mem_scale 8 hNsz) (Aff2.mem_mul hξ hη (Aff2.mem_scale 16 hsz) hNszz))))
  have hR2 : (Ra.mul Ra).mem ξ η (R ^ 2) := by
    simpa [sq] using Aff2.mem_mul hξ hη hRa hRa
  have hinner := Aff2.mem_add (Aff2.mem_add hR2 (by simpa using Aff2.mem_const ξ η 1)) (Aff2.mem_scale 2 hpz)
  have h16 := Aff2.mem_mul hξ hη (Aff2.mem_scale 16 hpr) hpz
  have hS := Aff2.mem_mul hξ hη h16 hinner
  have hRS := Aff2.mem_mul hξ hη hRa hS
  have hres := Aff2.mem_sub
    (Aff2.mem_sub
      (Aff2.mem_add (Aff2.mem_scale (-1) (Aff2.mem_mul hξ hη hRa hPsiRR)) hPsiR)
      (Aff2.mem_mul hξ hη hRa hPsiZZ))
    hRS
  unfold evalGsResidualAff gsPinnResidual gsPinnDRR gsPinnDR gsPinnDZZ gsSource
  simpa [Ra, Za, Rat.cast_neg, Rat.cast_one, Rat.cast_ofNat, neg_one_mul, mul_assoc] using hres

-- 3a. 4×2 Aff2 grid certifying 0 ≤ gsCore ≤ 4 (hence 0 ≤ gsPinn ≤ 1/4)

def gsCoreGridCheck : Bool :=
  (List.range 4).all fun i =>
    let rR : ℚ := 1 / 8
    let Rc : ℚ := 1 + ((2 * i + 1 : ℕ) : ℚ) * rR
    (List.range 2).all fun j =>
      let rZ : ℚ := 1 / 8
      let Zc : ℚ := ((2 * j + 1 : ℕ) : ℚ) * rZ
      let Ra : Aff2 := ⟨Rc, rR, 0, 0⟩
      let Za : Aff2 := ⟨Zc, 0, rZ, 0⟩
      let sr := Ra.sub (Aff2.const (3 / 2))
      let sz := Aff2.scale 4 (Za.mul Za)
      let c := evalGsCoreAff sr sz
      decide (0 ≤ c.lo ∧ c.hi ≤ 4)

lemma gsCoreGridCheck_true : gsCoreGridCheck = true := by native_decide

private lemma locate_unit_grid {n : ℕ} (hn : 0 < n) {u : ℝ} (hu0 : 0 ≤ u) (hu1 : u ≤ 1) :
    ∃ i < n, ((i : ℚ) / (n : ℚ) : ℝ) ≤ u ∧ u ≤ (((i + 1 : ℕ) : ℚ) / (n : ℚ) : ℝ) := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  by_cases htop : u = 1
  · refine ⟨n - 1, Nat.sub_lt hn Nat.one_pos, ?_, ?_⟩
    · rw [htop]; push_cast
      rw [div_le_one hn_pos]
      have : ((n - 1 : ℕ) : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr (Nat.sub_le n 1)
      linarith
    · rw [htop, Nat.sub_add_cancel hn]; push_cast; rw [div_self (ne_of_gt hn_pos)]
  · have hu_lt : u < 1 := lt_of_le_of_ne hu1 htop
    let i := Nat.floor (u * (n : ℝ))
    have hi_le : (i : ℝ) ≤ u * (n : ℝ) := Nat.floor_le (by positivity)
    have hi_lt : u * (n : ℝ) < (i : ℝ) + 1 := Nat.lt_floor_add_one _
    have hi_bound : i < n := by
      have : (i : ℝ) < (n : ℝ) := lt_of_le_of_lt hi_le (by nlinarith)
      exact_mod_cast this
    refine ⟨i, hi_bound, ?_, ?_⟩
    · push_cast; rw [div_le_iff₀ hn_pos]; linarith
    · push_cast; rw [le_div_iff₀ hn_pos]; linarith

theorem gsCore_bounds {R Z : ℝ} (hR1 : 1 ≤ R) (hR2 : R ≤ 2)
    (hZlo : -1 / 2 ≤ Z) (hZhi : Z ≤ 1 / 2) :
    0 ≤ gsCore (R - 3 / 2) (4 * Z ^ 2) ∧ gsCore (R - 3 / 2) (4 * Z ^ 2) ≤ 4 := by
  have hquad : ∀ R' Z' : ℝ, 1 ≤ R' → R' ≤ 2 → 0 ≤ Z' → Z' ≤ 1 / 2 →
      0 ≤ gsCore (R' - 3 / 2) (4 * Z' ^ 2) ∧ gsCore (R' - 3 / 2) (4 * Z' ^ 2) ≤ 4 := by
    intro R' Z' hR'1 hR'2 hZ'0 hZ'1
    obtain ⟨i, hi, hi_lo, hi_hi⟩ := locate_unit_grid (n := 4) (by norm_num) (u := R' - 1) (by linarith) (by linarith)
    obtain ⟨j, hj, hj_lo, hj_hi⟩ := locate_unit_grid (n := 2) (by norm_num) (u := 2 * Z') (by linarith) (by linarith)
    have hck := gsCoreGridCheck_true
    simp only [gsCoreGridCheck, List.all_eq_true, List.mem_range, decide_eq_true_eq] at hck
    have hcell := hck i hi j hj
    let rR : ℚ := 1 / 8
    let rZ : ℚ := 1 / 8
    let Rc : ℚ := 1 + ((2 * i + 1 : ℕ) : ℚ) * rR
    let Zc : ℚ := ((2 * j + 1 : ℕ) : ℚ) * rZ
    have hr_pos : (0 : ℝ) < (rR : ℝ) := by dsimp [rR]; positivity
    set ξ : ℝ := (R' - (Rc : ℝ)) / (rR : ℝ)
    set η : ℝ := (Z' - (Zc : ℝ)) / (rZ : ℝ)
    have hξ : |ξ| ≤ 1 := by
      rw [abs_le]
      have hlo : (Rc : ℝ) - (rR : ℝ) - 1 = (i : ℝ) / 4 := by dsimp [Rc, rR]; push_cast; ring
      have hhi : (Rc : ℝ) + (rR : ℝ) - 1 = ((i : ℝ) + 1) / 4 := by dsimp [Rc, rR]; push_cast; ring
      push_cast at hi_lo hi_hi; norm_num at hi_lo hi_hi
      rw [← hlo] at hi_lo; rw [← hhi] at hi_hi
      constructor
      · rw [le_div_iff₀ hr_pos, neg_one_mul]; linarith
      · rw [div_le_iff₀ hr_pos, one_mul]; linarith
    have hη : |η| ≤ 1 := by
      rw [abs_le]
      have hlo : 2 * ((Zc : ℝ) - (rZ : ℝ)) = (j : ℝ) / 2 := by dsimp [Zc, rZ]; push_cast; ring
      have hhi : 2 * ((Zc : ℝ) + (rZ : ℝ)) = ((j : ℝ) + 1) / 2 := by dsimp [Zc, rZ]; push_cast; ring
      push_cast at hj_lo hj_hi
      rw [← hlo] at hj_lo; rw [← hhi] at hj_hi
      constructor
      · rw [le_div_iff₀ hr_pos, neg_one_mul]; linarith
      · rw [div_le_iff₀ hr_pos, one_mul]; linarith
    have hR_eq : R' = (Rc : ℝ) + (rR : ℝ) * ξ := by dsimp [ξ]; field_simp [ne_of_gt hr_pos]; ring
    have hZ_eq : Z' = (Zc : ℝ) + (rZ : ℝ) * η := by dsimp [η]; field_simp [ne_of_gt hr_pos]; ring
    have hRa : (⟨Rc, rR, 0, 0⟩ : Aff2).mem ξ η R' := by simp [Aff2.mem, hR_eq]
    have hZa : (⟨Zc, 0, rZ, 0⟩ : Aff2).mem ξ η Z' := by simp [Aff2.mem, hZ_eq]
    let sra := (⟨Rc, rR, 0, 0⟩ : Aff2).sub (Aff2.const (3 / 2))
    let sza := Aff2.scale 4 ((⟨Zc, 0, rZ, 0⟩ : Aff2).mul ⟨Zc, 0, rZ, 0⟩)
    have hsr : sra.mem ξ η (R' - 3 / 2) := by
      simpa [sra, Rat.cast_div, Rat.cast_ofNat] using Aff2.mem_sub hRa (Aff2.mem_const ξ η (3 / 2))
    have hsz : sza.mem ξ η (4 * Z' ^ 2) := by
      simpa [sza, sq, Rat.cast_ofNat] using Aff2.mem_scale 4 (Aff2.mem_mul hξ hη hZa hZa)
    have hrange := Aff2.mem_range hξ hη (evalGsCoreAff_sound hξ hη hsr hsz)
    have hlo : (0 : ℝ) ≤ ((evalGsCoreAff sra sza).lo : ℝ) := by
      dsimp [sra, sza, Rc, Zc, rR, rZ]; exact_mod_cast hcell.1
    have hhi : ((evalGsCoreAff sra sza).hi : ℝ) ≤ (4 : ℝ) := by
      dsimp [sra, sza, Rc, Zc, rR, rZ]; exact_mod_cast hcell.2
    exact ⟨le_trans hlo hrange.1, le_trans hrange.2 hhi⟩
  rcases le_total 0 Z with hZ0 | hZ0
  · exact hquad R Z hR1 hR2 hZ0 hZhi
  · have h := hquad R (-Z) hR1 hR2 (by linarith) (by linarith)
    simpa [neg_sq] using h

theorem gsPinn_nonneg {R Z : ℝ} (hR1 : 1 ≤ R) (hR2 : R ≤ 2)
    (hZlo : -1 / 2 ≤ Z) (hZhi : Z ≤ 1 / 2) : 0 ≤ gsPinn R Z := by
  unfold gsPinn
  have hpr : 0 ≤ (R - 1) * (2 - R) := by nlinarith
  have hpz : 0 ≤ 1 / 4 - Z ^ 2 := by nlinarith
  have hN := (gsCore_bounds hR1 hR2 hZlo hZhi).1
  positivity

theorem gsPinn_upper {R Z : ℝ} (hR1 : 1 ≤ R) (hR2 : R ≤ 2)
    (hZlo : -1 / 2 ≤ Z) (hZhi : Z ≤ 1 / 2) : gsPinn R Z ≤ 1 / 4 := by
  unfold gsPinn
  have hpr_nn : 0 ≤ (R - 1) * (2 - R) := by nlinarith
  have hpr_le : (R - 1) * (2 - R) ≤ 1 / 4 := by nlinarith [sq_nonneg (R - 3 / 2)]
  have hpz_nn : 0 ≤ 1 / 4 - Z ^ 2 := by nlinarith
  have hpz_le : 1 / 4 - Z ^ 2 ≤ 1 / 4 := by nlinarith [sq_nonneg Z]
  have hN := gsCore_bounds hR1 hR2 hZlo hZhi
  have hprod : ((R - 1) * (2 - R)) * (1 / 4 - Z ^ 2) ≤ 1 / 16 := by nlinarith
  nlinarith

-- 3b. 48 × 24 (1,152-cell) R-weighted Aff2 PDE Residual Certificate

def gsResidualAffGridCheck (nR nZ : ℕ) (eps : ℚ) : Bool :=
  let rR : ℚ := 1 / (2 * (nR : ℚ))
  let rZ : ℚ := 1 / (4 * (nZ : ℚ))
  (List.range nR).all fun i =>
    let Rc : ℚ := 1 + ((2 * i + 1 : ℕ) : ℚ) * rR
    let Ra : Aff2 := ⟨Rc, rR, 0, 0⟩
    (List.range nZ).all fun j =>
      let Zc : ℚ := ((2 * j + 1 : ℕ) : ℚ) * rZ
      let res := evalGsResidualAff Rc rR Zc rZ
      let up := res.sub (Aff2.scale eps Ra)
      let lo := res.add (Aff2.scale eps Ra)
      decide (up.hi ≤ 0 ∧ 0 ≤ lo.lo)

set_option maxRecDepth 200000 in
lemma gsResidualAffGridCheck_true : gsResidualAffGridCheck 48 24 (1 / 30) = true := by
  native_decide

/-- **Certified Global 2D Toroidal Grad–Shafranov PDE Residual Bound**:
Everywhere on `[1, 2] × [-1/2, 1/2]`,
`|-R ∂_RR Ψ_θ + ∂_R Ψ_θ - R ∂_ZZ Ψ_θ - R S(R, Z)| ≤ (1 / 30) * R`. -/
theorem gsPinn_residual_bound {R Z : ℝ}
    (hR1 : 1 ≤ R) (hR2 : R ≤ 2) (hZlo : -1 / 2 ≤ Z) (hZhi : Z ≤ 1 / 2) :
    |gsPinnResidual R Z| ≤ (1 / 30 : ℝ) * R := by
  suffices hquad : ∀ R' Z' : ℝ, 1 ≤ R' → R' ≤ 2 → 0 ≤ Z' → Z' ≤ 1 / 2 →
      |gsPinnResidual R' Z'| ≤ (1 / 30 : ℝ) * R' by
    rcases le_total 0 Z with hZ0 | hZ0
    · exact hquad R Z hR1 hR2 hZ0 hZhi
    · rw [← gsPinnResidual_symm_Z]
      exact hquad R (-Z) hR1 hR2 (by linarith) (by linarith)
  intro R' Z' hR'1 hR'2 hZ'0 hZ'1
  obtain ⟨i, hi, hi_lo, hi_hi⟩ := locate_unit_grid (n := 48) (by norm_num) (u := R' - 1) (by linarith) (by linarith)
  obtain ⟨j, hj, hj_lo, hj_hi⟩ := locate_unit_grid (n := 24) (by norm_num) (u := 2 * Z') (by linarith) (by linarith)
  have hck := gsResidualAffGridCheck_true
  simp only [gsResidualAffGridCheck, List.all_eq_true, List.mem_range, decide_eq_true_eq] at hck
  have hcell := hck i hi j hj
  let rR : ℚ := 1 / (2 * (48 : ℕ) : ℚ)
  let rZ : ℚ := 1 / (4 * (24 : ℕ) : ℚ)
  let Rc : ℚ := 1 + ((2 * i + 1 : ℕ) : ℚ) * rR
  let Zc : ℚ := ((2 * j + 1 : ℕ) : ℚ) * rZ
  have hrR_pos : (0 : ℝ) < (rR : ℝ) := by dsimp [rR]; positivity
  have hrZ_pos : (0 : ℝ) < (rZ : ℝ) := by dsimp [rZ]; positivity
  set ξ : ℝ := (R' - (Rc : ℝ)) / (rR : ℝ)
  set η : ℝ := (Z' - (Zc : ℝ)) / (rZ : ℝ)
  have hξ : |ξ| ≤ 1 := by
    rw [abs_le]
    have hlo : (Rc : ℝ) - (rR : ℝ) - 1 = (i : ℝ) / 48 := by dsimp [Rc, rR]; push_cast; ring
    have hhi : (Rc : ℝ) + (rR : ℝ) - 1 = ((i : ℝ) + 1) / 48 := by dsimp [Rc, rR]; push_cast; ring
    push_cast at hi_lo hi_hi; norm_num at hi_lo hi_hi
    rw [← hlo] at hi_lo; rw [← hhi] at hi_hi
    constructor
    · rw [le_div_iff₀ hrR_pos, neg_one_mul]; linarith
    · rw [div_le_iff₀ hrR_pos, one_mul]; linarith
  have hη : |η| ≤ 1 := by
    rw [abs_le]
    have hlo : 2 * ((Zc : ℝ) - (rZ : ℝ)) = (j : ℝ) / 24 := by dsimp [Zc, rZ]; push_cast; ring
    have hhi : 2 * ((Zc : ℝ) + (rZ : ℝ)) = ((j : ℝ) + 1) / 24 := by dsimp [Zc, rZ]; push_cast; ring
    push_cast at hj_lo hj_hi
    rw [← hlo] at hj_lo; rw [← hhi] at hj_hi
    constructor
    · rw [le_div_iff₀ hrZ_pos, neg_one_mul]; linarith
    · rw [div_le_iff₀ hrZ_pos, one_mul]; linarith
  have hR_eq : R' = (Rc : ℝ) + (rR : ℝ) * ξ := by dsimp [ξ]; field_simp [ne_of_gt hrR_pos]; ring
  have hZ_eq : Z' = (Zc : ℝ) + (rZ : ℝ) * η := by dsimp [η]; field_simp [ne_of_gt hrZ_pos]; ring
  have hRa : (⟨Rc, rR, 0, 0⟩ : Aff2).mem ξ η R' := by simp [Aff2.mem, hR_eq]
  have hres := evalGsResidualAff_sound hξ hη hR_eq hZ_eq
  have hup_mem := Aff2.mem_sub hres (Aff2.mem_scale (1 / 30) hRa)
  have hlo_mem := Aff2.mem_add hres (Aff2.mem_scale (1 / 30) hRa)
  have hup_r := (Aff2.mem_range hξ hη hup_mem).2
  have hlo_r := (Aff2.mem_range hξ hη hlo_mem).1
  have hup_le0 : (((evalGsResidualAff Rc rR Zc rZ).sub (Aff2.scale (1 / 30) ⟨Rc, rR, 0, 0⟩)).hi : ℝ) ≤ 0 := by
    dsimp [Rc, Zc, rR, rZ]; exact_mod_cast hcell.1
  have hlo_ge0 : (0 : ℝ) ≤ (((evalGsResidualAff Rc rR Zc rZ).add (Aff2.scale (1 / 30) ⟨Rc, rR, 0, 0⟩)).lo : ℝ) := by
    dsimp [Rc, Zc, rR, rZ]; exact_mod_cast hcell.2
  have hup_val : gsPinnResidual R' Z' - (1 / 30 : ℝ) * R' ≤ 0 := by
    have h1 := le_trans hup_r hup_le0
    push_cast at h1; linarith
  have hlo_val : 0 ≤ gsPinnResidual R' Z' + (1 / 30 : ℝ) * R' := by
    have h1 := le_trans hlo_ge0 hlo_r
    push_cast at h1; linarith
  exact abs_le.mpr ⟨by linarith, by linarith⟩

-- ============================================================================
-- 4. Flagship Theorems: Global L∞ Error Bound & Certified Outward Shafranov Shift
-- ============================================================================

/-- **Flagship Tokamak Grad–Shafranov Theorem**:
For *every* true `C^{2,2}` solution `Ψ_true` of the toroidal Grad–Shafranov equation
`-R ∂_RR Ψ + ∂_R Ψ - R ∂_ZZ Ψ = R · S(R, Z)` with conducting-wall BCs `Ψ = 0` on
`∂([1, 2] × [-1/2, 1/2])`, our trained `2→8→1` ReLU³ PINN satisfies:
`|gsPinn R Z - Ψ_true R Z| ≤ (1/60)(1/4 - Z²) ≤ 1/240 = 0.004167` (**2.11% of peak**!). -/
theorem gsPinn_true_solution_error_bound
    {v v_R v_RR v_Z v_ZZ : ℝ → ℝ → ℝ}
    (hv_cont : ContinuousOn (fun p : ℝ × ℝ => v p.1 p.2)
      (Set.Icc (1 : ℝ) 2 ×ˢ Set.Icc (-1 / 2 : ℝ) (1 / 2)))
    (hbR1 : ∀ Z ∈ Set.Icc (-1 / 2 : ℝ) (1 / 2), v 1 Z = 0)
    (hbR2 : ∀ Z ∈ Set.Icc (-1 / 2 : ℝ) (1 / 2), v 2 Z = 0)
    (hbZlo : ∀ R ∈ Set.Icc (1 : ℝ) 2, v R (-1 / 2) = 0)
    (hbZhi : ∀ R ∈ Set.Icc (1 : ℝ) 2, v R (1 / 2) = 0)
    (hvdR : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      HasDerivAt (fun r => v r Z) (v_R R Z) R)
    (hvdRR : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      HasDerivAt (fun r => v_R r Z) (v_RR R Z) R)
    (hvdZ : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      HasDerivAt (fun z => v R z) (v_Z R Z) Z)
    (hvdZZ : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      HasDerivAt (fun z => v_Z R z) (v_ZZ R Z) Z)
    (hv_pde : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      -R * v_RR R Z + v_R R Z - R * v_ZZ R Z - R * gsSource R Z = 0) :
    ∀ R ∈ Set.Icc (1 : ℝ) 2, ∀ Z ∈ Set.Icc (-1 / 2 : ℝ) (1 / 2),
      |gsPinn R Z - v R Z| ≤ (1 / 60 : ℝ) * (1 / 4 - Z ^ 2) ∧
      |gsPinn R Z - v R Z| ≤ (1 / 240 : ℝ) := by
  have h := gradShafranov_barrier_error_bound (ε := 1 / 30) (by norm_num)
    gsPinn_continuous.continuousOn hv_cont
    (fun Z hZ => by unfold gsPinn; rw [hbR1 Z hZ]; ring)
    (fun Z hZ => by unfold gsPinn; rw [hbR2 Z hZ]; ring)
    (fun R hR => by unfold gsPinn; rw [hbZlo R hR]; norm_num)
    (fun R hR => by unfold gsPinn; rw [hbZhi R hR]; norm_num)
    (fun R _ Z _ => gsPinn_hasDerivAt_R R Z)
    (fun R _ Z _ => gsPinnDR_hasDerivAt_R R Z)
    (fun R _ Z _ => gsPinn_hasDerivAt_Z R Z)
    (fun R _ Z _ => gsPinnDZ_hasDerivAt_Z R Z)
    hvdR hvdRR hvdZ hvdZZ
    (fun R hR Z hZ => gsPinn_residual_bound (le_of_lt hR.1) (le_of_lt hR.2)
      (le_of_lt hZ.1) (le_of_lt hZ.2))
    hv_pde
  intro R hR Z hZ
  have hRZ := h R hR Z hZ
  exact ⟨by linarith [hRZ.1], by linarith [hRZ.2]⟩

/-- **Certified Outward Shafranov Shift of the Unknown True Solution**:
For *every* true `C^{2,2}` solution `Ψ_true` of the toroidal Grad–Shafranov PDE,
the outboard midplane flux at `R = 1.6` strictly exceeds the inboard midplane flux at `R = 1.4`
(symmetric points around the geometric center `R₀ = 1.5`):
`Ψ_true(8/5, 0) > Ψ_true(7/5, 0)`. -/
theorem gsPinn_true_shafranov_shift
    {v v_R v_RR v_Z v_ZZ : ℝ → ℝ → ℝ}
    (hv_cont : ContinuousOn (fun p : ℝ × ℝ => v p.1 p.2)
      (Set.Icc (1 : ℝ) 2 ×ˢ Set.Icc (-1 / 2 : ℝ) (1 / 2)))
    (hbR1 : ∀ Z ∈ Set.Icc (-1 / 2 : ℝ) (1 / 2), v 1 Z = 0)
    (hbR2 : ∀ Z ∈ Set.Icc (-1 / 2 : ℝ) (1 / 2), v 2 Z = 0)
    (hbZlo : ∀ R ∈ Set.Icc (1 : ℝ) 2, v R (-1 / 2) = 0)
    (hbZhi : ∀ R ∈ Set.Icc (1 : ℝ) 2, v R (1 / 2) = 0)
    (hvdR : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      HasDerivAt (fun r => v r Z) (v_R R Z) R)
    (hvdRR : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      HasDerivAt (fun r => v_R r Z) (v_RR R Z) R)
    (hvdZ : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      HasDerivAt (fun z => v R z) (v_Z R Z) Z)
    (hvdZZ : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      HasDerivAt (fun z => v_Z R z) (v_ZZ R Z) Z)
    (hv_pde : ∀ R ∈ Set.Ioo (1 : ℝ) 2, ∀ Z ∈ Set.Ioo (-1 / 2 : ℝ) (1 / 2),
      -R * v_RR R Z + v_R R Z - R * v_ZZ R Z - R * gsSource R Z = 0) :
    v (7 / 5) 0 < v (8 / 5) 0 := by
  have herr := gsPinn_true_solution_error_bound hv_cont hbR1 hbR2 hbZlo hbZhi
    hvdR hvdRR hvdZ hvdZZ hv_pde
  have h1 := (abs_le.mp (herr (7 / 5) (by constructor <;> norm_num) 0 (by constructor <;> norm_num)).2)
  have h2 := (abs_le.mp (herr (8 / 5) (by constructor <;> norm_num) 0 (by constructor <;> norm_num)).2)
  have hpinn_shift : gsPinn (7 / 5) 0 + (1 / 100 : ℝ) < gsPinn (8 / 5) 0 := by
    unfold gsPinn gsCore gsNeurons gsB2
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
    norm_num
  linarith

end Noether.Library.GradShafranov

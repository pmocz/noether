import Noether.Library.Pinn

/-!
# Certified 2D Anisotropic Elliptic PINN: First-Order Affine Arithmetic & Barrier Maximum Principle

Extends `Noether.Library.Pinn` to a genuinely 2D, anisotropic, non-separable
elliptic PDE on the unit square `[0, 1]²`:

$$-\partial_{xx} u(x, y) - 2\,\partial_{yy} u(x, y) + 4\,u(x, y) = f(x, y), \qquad u|_{\partial([0, 1]^2)} = 0$$

with non-separable source
$f(x, y) = 16\,x(1-x)\,y(1-y)\bigl(1 + x(1-x) + 2\,y(1-y)\bigr)$.

1. **Barrier-Function 2D Elliptic Maximum Principle (`elliptic2D_barrier_error_bound`)**:
   Compares $e = u_\theta - u_{\mathrm{true}}$ against the quadratic barrier
   $B(x, y) = \frac{1}{4} y(1 - y)$ (which satisfies $-B_{xx} - 2 B_{yy} + 4 B = 1 + y(1-y) \ge 1$
   and $0 \le B \le \frac{1}{16}$), sharpening the global error bound from $\varepsilon / 4$ to
   $$|u_\theta(x, y) - u_{\mathrm{true}}(x, y)| \le \frac{\varepsilon}{4}\,y(1-y) \le \frac{\varepsilon}{16}.$$
2. **Sound First-Order 2D Affine Arithmetic (`Aff2`)**:
   Tracks exact linear correlations $c + g_x \xi + g_y \eta \pm e$ ($\xi, \eta \in [-1, 1]$)
   across each cell, reducing interval over-approximation from $O(h)$ to $O(h^2)$ and
   tightening the certified 576-cell (`24 × 24`) PDE residual bound from `3/20` (`0.15`) to
   **`1/80` (`0.0125`)** — within 1.4× of the true max residual `0.0087`!
3. **Trained 2D `ReLU³` PINN (`elliptic2DPinn`)**:
   * Exact 4-edge Dirichlet BCs and 2D reflection symmetries,
   * Certified global positivity & ceiling `0 ≤ u_θ(x, y) ≤ 1/16`,
   * Certified global 2D PDE residual `|-∂_xx u_θ - 2 ∂_yy u_θ + 4 u_θ - f| ≤ 1/80 = 0.0125`,
   * Certified global `L∞` error bound `|u_θ(x, y) - u_true(x, y)| ≤ 1/1280 = 0.00078125`
     (**1.5% of peak**) against *every* true `C^{2,2}` solution of the 2D PDE.
-/

namespace Noether.Library.Pinn2D

open Noether.Library.Pinn

-- ============================================================================
-- 1. 2D Anisotropic Elliptic Maximum Principle + Quadratic Barrier
-- ============================================================================

/-- One-sided 2D elliptic comparison: if `e ≤ 0` on all 4 edges of `[0, 1]²` and
`-a e_xx - b e_yy + κ e ≤ ε` on `(0, 1)²` with `a, b, κ > 0` and `ε ≥ 0`, then
`e(x, y) ≤ ε / κ` everywhere on `[0, 1]²`. -/
private theorem elliptic2D_upper_bound
    {a b κ ε : ℝ} (ha : 0 < a) (hb : 0 < b) (hκ : 0 < κ) (hε : 0 ≤ ε)
    {e e_x e_xx e_y e_yy : ℝ → ℝ → ℝ}
    (hcont : ContinuousOn (fun p : ℝ × ℝ => e p.1 p.2) (Set.Icc 0 1 ×ˢ Set.Icc 0 1))
    (hbx0 : ∀ y ∈ Set.Icc (0 : ℝ) 1, e 0 y ≤ 0)
    (hbx1 : ∀ y ∈ Set.Icc (0 : ℝ) 1, e 1 y ≤ 0)
    (hby0 : ∀ x ∈ Set.Icc (0 : ℝ) 1, e x 0 ≤ 0)
    (hby1 : ∀ x ∈ Set.Icc (0 : ℝ) 1, e x 1 ≤ 0)
    (hdx : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ y ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt (fun s => e s y) (e_x x y) x)
    (hdxx : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ y ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt (fun s => e_x s y) (e_xx x y) x)
    (hdy : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ y ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt (fun t => e x t) (e_y x y) y)
    (hdyy : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ y ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt (fun t => e_y x t) (e_yy x y) y)
    (hpde : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ y ∈ Set.Ioo (0 : ℝ) 1, -a * e_xx x y - b * e_yy x y + κ * e x y ≤ ε) :
    ∀ x ∈ Set.Icc (0 : ℝ) 1, ∀ y ∈ Set.Icc (0 : ℝ) 1, e x y ≤ ε / κ := by
  intro x hx y hy
  let S : Set (ℝ × ℝ) := Set.Icc 0 1 ×ˢ Set.Icc 0 1
  have hS_comp : IsCompact S := isCompact_Icc.prod isCompact_Icc
  have hS_ne : S.Nonempty := ⟨(0, 0), ⟨le_rfl, zero_le_one⟩, ⟨le_rfl, zero_le_one⟩⟩
  obtain ⟨⟨x₀, y₀⟩, hmem, hmax⟩ := hS_comp.exists_isMaxOn hS_ne hcont
  have htop : e x₀ y₀ ≤ ε / κ := by
    by_cases hx0 : x₀ = 0
    · subst hx0; exact le_trans (hbx0 y₀ hmem.2) (div_nonneg hε (le_of_lt hκ))
    · by_cases hx1 : x₀ = 1
      · subst hx1; exact le_trans (hbx1 y₀ hmem.2) (div_nonneg hε (le_of_lt hκ))
      · by_cases hy0 : y₀ = 0
        · subst hy0; exact le_trans (hby0 x₀ hmem.1) (div_nonneg hε (le_of_lt hκ))
        · by_cases hy1 : y₀ = 1
          · subst hy1; exact le_trans (hby1 x₀ hmem.1) (div_nonneg hε (le_of_lt hκ))
          · have hx₀_oo : x₀ ∈ Set.Ioo (0 : ℝ) 1 :=
              ⟨lt_of_le_of_ne hmem.1.1 (Ne.symm hx0), lt_of_le_of_ne hmem.1.2 hx1⟩
            have hy₀_oo : y₀ ∈ Set.Ioo (0 : ℝ) 1 :=
              ⟨lt_of_le_of_ne hmem.2.1 (Ne.symm hy0), lt_of_le_of_ne hmem.2.2 hy1⟩
            have hloc_x : IsLocalMax (fun s => e s y₀) x₀ := by
              filter_upwards [Ioo_mem_nhds hx₀_oo.1 hx₀_oo.2] with s hs
              exact hmax (⟨⟨le_of_lt hs.1, le_of_lt hs.2⟩, hmem.2⟩ : (s, y₀) ∈ S)
            have hdx_ev : ∀ᶠ s in nhds x₀, HasDerivAt (fun r => e r y₀) (e_x s y₀) s := by
              filter_upwards [Ioo_mem_nhds hx₀_oo.1 hx₀_oo.2] with s hs
              exact hdx s hs y₀ hy₀_oo
            have hexx : e_xx x₀ y₀ ≤ 0 :=
              second_deriv_nonpos_of_isLocalMax hloc_x hdx_ev (hdxx x₀ hx₀_oo y₀ hy₀_oo)
            have hloc_y : IsLocalMax (fun t => e x₀ t) y₀ := by
              filter_upwards [Ioo_mem_nhds hy₀_oo.1 hy₀_oo.2] with t ht
              exact hmax (⟨hmem.1, ⟨le_of_lt ht.1, le_of_lt ht.2⟩⟩ : (x₀, t) ∈ S)
            have hdy_ev : ∀ᶠ t in nhds y₀, HasDerivAt (fun r => e x₀ r) (e_y x₀ t) t := by
              filter_upwards [Ioo_mem_nhds hy₀_oo.1 hy₀_oo.2] with t ht
              exact hdy x₀ hx₀_oo t ht
            have heyy : e_yy x₀ y₀ ≤ 0 :=
              second_deriv_nonpos_of_isLocalMax hloc_y hdy_ev (hdyy x₀ hx₀_oo y₀ hy₀_oo)
            have hp := hpde x₀ hx₀_oo y₀ hy₀_oo
            have hκe : κ * e x₀ y₀ ≤ ε := by nlinarith
            exact (le_div_iff₀ hκ).mpr (by linarith)
  exact le_trans (hmax (⟨hx, hy⟩ : (x, y) ∈ S)) htop

/-- **Barrier-Function 2D Elliptic Maximum Principle (4× sharper bound).**
For `-u_xx - 2 u_yy + 4 u = f` on `[0, 1]²`, comparing `e = u - v` against the
barrier `B(x, y) = (1/4) y(1 - y)` (which satisfies `-B_xx - 2 B_yy + 4 B = 1 + y(1-y) ≥ 1`
and `0 ≤ B ≤ 1/16`) yields:
`∀ x ∈ [0, 1], ∀ y ∈ [0, 1], |u(x, y) - v(x, y)| ≤ (ε / 4) * y * (1 - y) ≤ ε / 16`. -/
theorem elliptic2D_barrier_error_bound
    {ε : ℝ} (hε : 0 ≤ ε)
    {f u u_x u_xx u_y u_yy v v_x v_xx v_y v_yy : ℝ → ℝ → ℝ}
    (hu_cont : ContinuousOn (fun p : ℝ × ℝ => u p.1 p.2) (Set.Icc 0 1 ×ˢ Set.Icc 0 1))
    (hv_cont : ContinuousOn (fun p : ℝ × ℝ => v p.1 p.2) (Set.Icc 0 1 ×ˢ Set.Icc 0 1))
    (hbx0 : ∀ y ∈ Set.Icc (0 : ℝ) 1, u 0 y = v 0 y)
    (hbx1 : ∀ y ∈ Set.Icc (0 : ℝ) 1, u 1 y = v 1 y)
    (hby0 : ∀ x ∈ Set.Icc (0 : ℝ) 1, u x 0 = v x 0)
    (hby1 : ∀ x ∈ Set.Icc (0 : ℝ) 1, u x 1 = v x 1)
    (hudx : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ y ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt (fun s => u s y) (u_x x y) x)
    (hudxx : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ y ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt (fun s => u_x s y) (u_xx x y) x)
    (hudy : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ y ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt (fun t => u x t) (u_y x y) y)
    (hudyy : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ y ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt (fun t => u_y x t) (u_yy x y) y)
    (hvdx : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ y ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt (fun s => v s y) (v_x x y) x)
    (hvdxx : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ y ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt (fun s => v_x s y) (v_xx x y) x)
    (hvdy : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ y ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt (fun t => v x t) (v_y x y) y)
    (hvdyy : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ y ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt (fun t => v_y x t) (v_yy x y) y)
    (hu_res : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ y ∈ Set.Ioo (0 : ℝ) 1,
      |-1 * u_xx x y - 2 * u_yy x y + 4 * u x y - f x y| ≤ ε)
    (hv_pde : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ y ∈ Set.Ioo (0 : ℝ) 1,
      -1 * v_xx x y - 2 * v_yy x y + 4 * v x y - f x y = 0) :
    ∀ x ∈ Set.Icc (0 : ℝ) 1, ∀ y ∈ Set.Icc (0 : ℝ) 1,
      |u x y - v x y| ≤ (ε / 4) * (y * (1 - y)) ∧ |u x y - v x y| ≤ ε / 16 := by
  have hB_cont : ContinuousOn (fun p : ℝ × ℝ => (ε / 4) * (p.2 * (1 - p.2))) (Set.Icc 0 1 ×ˢ Set.Icc 0 1) := by
    fun_prop
  have hB_dy : ∀ y : ℝ, HasDerivAt (fun t : ℝ => (ε / 4) * (t * (1 - t))) ((ε / 4) * (1 - 2 * y)) y := by
    intro y
    have h1 : HasDerivAt (fun t : ℝ => 1 - t) (-1) y := by
      have := (hasDerivAt_const y (1 : ℝ)).sub (hasDerivAt_id' y)
      convert this using 1; norm_num
    have h2 := ((hasDerivAt_id' y).mul h1).const_mul (ε / 4)
    convert h2 using 1; ring
  have hB_dyy : ∀ y : ℝ, HasDerivAt (fun t : ℝ => (ε / 4) * (1 - 2 * t)) (-(ε / 2)) y := by
    intro y
    have h1 : HasDerivAt (fun t : ℝ => 1 - 2 * t) (-2) y := by
      have := (hasDerivAt_const y (1 : ℝ)).sub ((hasDerivAt_id' y).const_mul (2 : ℝ))
      convert this using 1; norm_num
    have h2 := h1.const_mul (ε / 4)
    convert h2 using 1; ring
  intro x hx y hy
  have hup : u x y - v x y - (ε / 4) * (y * (1 - y)) ≤ 0 / 4 :=
    elliptic2D_upper_bound (a := 1) (b := 2) (κ := 4) (ε := 0)
      (by norm_num) (by norm_num) (by norm_num) le_rfl
      (e := fun r s => u r s - v r s - (ε / 4) * (s * (1 - s)))
      (e_x := fun r s => u_x r s - v_x r s)
      (e_xx := fun r s => u_xx r s - v_xx r s)
      (e_y := fun r s => u_y r s - v_y r s - (ε / 4) * (1 - 2 * s))
      (e_yy := fun r s => u_yy r s - v_yy r s - (-(ε / 2)))
      ((hu_cont.sub hv_cont).sub hB_cont)
      (fun r hr => by rw [hbx0 r hr]; have : 0 ≤ r * (1 - r) := mul_nonneg hr.1 (by linarith [hr.2]); nlinarith)
      (fun r hr => by rw [hbx1 r hr]; have : 0 ≤ r * (1 - r) := mul_nonneg hr.1 (by linarith [hr.2]); nlinarith)
      (fun r hr => by rw [hby0 r hr]; norm_num)
      (fun r hr => by rw [hby1 r hr]; norm_num)
      (fun r hr s hs => ((hudx r hr s hs).sub (hvdx r hr s hs)).sub_const _)
      (fun r hr s hs => (hudxx r hr s hs).sub (hvdxx r hr s hs))
      (fun r hr s hs => ((hudy r hr s hs).sub (hvdy r hr s hs)).sub (hB_dy s))
      (fun r hr s hs => ((hudyy r hr s hs).sub (hvdyy r hr s hs)).sub (hB_dyy s))
      (fun r hr s hs => by
        have h1 := (abs_le.mp (hu_res r hr s hs)).2
        have h2 := hv_pde r hr s hs
        have hsy : 0 ≤ s * (1 - s) := by nlinarith [hs.1, hs.2]
        nlinarith)
      x hx y hy
  have hlo : v x y - u x y - (ε / 4) * (y * (1 - y)) ≤ 0 / 4 :=
    elliptic2D_upper_bound (a := 1) (b := 2) (κ := 4) (ε := 0)
      (by norm_num) (by norm_num) (by norm_num) le_rfl
      (e := fun r s => v r s - u r s - (ε / 4) * (s * (1 - s)))
      (e_x := fun r s => v_x r s - u_x r s)
      (e_xx := fun r s => v_xx r s - u_xx r s)
      (e_y := fun r s => v_y r s - u_y r s - (ε / 4) * (1 - 2 * s))
      (e_yy := fun r s => v_yy r s - u_yy r s - (-(ε / 2)))
      ((hv_cont.sub hu_cont).sub hB_cont)
      (fun r hr => by rw [hbx0 r hr]; have : 0 ≤ r * (1 - r) := mul_nonneg hr.1 (by linarith [hr.2]); nlinarith)
      (fun r hr => by rw [hbx1 r hr]; have : 0 ≤ r * (1 - r) := mul_nonneg hr.1 (by linarith [hr.2]); nlinarith)
      (fun r hr => by rw [hby0 r hr]; norm_num)
      (fun r hr => by rw [hby1 r hr]; norm_num)
      (fun r hr s hs => ((hvdx r hr s hs).sub (hudx r hr s hs)).sub_const _)
      (fun r hr s hs => (hvdxx r hr s hs).sub (hudxx r hr s hs))
      (fun r hr s hs => ((hvdy r hr s hs).sub (hudy r hr s hs)).sub (hB_dy s))
      (fun r hr s hs => ((hvdyy r hr s hs).sub (hudyy r hr s hs)).sub (hB_dyy s))
      (fun r hr s hs => by
        have h1 := (abs_le.mp (hu_res r hr s hs)).1
        have h2 := hv_pde r hr s hs
        have hsy : 0 ≤ s * (1 - s) := by nlinarith [hs.1, hs.2]
        nlinarith)
      x hx y hy
  have habs : |u x y - v x y| ≤ (ε / 4) * (y * (1 - y)) :=
    abs_le.mpr ⟨by linarith, by linarith⟩
  have hpy : y * (1 - y) ≤ 1 / 4 := by nlinarith [sq_nonneg (y - 1 / 2)]
  exact ⟨habs, le_trans habs (by nlinarith)⟩

-- ============================================================================
-- 2. Sound First-Order 2D Affine Arithmetic (Aff2)
-- ============================================================================

/-- First-order 2D affine form `c + gx * ξ + gy * η ± e` for `ξ, η ∈ [-1, 1]`. -/
structure Aff2 where
  c : ℚ
  gx : ℚ
  gy : ℚ
  e : ℚ
  deriving Repr, DecidableEq

/-- Real membership in a 2D affine form at normalized cell coordinates `(ξ, η)`. -/
def Aff2.mem (ξ η v : ℝ) (a : Aff2) : Prop :=
  |v - ((a.c : ℝ) + (a.gx : ℝ) * ξ + (a.gy : ℝ) * η)| ≤ (a.e : ℝ)

def Aff2.rad (a : Aff2) : ℚ := |a.gx| + |a.gy| + a.e

def Aff2.lo (a : Aff2) : ℚ := a.c - a.rad
def Aff2.hi (a : Aff2) : ℚ := a.c + a.rad

def Aff2.const (c : ℚ) : Aff2 := ⟨c, 0, 0, 0⟩

def Aff2.add (a b : Aff2) : Aff2 := ⟨a.c + b.c, a.gx + b.gx, a.gy + b.gy, a.e + b.e⟩

def Aff2.sub (a b : Aff2) : Aff2 := ⟨a.c - b.c, a.gx - b.gx, a.gy - b.gy, a.e + b.e⟩

def Aff2.scale (s : ℚ) (a : Aff2) : Aff2 := ⟨s * a.c, s * a.gx, s * a.gy, |s| * a.e⟩

def Aff2.mul (a b : Aff2) : Aff2 :=
  ⟨ a.c * b.c
  , a.c * b.gx + b.c * a.gx
  , a.c * b.gy + b.c * a.gy
  , |a.c| * b.e + |b.c| * a.e + a.rad * b.rad ⟩

def Aff2.relu1 (a : Aff2) : Aff2 :=
  let lo := a.lo
  let hi := a.hi
  if hi ≤ 0 then ⟨0, 0, 0, 0⟩
  else if 0 ≤ lo then a
  else
    let lam := hi / (hi - lo)
    let mu := (-lo * hi) / (2 * (hi - lo))
    ⟨lam * a.c + mu, lam * a.gx, lam * a.gy, lam * a.e + mu⟩

def Aff2.relu2 (a : Aff2) : Aff2 :=
  let lo := a.lo
  let hi := a.hi
  if hi ≤ 0 then ⟨0, 0, 0, 0⟩
  else if 0 ≤ lo then a.mul a
  else
    let mid := (hi * hi) / 2
    ⟨mid, 0, 0, mid⟩

def Aff2.relu3 (a : Aff2) : Aff2 :=
  let lo := a.lo
  let hi := a.hi
  if hi ≤ 0 then ⟨0, 0, 0, 0⟩
  else if 0 ≤ lo then a.mul (a.mul a)
  else
    let mid := (hi * hi * hi) / 2
    ⟨mid, 0, 0, mid⟩

lemma Aff2.mem_range {ξ η v : ℝ} {a : Aff2}
    (hξ : |ξ| ≤ 1) (hη : |η| ≤ 1) (ha : a.mem ξ η v) :
    (a.lo : ℝ) ≤ v ∧ v ≤ (a.hi : ℝ) := by
  have h1 : |v - (a.c : ℝ)| ≤ (a.rad : ℝ) := by
    have hlin : |(a.gx : ℝ) * ξ + (a.gy : ℝ) * η| ≤ |(a.gx : ℝ)| + |(a.gy : ℝ)| := by
      calc |(a.gx : ℝ) * ξ + (a.gy : ℝ) * η|
          ≤ |(a.gx : ℝ) * ξ| + |(a.gy : ℝ) * η| := abs_add_le _ _
        _ = |(a.gx : ℝ)| * |ξ| + |(a.gy : ℝ)| * |η| := by rw [abs_mul, abs_mul]
        _ ≤ |(a.gx : ℝ)| * 1 + |(a.gy : ℝ)| * 1 :=
            add_le_add (mul_le_mul_of_nonneg_left hξ (abs_nonneg _))
                       (mul_le_mul_of_nonneg_left hη (abs_nonneg _))
        _ = |(a.gx : ℝ)| + |(a.gy : ℝ)| := by ring
    have htri : |v - (a.c : ℝ)| ≤ |v - ((a.c : ℝ) + (a.gx : ℝ) * ξ + (a.gy : ℝ) * η)| +
        |(a.gx : ℝ) * ξ + (a.gy : ℝ) * η| := by
      have : v - (a.c : ℝ) = (v - ((a.c : ℝ) + (a.gx : ℝ) * ξ + (a.gy : ℝ) * η)) +
          ((a.gx : ℝ) * ξ + (a.gy : ℝ) * η) := by ring
      rw [this]; exact abs_add_le _ _
    unfold Aff2.mem at ha
    simp only [Aff2.rad, Rat.cast_add, Rat.cast_abs]
    linarith [ha, hlin, htri]
  simp only [Aff2.lo, Aff2.hi, Rat.cast_sub, Rat.cast_add]
  have h2 := abs_le.mp h1
  exact ⟨by linarith, by linarith⟩

lemma Aff2.mem_const (ξ η : ℝ) (c : ℚ) : (Aff2.const c).mem ξ η (c : ℝ) := by
  simp [Aff2.mem, Aff2.const]

lemma Aff2.mem_add {ξ η u v : ℝ} {a b : Aff2}
    (ha : a.mem ξ η u) (hb : b.mem ξ η v) : (a.add b).mem ξ η (u + v) := by
  unfold Aff2.mem Aff2.add
  simp only [Rat.cast_add]
  have heq : u + v - ((a.c : ℝ) + (b.c : ℝ) + ((a.gx : ℝ) + (b.gx : ℝ)) * ξ + ((a.gy : ℝ) + (b.gy : ℝ)) * η) =
      (u - ((a.c : ℝ) + (a.gx : ℝ) * ξ + (a.gy : ℝ) * η)) +
      (v - ((b.c : ℝ) + (b.gx : ℝ) * ξ + (b.gy : ℝ) * η)) := by ring
  rw [heq]
  exact le_trans (abs_add_le _ _) (add_le_add ha hb)

lemma Aff2.mem_sub {ξ η u v : ℝ} {a b : Aff2}
    (ha : a.mem ξ η u) (hb : b.mem ξ η v) : (a.sub b).mem ξ η (u - v) := by
  unfold Aff2.mem Aff2.sub
  simp only [Rat.cast_sub, Rat.cast_add]
  have heq : u - v - ((a.c : ℝ) - (b.c : ℝ) + ((a.gx : ℝ) - (b.gx : ℝ)) * ξ + ((a.gy : ℝ) - (b.gy : ℝ)) * η) =
      (u - ((a.c : ℝ) + (a.gx : ℝ) * ξ + (a.gy : ℝ) * η)) -
      (v - ((b.c : ℝ) + (b.gx : ℝ) * ξ + (b.gy : ℝ) * η)) := by ring
  rw [heq]
  exact le_trans (abs_sub _ _) (add_le_add ha hb)

lemma Aff2.mem_scale (s : ℚ) {ξ η v : ℝ} {a : Aff2}
    (ha : a.mem ξ η v) : (Aff2.scale s a).mem ξ η ((s : ℝ) * v) := by
  unfold Aff2.mem Aff2.scale
  simp only [Rat.cast_mul, Rat.cast_abs]
  have heq : (s : ℝ) * v - ((s : ℝ) * (a.c : ℝ) + (s : ℝ) * (a.gx : ℝ) * ξ + (s : ℝ) * (a.gy : ℝ) * η) =
      (s : ℝ) * (v - ((a.c : ℝ) + (a.gx : ℝ) * ξ + (a.gy : ℝ) * η)) := by ring
  rw [heq, abs_mul]
  exact mul_le_mul_of_nonneg_left ha (abs_nonneg _)

lemma Aff2.mem_mul {ξ η u v : ℝ} {a b : Aff2}
    (hξ : |ξ| ≤ 1) (hη : |η| ≤ 1) (ha : a.mem ξ η u) (hb : b.mem ξ η v) :
    (a.mul b).mem ξ η (u * v) := by
  have hra : |u - (a.c : ℝ)| ≤ (a.rad : ℝ) := by
    have hr := a.mem_range hξ hη ha
    simp only [Aff2.lo, Aff2.hi, Rat.cast_sub, Rat.cast_add] at hr
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  have hrb : |v - (b.c : ℝ)| ≤ (b.rad : ℝ) := by
    have hr := b.mem_range hξ hη hb
    simp only [Aff2.lo, Aff2.hi, Rat.cast_sub, Rat.cast_add] at hr
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  set δa := u - ((a.c : ℝ) + (a.gx : ℝ) * ξ + (a.gy : ℝ) * η)
  set δb := v - ((b.c : ℝ) + (b.gx : ℝ) * ξ + (b.gy : ℝ) * η)
  have hid : u * v - ((a.c : ℝ) * (b.c : ℝ) + ((a.c : ℝ) * (b.gx : ℝ) + (b.c : ℝ) * (a.gx : ℝ)) * ξ +
      ((a.c : ℝ) * (b.gy : ℝ) + (b.c : ℝ) * (a.gy : ℝ)) * η) =
      (a.c : ℝ) * δb + (b.c : ℝ) * δa + (u - (a.c : ℝ)) * (v - (b.c : ℝ)) := by
    dsimp [δa, δb]; ring
  unfold Aff2.mem Aff2.mul
  simp only [Rat.cast_add, Rat.cast_mul, Rat.cast_abs]
  rw [hid]
  have h1a := abs_add_le ((a.c : ℝ) * δb + (b.c : ℝ) * δa) ((u - (a.c : ℝ)) * (v - (b.c : ℝ)))
  have h1b := abs_add_le ((a.c : ℝ) * δb) ((b.c : ℝ) * δa)
  rw [abs_mul] at h1a
  rw [abs_mul, abs_mul] at h1b
  have h2 : |(a.c : ℝ)| * |δb| ≤ |(a.c : ℝ)| * (b.e : ℝ) := mul_le_mul_of_nonneg_left hb (abs_nonneg _)
  have h3 : |(b.c : ℝ)| * |δa| ≤ |(b.c : ℝ)| * (a.e : ℝ) := mul_le_mul_of_nonneg_left ha (abs_nonneg _)
  have h4 : |u - (a.c : ℝ)| * |v - (b.c : ℝ)| ≤ (a.rad : ℝ) * (b.rad : ℝ) :=
    mul_le_mul hra hrb (abs_nonneg _) (le_trans (abs_nonneg _) hra)
  linarith

lemma Aff2.mem_relu1 {ξ η v : ℝ} {a : Aff2}
    (hξ : |ξ| ≤ 1) (hη : |η| ≤ 1) (ha : a.mem ξ η v) :
    (a.relu1).mem ξ η (max v 0) := by
  have hr := a.mem_range hξ hη ha
  unfold Aff2.relu1
  dsimp only
  split_ifs with hhi hlo
  · have hv : v ≤ 0 := le_trans hr.2 (by exact_mod_cast hhi)
    simp [Aff2.mem, max_eq_right hv]
  · have hv : 0 ≤ v := le_trans (by exact_mod_cast hlo) hr.1
    simpa [max_eq_left hv] using ha
  · have hhi_pos : (0 : ℝ) < (a.hi : ℝ) := by
      have : (0 : ℚ) < a.hi := lt_of_not_ge hhi
      exact_mod_cast this
    have hlo_neg : (a.lo : ℝ) < 0 := by
      have : a.lo < (0 : ℚ) := lt_of_not_ge hlo
      exact_mod_cast this
    have hden : (0 : ℝ) < (a.hi : ℝ) - (a.lo : ℝ) := by linarith
    set lam : ℝ := (a.hi : ℝ) / ((a.hi : ℝ) - (a.lo : ℝ))
    set mu : ℝ := (-(a.lo : ℝ) * (a.hi : ℝ)) / (2 * ((a.hi : ℝ) - (a.lo : ℝ)))
    have hlam_nn : 0 ≤ lam := div_nonneg (le_of_lt hhi_pos) (le_of_lt hden)
    -- Key ReLU chord inequality: |max v 0 - (lam * v + mu)| ≤ mu for v ∈ [lo, hi]
    have hchord : |max v 0 - (lam * v + mu)| ≤ mu := by
      rw [abs_le]
      have hsub1 : lam * v ≤ max v 0 := by
        rcases le_total v 0 with hv | hv
        · rw [max_eq_right hv]; exact mul_nonpos_of_nonneg_of_nonpos hlam_nn hv
        · rw [max_eq_left hv]
          have hlam_le1 : lam ≤ 1 := (div_le_one hden).mpr (by linarith)
          nlinarith
      have hsub2 : max v 0 - lam * v ≤ 2 * mu := by
        have h2mu : 2 * mu = (-(a.lo : ℝ) * (a.hi : ℝ)) / ((a.hi : ℝ) - (a.lo : ℝ)) := by
          dsimp [mu]; field_simp
        rw [h2mu]
        rcases le_total v 0 with hv | hv
        · rw [max_eq_right hv, zero_sub]
          have : -(lam * v) = ((a.hi : ℝ) * (-v)) / ((a.hi : ℝ) - (a.lo : ℝ)) := by dsimp [lam]; ring
          rw [this]
          exact div_le_div_of_nonneg_right (by nlinarith [hr.1]) (le_of_lt hden)
        · rw [max_eq_left hv]
          have : v - lam * v = (-(a.lo : ℝ) * v) / ((a.hi : ℝ) - (a.lo : ℝ)) := by
            dsimp [lam]; field_simp; ring
          rw [this]
          exact div_le_div_of_nonneg_right (by nlinarith [hr.2]) (le_of_lt hden)
      exact ⟨by linarith, by linarith⟩
    unfold Aff2.mem
    simp only [Rat.cast_add, Rat.cast_mul, Rat.cast_div, Rat.cast_sub, Rat.cast_neg, Rat.cast_ofNat]
    have hid : max v 0 - (lam * (a.c : ℝ) + mu + lam * (a.gx : ℝ) * ξ + lam * (a.gy : ℝ) * η) =
        (max v 0 - (lam * v + mu)) + lam * (v - ((a.c : ℝ) + (a.gx : ℝ) * ξ + (a.gy : ℝ) * η)) := by ring
    change |max v 0 - (lam * (a.c : ℝ) + mu + lam * (a.gx : ℝ) * ξ + lam * (a.gy : ℝ) * η)| ≤ lam * (a.e : ℝ) + mu
    rw [hid]
    have htri := abs_add_le (max v 0 - (lam * v + mu))
      (lam * (v - ((a.c : ℝ) + (a.gx : ℝ) * ξ + (a.gy : ℝ) * η)))
    rw [abs_mul, abs_of_nonneg hlam_nn] at htri
    have hlam_e := mul_le_mul_of_nonneg_left ha hlam_nn
    linarith

lemma Aff2.mem_relu2 {ξ η v : ℝ} {a : Aff2}
    (hξ : |ξ| ≤ 1) (hη : |η| ≤ 1) (ha : a.mem ξ η v) :
    (a.relu2).mem ξ η ((max v 0) ^ 2) := by
  have hr := a.mem_range hξ hη ha
  unfold Aff2.relu2
  dsimp only
  split_ifs with hhi hlo
  · have hv : v ≤ 0 := le_trans hr.2 (by exact_mod_cast hhi)
    simp [Aff2.mem, max_eq_right hv]
  · have hv : 0 ≤ v := le_trans (by exact_mod_cast hlo) hr.1
    simpa [max_eq_left hv, sq] using a.mem_mul hξ hη ha ha
  · have hhi_pos : (0 : ℝ) < (a.hi : ℝ) := by
      have : (0 : ℚ) < a.hi := lt_of_not_ge hhi
      exact_mod_cast this
    have hm_nn : 0 ≤ max v 0 := le_max_right _ _
    have hm_le : max v 0 ≤ (a.hi : ℝ) := max_le hr.2 (le_of_lt hhi_pos)
    have hsq_le : (max v 0) ^ 2 ≤ (a.hi : ℝ) ^ 2 := by nlinarith
    unfold Aff2.mem
    simp only [Rat.cast_div, Rat.cast_mul, Rat.cast_zero, Rat.cast_ofNat, zero_mul, add_zero]
    rw [abs_le]
    constructor <;> nlinarith [sq_nonneg (max v 0)]

lemma Aff2.mem_relu3 {ξ η v : ℝ} {a : Aff2}
    (hξ : |ξ| ≤ 1) (hη : |η| ≤ 1) (ha : a.mem ξ η v) :
    (a.relu3).mem ξ η ((max v 0) ^ 3) := by
  have hr := a.mem_range hξ hη ha
  unfold Aff2.relu3
  dsimp only
  split_ifs with hhi hlo
  · have hv : v ≤ 0 := le_trans hr.2 (by exact_mod_cast hhi)
    simp [Aff2.mem, max_eq_right hv]
  · have hv : 0 ≤ v := le_trans (by exact_mod_cast hlo) hr.1
    have hsq := a.mem_mul hξ hη ha ha
    have hcu := a.mem_mul hξ hη ha hsq
    have heq : v * (v * v) = (max v 0) ^ 3 := by rw [max_eq_left hv]; ring
    rwa [heq] at hcu
  · have hhi_pos : (0 : ℝ) < (a.hi : ℝ) := by
      have : (0 : ℚ) < a.hi := lt_of_not_ge hhi
      exact_mod_cast this
    have hm_nn : 0 ≤ max v 0 := le_max_right _ _
    have hm_le : max v 0 ≤ (a.hi : ℝ) := max_le hr.2 (le_of_lt hhi_pos)
    have hsq_le : (max v 0) ^ 2 ≤ (a.hi : ℝ) ^ 2 := by nlinarith
    have hcu_le : (max v 0) ^ 3 ≤ (a.hi : ℝ) ^ 3 := by nlinarith
    unfold Aff2.mem
    simp only [Rat.cast_div, Rat.cast_mul, Rat.cast_zero, Rat.cast_ofNat, zero_mul, add_zero]
    rw [abs_le]
    constructor <;> nlinarith [pow_nonneg hm_nn 3]

-- ============================================================================
-- 3. Trained 2D ReLU³ PINN & Exact Partial Derivatives
-- ============================================================================

/-- Exact dyadic-rational weights (`k / 1024`) of the JAX-trained `2→8→1` ReLU³ PINN.
6 of the 8 neurons genuinely switch active/inactive across `[0, 1]²`. -/
def pinn2DNeurons : List (ℚ × ℚ × ℚ × ℚ) :=
  [ ( 1026 / 1024,    30 / 1024,  -99 / 1024,   29 / 1024)
  , ( -922 / 1024,  1038 / 1024,   23 / 1024,    0 / 1024)
  , (  628 / 1024,   961 / 1024, -518 / 1024,    1 / 1024)
  , (  -97 / 1024,  -119 / 1024, 1101 / 1024,  526 / 1024)
  , (  564 / 1024, -1183 / 1024,  -69 / 1024,   -3 / 1024)
  , ( -827 / 1024,   937 / 1024, -395 / 1024,   -2 / 1024)
  , ( 1184 / 1024,     8 / 1024,   90 / 1024,  -18 / 1024)
  , ( -463 / 1024,  1148 / 1024, -478 / 1024,    1 / 1024)
  ]

def pinn2DB2 : ℚ := 200 / 1024

/-- Non-separable 2D source `f(x, y) = 16 x(1-x) y(1-y) (1 + x(1-x) + 2 y(1-y))`. -/
def elliptic2DSource (x y : ℝ) : ℝ :=
  16 * (x * (1 - x)) * (y * (1 - y)) * (1 + x * (1 - x) + 2 * (y * (1 - y)))

noncomputable def pinn2DCore (sx sy : ℝ) : ℝ :=
  (pinn2DB2 : ℝ) +
    (pinn2DNeurons.map fun p =>
      (p.2.2.2 : ℝ) * (max ((p.1 : ℝ) * sx + (p.2.1 : ℝ) * sy + (p.2.2.1 : ℝ)) 0) ^ 3).sum

noncomputable def pinn2DCoreDsx (sx sy : ℝ) : ℝ :=
  (pinn2DNeurons.map fun p =>
    3 * (p.2.2.2 : ℝ) * (p.1 : ℝ) *
      (max ((p.1 : ℝ) * sx + (p.2.1 : ℝ) * sy + (p.2.2.1 : ℝ)) 0) ^ 2).sum

noncomputable def pinn2DCoreDsy (sx sy : ℝ) : ℝ :=
  (pinn2DNeurons.map fun p =>
    3 * (p.2.2.2 : ℝ) * (p.2.1 : ℝ) *
      (max ((p.1 : ℝ) * sx + (p.2.1 : ℝ) * sy + (p.2.2.1 : ℝ)) 0) ^ 2).sum

noncomputable def pinn2DCoreDsxx (sx sy : ℝ) : ℝ :=
  (pinn2DNeurons.map fun p =>
    6 * (p.2.2.2 : ℝ) * (p.1 : ℝ) * (p.1 : ℝ) *
      max ((p.1 : ℝ) * sx + (p.2.1 : ℝ) * sy + (p.2.2.1 : ℝ)) 0).sum

noncomputable def pinn2DCoreDsyy (sx sy : ℝ) : ℝ :=
  (pinn2DNeurons.map fun p =>
    6 * (p.2.2.2 : ℝ) * (p.2.1 : ℝ) * (p.2.1 : ℝ) *
      max ((p.1 : ℝ) * sx + (p.2.1 : ℝ) * sy + (p.2.2.1 : ℝ)) 0).sum

/-- Trained boundary-hardened 2D ReLU³ PINN `u_θ(x, y)`. -/
noncomputable def elliptic2DPinn (x y : ℝ) : ℝ :=
  (x * (1 - x)) * (y * (1 - y)) * pinn2DCore ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2)

noncomputable def elliptic2DPinnDx (x y : ℝ) : ℝ :=
  (y * (1 - y)) * ((1 - 2 * x) * pinn2DCore ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2)
    + (x * (1 - x)) * (4 * (2 * x - 1) * pinn2DCoreDsx ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2)))

noncomputable def elliptic2DPinnDxx (x y : ℝ) : ℝ :=
  (y * (1 - y)) * (-2 * pinn2DCore ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2)
    + 2 * (1 - 2 * x) * (4 * (2 * x - 1) * pinn2DCoreDsx ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2))
    + (x * (1 - x)) * (8 * pinn2DCoreDsx ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2)
      + 16 * (2 * x - 1) ^ 2 * pinn2DCoreDsxx ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2)))

noncomputable def elliptic2DPinnDy (x y : ℝ) : ℝ :=
  (x * (1 - x)) * ((1 - 2 * y) * pinn2DCore ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2)
    + (y * (1 - y)) * (4 * (2 * y - 1) * pinn2DCoreDsy ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2)))

noncomputable def elliptic2DPinnDyy (x y : ℝ) : ℝ :=
  (x * (1 - x)) * (-2 * pinn2DCore ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2)
    + 2 * (1 - 2 * y) * (4 * (2 * y - 1) * pinn2DCoreDsy ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2))
    + (y * (1 - y)) * (8 * pinn2DCoreDsy ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2)
      + 16 * (2 * y - 1) ^ 2 * pinn2DCoreDsyy ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2)))

/-- Exact 2D anisotropic screened-Poisson residual `-u_xx - 2 u_yy + 4 u - f`. -/
noncomputable def elliptic2DPinnResidual (x y : ℝ) : ℝ :=
  -elliptic2DPinnDxx x y - 2 * elliptic2DPinnDyy x y + 4 * elliptic2DPinn x y - elliptic2DSource x y

-- Exact 4-edge Dirichlet BCs and 2D reflection symmetries:

theorem elliptic2DPinn_bc_x0 (y : ℝ) : elliptic2DPinn 0 y = 0 := by simp [elliptic2DPinn]
theorem elliptic2DPinn_bc_x1 (y : ℝ) : elliptic2DPinn 1 y = 0 := by simp [elliptic2DPinn]
theorem elliptic2DPinn_bc_y0 (x : ℝ) : elliptic2DPinn x 0 = 0 := by simp [elliptic2DPinn]
theorem elliptic2DPinn_bc_y1 (x : ℝ) : elliptic2DPinn x 1 = 0 := by simp [elliptic2DPinn]

theorem elliptic2DPinn_symm_x (x y : ℝ) : elliptic2DPinn (1 - x) y = elliptic2DPinn x y := by
  unfold elliptic2DPinn
  have hs : (2 * (1 - x) - 1) ^ 2 = (2 * x - 1) ^ 2 := by ring
  rw [hs]; ring

theorem elliptic2DPinn_symm_y (x y : ℝ) : elliptic2DPinn x (1 - y) = elliptic2DPinn x y := by
  unfold elliptic2DPinn
  have hs : (2 * (1 - y) - 1) ^ 2 = (2 * y - 1) ^ 2 := by ring
  rw [hs]; ring

theorem elliptic2DPinnResidual_symm_x (x y : ℝ) :
    elliptic2DPinnResidual (1 - x) y = elliptic2DPinnResidual x y := by
  unfold elliptic2DPinnResidual elliptic2DPinnDxx elliptic2DPinnDyy elliptic2DPinn elliptic2DSource
  have hs : (2 * (1 - x) - 1) ^ 2 = (2 * x - 1) ^ 2 := by ring
  rw [hs]; ring

theorem elliptic2DPinnResidual_symm_y (x y : ℝ) :
    elliptic2DPinnResidual x (1 - y) = elliptic2DPinnResidual x y := by
  unfold elliptic2DPinnResidual elliptic2DPinnDxx elliptic2DPinnDyy elliptic2DPinn elliptic2DSource
  have hs : (2 * (1 - y) - 1) ^ 2 = (2 * y - 1) ^ 2 := by ring
  rw [hs]; ring

-- Exact HasDerivAt proofs for all four partial derivatives (∂_x, ∂_xx, ∂_y, ∂_yy):

private lemma list_mul_sum2 {α : Type*} (c : ℝ) (l : List α) (f : α → ℝ) :
    c * (l.map f).sum = (l.map fun a => c * f a).sum := by
  induction l with
  | nil => simp
  | cons a tl ih => simp [mul_add, ih]

private lemma hasDerivAt_list_sum2 {α : Type*} (l : List α) (f f' : α → ℝ → ℝ) (z : ℝ)
    (h : ∀ a ∈ l, HasDerivAt (f a) (f' a z) z) :
    HasDerivAt (fun x => (l.map fun a => f a x).sum) ((l.map fun a => f' a z).sum) z := by
  induction l with
  | nil => simpa using hasDerivAt_const z (0 : ℝ)
  | cons a tl ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (h a (by simp)).add (ih fun b hb => h b (by simp [hb]))

private lemma hasDerivAt_sq_lin (x : ℝ) :
    HasDerivAt (fun s : ℝ => (2 * s - 1) ^ 2) (4 * (2 * x - 1)) x := by
  have h1 : HasDerivAt (fun s : ℝ => 2 * s - 1) 2 x := by
    have := ((hasDerivAt_id' x).const_mul (2 : ℝ)).sub_const (1 : ℝ)
    convert this using 1; norm_num
  have h2 := h1.pow 2
  convert h2 using 1; norm_num; ring

private lemma hasDerivAt_p (x : ℝ) :
    HasDerivAt (fun s : ℝ => s * (1 - s)) (1 - 2 * x) x := by
  have h2 : HasDerivAt (fun s : ℝ => 1 - s) (-1) x := by
    have := (hasDerivAt_const x (1 : ℝ)).sub (hasDerivAt_id' x)
    convert this using 1; norm_num
  have hm := (hasDerivAt_id' x).mul h2
  convert hm using 1; ring

private lemma hasDerivAt_pinn2DCore_x (x y : ℝ) :
    HasDerivAt (fun s => pinn2DCore ((2 * s - 1) ^ 2) ((2 * y - 1) ^ 2))
      (4 * (2 * x - 1) * pinn2DCoreDsx ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2)) x := by
  have hs := hasDerivAt_sq_lin x
  unfold pinn2DCore pinn2DCoreDsx
  have hsum := hasDerivAt_list_sum2 pinn2DNeurons
    (fun p s => (p.2.2.2 : ℝ) * (max ((p.1 : ℝ) * (2 * s - 1) ^ 2 + (p.2.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.2.1 : ℝ)) 0) ^ 3)
    (fun p s => 4 * (2 * s - 1) * (3 * (p.2.2.2 : ℝ) * (p.1 : ℝ) *
      (max ((p.1 : ℝ) * (2 * s - 1) ^ 2 + (p.2.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.2.1 : ℝ)) 0) ^ 2))
    x (fun p _ => by
      have hlin : HasDerivAt (fun s : ℝ => (p.1 : ℝ) * (2 * s - 1) ^ 2 + (p.2.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.2.1 : ℝ))
          ((p.1 : ℝ) * (4 * (2 * x - 1))) x :=
        ((hs.const_mul (p.1 : ℝ)).add_const _).add_const _
      have hcomp : HasDerivAt
          (fun s : ℝ => (max ((p.1 : ℝ) * (2 * s - 1) ^ 2 + (p.2.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.2.1 : ℝ)) 0) ^ 3)
          (3 * (max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.2.1 : ℝ)) 0) ^ 2 *
            ((p.1 : ℝ) * (4 * (2 * x - 1)))) x :=
        (hasDerivAt_relu3 _).comp x hlin
      have hmul := hcomp.const_mul (p.2.2.2 : ℝ)
      have heq : (p.2.2.2 : ℝ) * (3 * (max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.2.1 : ℝ)) 0) ^ 2 *
          ((p.1 : ℝ) * (4 * (2 * x - 1)))) =
          4 * (2 * x - 1) * (3 * (p.2.2.2 : ℝ) * (p.1 : ℝ) *
            (max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.2.1 : ℝ)) 0) ^ 2) := by ring
      rwa [heq] at hmul)
  have hsum' := hsum.const_add (pinn2DB2 : ℝ)
  rw [← list_mul_sum2] at hsum'
  exact hsum'

private lemma hasDerivAt_pinn2DCore_y (x y : ℝ) :
    HasDerivAt (fun t => pinn2DCore ((2 * x - 1) ^ 2) ((2 * t - 1) ^ 2))
      (4 * (2 * y - 1) * pinn2DCoreDsy ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2)) y := by
  have hs := hasDerivAt_sq_lin y
  unfold pinn2DCore pinn2DCoreDsy
  have hsum := hasDerivAt_list_sum2 pinn2DNeurons
    (fun p t => (p.2.2.2 : ℝ) * (max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * (2 * t - 1) ^ 2 + (p.2.2.1 : ℝ)) 0) ^ 3)
    (fun p t => 4 * (2 * t - 1) * (3 * (p.2.2.2 : ℝ) * (p.2.1 : ℝ) *
      (max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * (2 * t - 1) ^ 2 + (p.2.2.1 : ℝ)) 0) ^ 2))
    y (fun p _ => by
      have hlin : HasDerivAt (fun t : ℝ => (p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * (2 * t - 1) ^ 2 + (p.2.2.1 : ℝ))
          ((p.2.1 : ℝ) * (4 * (2 * y - 1))) y :=
        ((hs.const_mul (p.2.1 : ℝ)).const_add _).add_const _
      have hcomp : HasDerivAt
          (fun t : ℝ => (max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * (2 * t - 1) ^ 2 + (p.2.2.1 : ℝ)) 0) ^ 3)
          (3 * (max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.2.1 : ℝ)) 0) ^ 2 *
            ((p.2.1 : ℝ) * (4 * (2 * y - 1)))) y :=
        (hasDerivAt_relu3 _).comp y hlin
      have hmul := hcomp.const_mul (p.2.2.2 : ℝ)
      have heq : (p.2.2.2 : ℝ) * (3 * (max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.2.1 : ℝ)) 0) ^ 2 *
          ((p.2.1 : ℝ) * (4 * (2 * y - 1)))) =
          4 * (2 * y - 1) * (3 * (p.2.2.2 : ℝ) * (p.2.1 : ℝ) *
            (max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.2.1 : ℝ)) 0) ^ 2) := by ring
      rwa [heq] at hmul)
  have hsum' := hsum.const_add (pinn2DB2 : ℝ)
  rw [← list_mul_sum2] at hsum'
  exact hsum'

theorem elliptic2DPinn_hasDerivAt_x (x y : ℝ) :
    HasDerivAt (fun s => elliptic2DPinn s y) (elliptic2DPinnDx x y) x := by
  unfold elliptic2DPinn elliptic2DPinnDx
  have h := ((hasDerivAt_p x).mul (hasDerivAt_pinn2DCore_x x y)).const_mul (y * (1 - y))
  convert h using 1
  ext s; simp only [Pi.mul_apply]; ring

theorem elliptic2DPinn_hasDerivAt_y (x y : ℝ) :
    HasDerivAt (fun t => elliptic2DPinn x t) (elliptic2DPinnDy x y) y := by
  unfold elliptic2DPinn elliptic2DPinnDy
  have h := ((hasDerivAt_p y).mul (hasDerivAt_pinn2DCore_y x y)).const_mul (x * (1 - x))
  convert h using 1
  ext t; simp only [Pi.mul_apply]; ring

theorem elliptic2DPinn_hasDerivAt_xx (x y : ℝ) :
    HasDerivAt (fun s => elliptic2DPinnDx s y) (elliptic2DPinnDxx x y) x := by
  have hs := hasDerivAt_sq_lin x
  have hcore := hasDerivAt_pinn2DCore_x x y
  have hds : HasDerivAt (fun s => pinn2DCoreDsx ((2 * s - 1) ^ 2) ((2 * y - 1) ^ 2))
      (4 * (2 * x - 1) * pinn2DCoreDsxx ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2)) x := by
    unfold pinn2DCoreDsx pinn2DCoreDsxx
    have hsum := hasDerivAt_list_sum2 pinn2DNeurons
      (fun p s => 3 * (p.2.2.2 : ℝ) * (p.1 : ℝ) *
        (max ((p.1 : ℝ) * (2 * s - 1) ^ 2 + (p.2.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.2.1 : ℝ)) 0) ^ 2)
      (fun p s => 4 * (2 * s - 1) * (6 * (p.2.2.2 : ℝ) * (p.1 : ℝ) * (p.1 : ℝ) *
        max ((p.1 : ℝ) * (2 * s - 1) ^ 2 + (p.2.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.2.1 : ℝ)) 0))
      x (fun p _ => by
        have hlin : HasDerivAt (fun s : ℝ => (p.1 : ℝ) * (2 * s - 1) ^ 2 + (p.2.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.2.1 : ℝ))
            ((p.1 : ℝ) * (4 * (2 * x - 1))) x :=
          ((hs.const_mul (p.1 : ℝ)).add_const _).add_const _
        have hcomp : HasDerivAt
            (fun s : ℝ => (max ((p.1 : ℝ) * (2 * s - 1) ^ 2 + (p.2.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.2.1 : ℝ)) 0) ^ 2)
            (2 * max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.2.1 : ℝ)) 0 *
              ((p.1 : ℝ) * (4 * (2 * x - 1)))) x :=
          (hasDerivAt_relu2 _).comp x hlin
        have hmul := hcomp.const_mul (3 * (p.2.2.2 : ℝ) * (p.1 : ℝ))
        have heq : 3 * (p.2.2.2 : ℝ) * (p.1 : ℝ) *
            (2 * max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.2.1 : ℝ)) 0 *
              ((p.1 : ℝ) * (4 * (2 * x - 1)))) =
            4 * (2 * x - 1) * (6 * (p.2.2.2 : ℝ) * (p.1 : ℝ) * (p.1 : ℝ) *
              max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.2.1 : ℝ)) 0) := by ring
        rwa [heq] at hmul)
    rw [← list_mul_sum2] at hsum
    exact hsum
  have hdp : HasDerivAt (fun s : ℝ => 1 - 2 * s) (-2) x := by
    have := (hasDerivAt_const x (1 : ℝ)).sub ((hasDerivAt_id' x).const_mul (2 : ℝ))
    convert this using 1; norm_num
  have h4s : HasDerivAt (fun s : ℝ => 4 * (2 * s - 1)) 8 x := by
    have h1 : HasDerivAt (fun s : ℝ => 2 * s - 1) 2 x := by
      have := ((hasDerivAt_id' x).const_mul (2 : ℝ)).sub_const (1 : ℝ)
      convert this using 1; norm_num
    have hm := h1.const_mul (4 : ℝ)
    convert hm using 1; norm_num
  unfold elliptic2DPinnDx elliptic2DPinnDxx
  have hall := ((hdp.mul hcore).add ((hasDerivAt_p x).mul (h4s.mul hds))).const_mul (y * (1 - y))
  simp only [Pi.add_apply, Pi.mul_apply] at hall
  convert hall using 1
  ring

theorem elliptic2DPinn_hasDerivAt_yy (x y : ℝ) :
    HasDerivAt (fun t => elliptic2DPinnDy x t) (elliptic2DPinnDyy x y) y := by
  have hs := hasDerivAt_sq_lin y
  have hcore := hasDerivAt_pinn2DCore_y x y
  have hds : HasDerivAt (fun t => pinn2DCoreDsy ((2 * x - 1) ^ 2) ((2 * t - 1) ^ 2))
      (4 * (2 * y - 1) * pinn2DCoreDsyy ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2)) y := by
    unfold pinn2DCoreDsy pinn2DCoreDsyy
    have hsum := hasDerivAt_list_sum2 pinn2DNeurons
      (fun p t => 3 * (p.2.2.2 : ℝ) * (p.2.1 : ℝ) *
        (max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * (2 * t - 1) ^ 2 + (p.2.2.1 : ℝ)) 0) ^ 2)
      (fun p t => 4 * (2 * t - 1) * (6 * (p.2.2.2 : ℝ) * (p.2.1 : ℝ) * (p.2.1 : ℝ) *
        max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * (2 * t - 1) ^ 2 + (p.2.2.1 : ℝ)) 0))
      y (fun p _ => by
        have hlin : HasDerivAt (fun t : ℝ => (p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * (2 * t - 1) ^ 2 + (p.2.2.1 : ℝ))
            ((p.2.1 : ℝ) * (4 * (2 * y - 1))) y :=
          ((hs.const_mul (p.2.1 : ℝ)).const_add _).add_const _
        have hcomp : HasDerivAt
            (fun t : ℝ => (max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * (2 * t - 1) ^ 2 + (p.2.2.1 : ℝ)) 0) ^ 2)
            (2 * max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.2.1 : ℝ)) 0 *
              ((p.2.1 : ℝ) * (4 * (2 * y - 1)))) y :=
          (hasDerivAt_relu2 _).comp y hlin
        have hmul := hcomp.const_mul (3 * (p.2.2.2 : ℝ) * (p.2.1 : ℝ))
        have heq : 3 * (p.2.2.2 : ℝ) * (p.2.1 : ℝ) *
            (2 * max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.2.1 : ℝ)) 0 *
              ((p.2.1 : ℝ) * (4 * (2 * y - 1)))) =
            4 * (2 * y - 1) * (6 * (p.2.2.2 : ℝ) * (p.2.1 : ℝ) * (p.2.1 : ℝ) *
              max ((p.1 : ℝ) * (2 * x - 1) ^ 2 + (p.2.1 : ℝ) * (2 * y - 1) ^ 2 + (p.2.2.1 : ℝ)) 0) := by ring
        rwa [heq] at hmul)
    rw [← list_mul_sum2] at hsum
    exact hsum
  have hdp : HasDerivAt (fun t : ℝ => 1 - 2 * t) (-2) y := by
    have := (hasDerivAt_const y (1 : ℝ)).sub ((hasDerivAt_id' y).const_mul (2 : ℝ))
    convert this using 1; norm_num
  have h4t : HasDerivAt (fun t : ℝ => 4 * (2 * t - 1)) 8 y := by
    have h1 : HasDerivAt (fun t : ℝ => 2 * t - 1) 2 y := by
      have := ((hasDerivAt_id' y).const_mul (2 : ℝ)).sub_const (1 : ℝ)
      convert this using 1; norm_num
    have hm := h1.const_mul (4 : ℝ)
    convert hm using 1; norm_num
  unfold elliptic2DPinnDy elliptic2DPinnDyy
  have hall := ((hdp.mul hcore).add ((hasDerivAt_p y).mul (h4t.mul hds))).const_mul (x * (1 - x))
  simp only [Pi.add_apply, Pi.mul_apply] at hall
  convert hall using 1
  ring

theorem elliptic2DPinn_continuous : Continuous (fun p : ℝ × ℝ => elliptic2DPinn p.1 p.2) := by
  unfold elliptic2DPinn pinn2DCore
  have hlist : Continuous (fun p : ℝ × ℝ =>
      (pinn2DNeurons.map fun n =>
        (n.2.2.2 : ℝ) * (max ((n.1 : ℝ) * (2 * p.1 - 1) ^ 2 + (n.2.1 : ℝ) * (2 * p.2 - 1) ^ 2 + (n.2.2.1 : ℝ)) 0) ^ 3).sum) := by
    apply continuous_list_sum
    intro n _
    fun_prop
  fun_prop

-- ============================================================================
-- 4. Positivity/Ceiling (1×1 Box) & Tight Affine 24×24 PDE Residual Certificate
-- ============================================================================

def evalCore2DBox (sx_iv sy_iv : Iv) : Iv :=
  pinn2DNeurons.foldl
    (fun acc p =>
      let z := ((Iv.scale p.1 sx_iv).add (Iv.scale p.2.1 sy_iv)).add (Iv.const p.2.2.1)
      acc.add (Iv.scale p.2.2.2 z.relu3))
    (Iv.const pinn2DB2)

private lemma evalCore2DBox_foldl_sound (l : List (ℚ × ℚ × ℚ × ℚ)) (sx sy : ℝ) (sx_iv sy_iv : Iv)
    (hsx : sx_iv.mem sx) (hsy : sy_iv.mem sy) (acc : Iv) (a1 : ℝ) (ha1 : acc.mem a1) :
    (l.foldl (fun acc p =>
      let z := ((Iv.scale p.1 sx_iv).add (Iv.scale p.2.1 sy_iv)).add (Iv.const p.2.2.1)
      acc.add (Iv.scale p.2.2.2 z.relu3)) acc).mem
      (a1 + (l.map fun p => (p.2.2.2 : ℝ) * (max ((p.1 : ℝ) * sx + (p.2.1 : ℝ) * sy + (p.2.2.1 : ℝ)) 0) ^ 3).sum) := by
  induction l generalizing acc a1 with
  | nil => simp [ha1]
  | cons p tl ih =>
    simp only [List.foldl_cons, List.map_cons, List.sum_cons]
    let z := ((Iv.scale p.1 sx_iv).add (Iv.scale p.2.1 sy_iv)).add (Iv.const p.2.2.1)
    have hz : z.mem ((p.1 : ℝ) * sx + (p.2.1 : ℝ) * sy + (p.2.2.1 : ℝ)) :=
      Iv.mem_add (Iv.mem_add (Iv.mem_scale p.1 hsx) (Iv.mem_scale p.2.1 hsy)) (Iv.mem_const p.2.2.1)
    have h1 := Iv.mem_add ha1 (Iv.mem_scale p.2.2.2 (Iv.mem_relu3 hz))
    simpa [z, add_assoc] using ih _ _ h1

private lemma core2DBox_bounds :
    (0 : ℚ) ≤ (evalCore2DBox ⟨0, 1⟩ ⟨0, 1⟩).lo ∧
    (evalCore2DBox ⟨0, 1⟩ ⟨0, 1⟩).hi ≤ (1 : ℚ) := by
  constructor <;> norm_num [evalCore2DBox, pinn2DNeurons, pinn2DB2, Iv.const, Iv.add, Iv.scale, Iv.relu1, Iv.relu2, Iv.relu3]

theorem pinn2DCore_bounds {sx sy : ℝ} (hx0 : 0 ≤ sx) (hx1 : sx ≤ 1) (hy0 : 0 ≤ sy) (hy1 : sy ≤ 1) :
    (0 : ℝ) ≤ pinn2DCore sx sy ∧ pinn2DCore sx sy ≤ (1 : ℝ) := by
  have hmem := evalCore2DBox_foldl_sound pinn2DNeurons sx sy ⟨0, 1⟩ ⟨0, 1⟩
    ⟨by simpa using hx0, by simpa using hx1⟩
    ⟨by simpa using hy0, by simpa using hy1⟩
    (Iv.const pinn2DB2) (pinn2DB2 : ℝ) (Iv.mem_const pinn2DB2)
  have hck := core2DBox_bounds
  have hlo : (0 : ℝ) ≤ ((evalCore2DBox ⟨0, 1⟩ ⟨0, 1⟩).lo : ℝ) := by exact_mod_cast hck.1
  have hhi : ((evalCore2DBox ⟨0, 1⟩ ⟨0, 1⟩).hi : ℝ) ≤ (1 : ℝ) := by exact_mod_cast hck.2
  exact ⟨le_trans hlo hmem.1, le_trans hmem.2 hhi⟩

/-- **Certified Global 2D Positivity**: `0 ≤ u_θ(x, y)` everywhere on `[0, 1]²`. -/
theorem elliptic2DPinn_nonneg {x y : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) (hy0 : 0 ≤ y) (hy1 : y ≤ 1) :
    0 ≤ elliptic2DPinn x y := by
  have hN := (pinn2DCore_bounds (sq_nonneg (2 * x - 1)) (by nlinarith) (sq_nonneg (2 * y - 1)) (by nlinarith)).1
  unfold elliptic2DPinn
  have hpx : 0 ≤ x * (1 - x) := by nlinarith
  have hpy : 0 ≤ y * (1 - y) := by nlinarith
  exact mul_nonneg (mul_nonneg hpx hpy) hN

/-- **Certified Global 2D Ceiling**: `u_θ(x, y) ≤ 1/16` everywhere on `[0, 1]²`. -/
theorem elliptic2DPinn_le_bound {x y : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) (hy0 : 0 ≤ y) (hy1 : y ≤ 1) :
    elliptic2DPinn x y ≤ (1 / 16 : ℝ) := by
  have hN := pinn2DCore_bounds (sq_nonneg (2 * x - 1)) (by nlinarith) (sq_nonneg (2 * y - 1)) (by nlinarith)
  unfold elliptic2DPinn
  have hpx : x * (1 - x) ≤ 1 / 4 := by nlinarith [sq_nonneg (x - 1 / 2)]
  have hpy : y * (1 - y) ≤ 1 / 4 := by nlinarith [sq_nonneg (y - 1 / 2)]
  have hpx0 : 0 ≤ x * (1 - x) := by nlinarith
  have hpy0 : 0 ≤ y * (1 - y) := by nlinarith
  have hprod : (x * (1 - x)) * (y * (1 - y)) ≤ 1 / 16 := by nlinarith
  nlinarith [hN.1, hN.2]

-- First-order affine evaluator for `(N, N_sx, N_sy, N_sxx, N_syy)`:

def evalCore2DAff (sx_a sy_a : Aff2) : Aff2 × Aff2 × Aff2 × Aff2 × Aff2 :=
  pinn2DNeurons.foldl
    (fun acc p =>
      let z := ((Aff2.scale p.1 sx_a).add (Aff2.scale p.2.1 sy_a)).add (Aff2.const p.2.2.1)
      ( acc.1.add (Aff2.scale p.2.2.2 z.relu3)
      , acc.2.1.add (Aff2.scale (3 * p.2.2.2 * p.1) z.relu2)
      , acc.2.2.1.add (Aff2.scale (3 * p.2.2.2 * p.2.1) z.relu2)
      , acc.2.2.2.1.add (Aff2.scale (6 * p.2.2.2 * p.1 * p.1) z.relu1)
      , acc.2.2.2.2.add (Aff2.scale (6 * p.2.2.2 * p.2.1 * p.2.1) z.relu1) ))
    (Aff2.const pinn2DB2, Aff2.const 0, Aff2.const 0, Aff2.const 0, Aff2.const 0)

private lemma evalCore2DAff_foldl_sound (l : List (ℚ × ℚ × ℚ × ℚ)) (ξ η sx sy : ℝ)
    (hξ : |ξ| ≤ 1) (hη : |η| ≤ 1) (sx_a sy_a : Aff2)
    (hsx : sx_a.mem ξ η sx) (hsy : sy_a.mem ξ η sy)
    (acc : Aff2 × Aff2 × Aff2 × Aff2 × Aff2) (a1 a2 a3 a4 a5 : ℝ)
    (ha1 : acc.1.mem ξ η a1) (ha2 : acc.2.1.mem ξ η a2) (ha3 : acc.2.2.1.mem ξ η a3)
    (ha4 : acc.2.2.2.1.mem ξ η a4) (ha5 : acc.2.2.2.2.mem ξ η a5) :
    let res := l.foldl
      (fun acc p =>
        let z := ((Aff2.scale p.1 sx_a).add (Aff2.scale p.2.1 sy_a)).add (Aff2.const p.2.2.1)
        ( acc.1.add (Aff2.scale p.2.2.2 z.relu3)
        , acc.2.1.add (Aff2.scale (3 * p.2.2.2 * p.1) z.relu2)
        , acc.2.2.1.add (Aff2.scale (3 * p.2.2.2 * p.2.1) z.relu2)
        , acc.2.2.2.1.add (Aff2.scale (6 * p.2.2.2 * p.1 * p.1) z.relu1)
        , acc.2.2.2.2.add (Aff2.scale (6 * p.2.2.2 * p.2.1 * p.2.1) z.relu1) ))
      acc
    res.1.mem ξ η (a1 + (l.map fun p => (p.2.2.2 : ℝ) * (max ((p.1 : ℝ) * sx + (p.2.1 : ℝ) * sy + (p.2.2.1 : ℝ)) 0) ^ 3).sum) ∧
    res.2.1.mem ξ η (a2 + (l.map fun p => 3 * (p.2.2.2 : ℝ) * (p.1 : ℝ) * (max ((p.1 : ℝ) * sx + (p.2.1 : ℝ) * sy + (p.2.2.1 : ℝ)) 0) ^ 2).sum) ∧
    res.2.2.1.mem ξ η (a3 + (l.map fun p => 3 * (p.2.2.2 : ℝ) * (p.2.1 : ℝ) * (max ((p.1 : ℝ) * sx + (p.2.1 : ℝ) * sy + (p.2.2.1 : ℝ)) 0) ^ 2).sum) ∧
    res.2.2.2.1.mem ξ η (a4 + (l.map fun p => 6 * (p.2.2.2 : ℝ) * (p.1 : ℝ) * (p.1 : ℝ) * max ((p.1 : ℝ) * sx + (p.2.1 : ℝ) * sy + (p.2.2.1 : ℝ)) 0).sum) ∧
    res.2.2.2.2.mem ξ η (a5 + (l.map fun p => 6 * (p.2.2.2 : ℝ) * (p.2.1 : ℝ) * (p.2.1 : ℝ) * max ((p.1 : ℝ) * sx + (p.2.1 : ℝ) * sy + (p.2.2.1 : ℝ)) 0).sum) := by
  induction l generalizing acc a1 a2 a3 a4 a5 with
  | nil => simp [ha1, ha2, ha3, ha4, ha5]
  | cons p tl ih =>
    simp only [List.foldl_cons, List.map_cons, List.sum_cons]
    let z := ((Aff2.scale p.1 sx_a).add (Aff2.scale p.2.1 sy_a)).add (Aff2.const p.2.2.1)
    have hz : z.mem ξ η ((p.1 : ℝ) * sx + (p.2.1 : ℝ) * sy + (p.2.2.1 : ℝ)) :=
      Aff2.mem_add (Aff2.mem_add (Aff2.mem_scale p.1 hsx) (Aff2.mem_scale p.2.1 hsy)) (Aff2.mem_const ξ η p.2.2.1)
    have h1 := Aff2.mem_add ha1 (Aff2.mem_scale p.2.2.2 (Aff2.mem_relu3 hξ hη hz))
    have h2 : (acc.2.1.add (Aff2.scale (3 * p.2.2.2 * p.1) z.relu2)).mem ξ η
        (a2 + 3 * (p.2.2.2 : ℝ) * (p.1 : ℝ) * (max ((p.1 : ℝ) * sx + (p.2.1 : ℝ) * sy + (p.2.2.1 : ℝ)) 0) ^ 2) := by
      simpa [Rat.cast_mul, Rat.cast_ofNat] using Aff2.mem_add ha2 (Aff2.mem_scale (3 * p.2.2.2 * p.1) (Aff2.mem_relu2 hξ hη hz))
    have h3 : (acc.2.2.1.add (Aff2.scale (3 * p.2.2.2 * p.2.1) z.relu2)).mem ξ η
        (a3 + 3 * (p.2.2.2 : ℝ) * (p.2.1 : ℝ) * (max ((p.1 : ℝ) * sx + (p.2.1 : ℝ) * sy + (p.2.2.1 : ℝ)) 0) ^ 2) := by
      simpa [Rat.cast_mul, Rat.cast_ofNat] using Aff2.mem_add ha3 (Aff2.mem_scale (3 * p.2.2.2 * p.2.1) (Aff2.mem_relu2 hξ hη hz))
    have h4 : (acc.2.2.2.1.add (Aff2.scale (6 * p.2.2.2 * p.1 * p.1) z.relu1)).mem ξ η
        (a4 + 6 * (p.2.2.2 : ℝ) * (p.1 : ℝ) * (p.1 : ℝ) * max ((p.1 : ℝ) * sx + (p.2.1 : ℝ) * sy + (p.2.2.1 : ℝ)) 0) := by
      simpa [Rat.cast_mul, Rat.cast_ofNat] using Aff2.mem_add ha4 (Aff2.mem_scale (6 * p.2.2.2 * p.1 * p.1) (Aff2.mem_relu1 hξ hη hz))
    have h5 : (acc.2.2.2.2.add (Aff2.scale (6 * p.2.2.2 * p.2.1 * p.2.1) z.relu1)).mem ξ η
        (a5 + 6 * (p.2.2.2 : ℝ) * (p.2.1 : ℝ) * (p.2.1 : ℝ) * max ((p.1 : ℝ) * sx + (p.2.1 : ℝ) * sy + (p.2.2.1 : ℝ)) 0) := by
      simpa [Rat.cast_mul, Rat.cast_ofNat] using Aff2.mem_add ha5 (Aff2.mem_scale (6 * p.2.2.2 * p.2.1 * p.2.1) (Aff2.mem_relu1 hξ hη hz))
    let acc' : Aff2 × Aff2 × Aff2 × Aff2 × Aff2 :=
      ( acc.1.add (Aff2.scale p.2.2.2 z.relu3)
      , acc.2.1.add (Aff2.scale (3 * p.2.2.2 * p.1) z.relu2)
      , acc.2.2.1.add (Aff2.scale (3 * p.2.2.2 * p.2.1) z.relu2)
      , acc.2.2.2.1.add (Aff2.scale (6 * p.2.2.2 * p.1 * p.1) z.relu1)
      , acc.2.2.2.2.add (Aff2.scale (6 * p.2.2.2 * p.2.1 * p.2.1) z.relu1) )
    have hrec := ih acc'
      (a1 + (p.2.2.2 : ℝ) * (max ((p.1 : ℝ) * sx + (p.2.1 : ℝ) * sy + (p.2.2.1 : ℝ)) 0) ^ 3)
      (a2 + 3 * (p.2.2.2 : ℝ) * (p.1 : ℝ) * (max ((p.1 : ℝ) * sx + (p.2.1 : ℝ) * sy + (p.2.2.1 : ℝ)) 0) ^ 2)
      (a3 + 3 * (p.2.2.2 : ℝ) * (p.2.1 : ℝ) * (max ((p.1 : ℝ) * sx + (p.2.1 : ℝ) * sy + (p.2.2.1 : ℝ)) 0) ^ 2)
      (a4 + 6 * (p.2.2.2 : ℝ) * (p.1 : ℝ) * (p.1 : ℝ) * max ((p.1 : ℝ) * sx + (p.2.1 : ℝ) * sy + (p.2.2.1 : ℝ)) 0)
      (a5 + 6 * (p.2.2.2 : ℝ) * (p.2.1 : ℝ) * (p.2.1 : ℝ) * max ((p.1 : ℝ) * sx + (p.2.1 : ℝ) * sy + (p.2.2.1 : ℝ)) 0)
      h1 h2 h3 h4 h5
    simpa [acc', z, add_assoc] using hrec

theorem evalCore2DAff_sound (ξ η sx sy : ℝ) (hξ : |ξ| ≤ 1) (hη : |η| ≤ 1)
    (sx_a sy_a : Aff2) (hsx : sx_a.mem ξ η sx) (hsy : sy_a.mem ξ η sy) :
    let res := evalCore2DAff sx_a sy_a
    res.1.mem ξ η (pinn2DCore sx sy) ∧
    res.2.1.mem ξ η (pinn2DCoreDsx sx sy) ∧
    res.2.2.1.mem ξ η (pinn2DCoreDsy sx sy) ∧
    res.2.2.2.1.mem ξ η (pinn2DCoreDsxx sx sy) ∧
    res.2.2.2.2.mem ξ η (pinn2DCoreDsyy sx sy) := by
  have h := evalCore2DAff_foldl_sound pinn2DNeurons ξ η sx sy hξ hη sx_a sy_a hsx hsy
    (Aff2.const pinn2DB2, Aff2.const 0, Aff2.const 0, Aff2.const 0, Aff2.const 0)
    (pinn2DB2 : ℝ) 0 0 0 0
    (Aff2.mem_const ξ η pinn2DB2) (by simpa using Aff2.mem_const ξ η 0)
    (by simpa using Aff2.mem_const ξ η 0) (by simpa using Aff2.mem_const ξ η 0)
    (by simpa using Aff2.mem_const ξ η 0)
  simpa [evalCore2DAff, pinn2DCore, pinn2DCoreDsx, pinn2DCoreDsy, pinn2DCoreDsxx, pinn2DCoreDsyy] using h

/-- First-order 2D affine evaluator for the PDE residual on cell centered at `(xc, yc)` with radius `(rx, ry)`. -/
def evalResidual2DAff (xc rx yc ry : ℚ) : Aff2 :=
  let xa : Aff2 := ⟨xc, rx, 0, 0⟩
  let ya : Aff2 := ⟨yc, 0, ry, 0⟩
  let one := Aff2.const 1
  let ux := (Aff2.scale 2 xa).sub one
  let uy := (Aff2.scale 2 ya).sub one
  let sx := ux.mul ux
  let sy := uy.mul uy
  let px := xa.mul (one.sub xa)
  let py := ya.mul (one.sub ya)
  let dpx := one.sub (Aff2.scale 2 xa)
  let dpy := one.sub (Aff2.scale 2 ya)
  let (Na, Nsxa, Nsya, Nsxxa, Nsyya) := evalCore2DAff sx sy
  let Nxa := (Aff2.scale 4 ux).mul Nsxa
  let Nya := (Aff2.scale 4 uy).mul Nsya
  let Nxxa := (Aff2.scale 8 Nsxa).add ((Aff2.scale 16 sx).mul Nsxxa)
  let Nyya := (Aff2.scale 8 Nsya).add ((Aff2.scale 16 sy).mul Nsyya)
  let uxx := py.mul ((((Aff2.scale (-2) Na).add ((Aff2.scale 2 dpx).mul Nxa))).add (px.mul Nxxa))
  let uyy := px.mul ((((Aff2.scale (-2) Na).add ((Aff2.scale 2 dpy).mul Nya))).add (py.mul Nyya))
  let ua := (px.mul py).mul Na
  let fa := (Aff2.scale 16 (px.mul py)).mul ((one.add px).add (Aff2.scale 2 py))
  ((((Aff2.scale (-1) uxx).sub (Aff2.scale 2 uyy)).add (Aff2.scale 4 ua)).sub fa)

theorem evalResidual2DAff_sound {x y ξ η : ℝ} {xc rx yc ry : ℚ}
    (hξ : |ξ| ≤ 1) (hη : |η| ≤ 1)
    (hx : x = (xc : ℝ) + (rx : ℝ) * ξ) (hy : y = (yc : ℝ) + (ry : ℝ) * η) :
    (evalResidual2DAff xc rx yc ry).mem ξ η (elliptic2DPinnResidual x y) := by
  let xa : Aff2 := ⟨xc, rx, 0, 0⟩
  let ya : Aff2 := ⟨yc, 0, ry, 0⟩
  let one := Aff2.const 1
  have hxa : xa.mem ξ η x := by simp [xa, Aff2.mem, hx]
  have hya : ya.mem ξ η y := by simp [ya, Aff2.mem, hy]
  have hone : one.mem ξ η 1 := by simpa using Aff2.mem_const ξ η 1
  have hux : ((Aff2.scale 2 xa).sub one).mem ξ η (2 * x - 1) := by
    simpa [Rat.cast_ofNat] using Aff2.mem_sub (Aff2.mem_scale 2 hxa) hone
  have huy : ((Aff2.scale 2 ya).sub one).mem ξ η (2 * y - 1) := by
    simpa [Rat.cast_ofNat] using Aff2.mem_sub (Aff2.mem_scale 2 hya) hone
  have hsx : (((Aff2.scale 2 xa).sub one).mul ((Aff2.scale 2 xa).sub one)).mem ξ η ((2 * x - 1) ^ 2) := by
    simpa [sq] using Aff2.mem_mul hξ hη hux hux
  have hsy : (((Aff2.scale 2 ya).sub one).mul ((Aff2.scale 2 ya).sub one)).mem ξ η ((2 * y - 1) ^ 2) := by
    simpa [sq] using Aff2.mem_mul hξ hη huy huy
  have hpx : (xa.mul (one.sub xa)).mem ξ η (x * (1 - x)) :=
    Aff2.mem_mul hξ hη hxa (Aff2.mem_sub hone hxa)
  have hpy : (ya.mul (one.sub ya)).mem ξ η (y * (1 - y)) :=
    Aff2.mem_mul hξ hη hya (Aff2.mem_sub hone hya)
  have hdpx : (one.sub (Aff2.scale 2 xa)).mem ξ η (1 - 2 * x) := by
    simpa [Rat.cast_ofNat] using Aff2.mem_sub hone (Aff2.mem_scale 2 hxa)
  have hdpy : (one.sub (Aff2.scale 2 ya)).mem ξ η (1 - 2 * y) := by
    simpa [Rat.cast_ofNat] using Aff2.mem_sub hone (Aff2.mem_scale 2 hya)
  have hcore := evalCore2DAff_sound ξ η ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2) hξ hη _ _ hsx hsy
  have hN := hcore.1
  have hNsx := hcore.2.1
  have hNsy := hcore.2.2.1
  have hNsxx := hcore.2.2.2.1
  have hNsyy := hcore.2.2.2.2
  have hNx := Aff2.mem_mul hξ hη (by simpa [Rat.cast_ofNat] using Aff2.mem_scale 4 hux) hNsx
  have hNy := Aff2.mem_mul hξ hη (by simpa [Rat.cast_ofNat] using Aff2.mem_scale 4 huy) hNsy
  have hNxx := Aff2.mem_add (by simpa [Rat.cast_ofNat] using Aff2.mem_scale 8 hNsx)
    (Aff2.mem_mul hξ hη (by simpa [Rat.cast_ofNat] using Aff2.mem_scale 16 hsx) hNsxx)
  have hNyy := Aff2.mem_add (by simpa [Rat.cast_ofNat] using Aff2.mem_scale 8 hNsy)
    (Aff2.mem_mul hξ hη (by simpa [Rat.cast_ofNat] using Aff2.mem_scale 16 hsy) hNsyy)
  have huxx := Aff2.mem_mul hξ hη hpy
    (Aff2.mem_add (Aff2.mem_add (by simpa [Rat.cast_neg, Rat.cast_ofNat] using Aff2.mem_scale (-2) hN)
      (Aff2.mem_mul hξ hη (by simpa [Rat.cast_ofNat] using Aff2.mem_scale 2 hdpx) hNx))
      (Aff2.mem_mul hξ hη hpx hNxx))
  have huyy := Aff2.mem_mul hξ hη hpx
    (Aff2.mem_add (Aff2.mem_add (by simpa [Rat.cast_neg, Rat.cast_ofNat] using Aff2.mem_scale (-2) hN)
      (Aff2.mem_mul hξ hη (by simpa [Rat.cast_ofNat] using Aff2.mem_scale 2 hdpy) hNy))
      (Aff2.mem_mul hξ hη hpy hNyy))
  have hu := Aff2.mem_mul hξ hη (Aff2.mem_mul hξ hη hpx hpy) hN
  have hf := Aff2.mem_mul hξ hη (by simpa [Rat.cast_ofNat] using Aff2.mem_scale 16 (Aff2.mem_mul hξ hη hpx hpy))
    (Aff2.mem_add (Aff2.mem_add hone hpx) (by simpa [Rat.cast_ofNat] using Aff2.mem_scale 2 hpy))
  have hres := Aff2.mem_sub
    (Aff2.mem_add
      (Aff2.mem_sub (by simpa [Rat.cast_neg, Rat.cast_one] using Aff2.mem_scale (-1) huxx)
        (by simpa [Rat.cast_ofNat] using Aff2.mem_scale 2 huyy))
      (by simpa [Rat.cast_ofNat] using Aff2.mem_scale 4 hu))
    hf
  have halg :
      (-1 * (y * (1 - y) * (-2 * pinn2DCore ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2) +
          2 * (1 - 2 * x) * (4 * (2 * x - 1) * pinn2DCoreDsx ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2)) +
          x * (1 - x) * (8 * pinn2DCoreDsx ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2) +
            16 * (2 * x - 1) ^ 2 * pinn2DCoreDsxx ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2)))) -
        2 * (x * (1 - x) * (-2 * pinn2DCore ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2) +
          2 * (1 - 2 * y) * (4 * (2 * y - 1) * pinn2DCoreDsy ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2)) +
          y * (1 - y) * (8 * pinn2DCoreDsy ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2) +
            16 * (2 * y - 1) ^ 2 * pinn2DCoreDsyy ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2)))) +
        4 * (x * (1 - x) * (y * (1 - y)) * pinn2DCore ((2 * x - 1) ^ 2) ((2 * y - 1) ^ 2))) -
      16 * (x * (1 - x) * (y * (1 - y))) * (1 + x * (1 - x) + 2 * (y * (1 - y))) =
      elliptic2DPinnResidual x y := by
    unfold elliptic2DPinnResidual elliptic2DPinnDxx elliptic2DPinnDyy elliptic2DPinn elliptic2DSource
    ring
  rw [← halg]
  simpa [evalResidual2DAff, xa, ya, one] using hres

def residual2DAffGridCheck (n : ℕ) (eps : ℚ) : Bool :=
  let r : ℚ := 1 / (4 * (n : ℚ))
  (List.range n).all fun ix =>
    let xc : ℚ := ((2 * ix + 1 : ℕ) : ℚ) * r
    (List.range n).all fun iy =>
      let yc : ℚ := ((2 * iy + 1 : ℕ) : ℚ) * r
      let a := evalResidual2DAff xc r yc r
      decide (-eps ≤ a.lo ∧ a.hi ≤ eps)

set_option maxRecDepth 200000 in
private lemma residual2DAffGridCheck_true : residual2DAffGridCheck 24 (1 / 80) = true := by
  native_decide

/-- **Tight Certified Global 2D PDE Residual Bound (`1/80 = 0.0125`, 12× tighter!)**:
`∀ x ∈ [0, 1], ∀ y ∈ [0, 1], |-∂_xx u_θ - 2 ∂_yy u_θ + 4 u_θ - f(x, y)| ≤ 1/80`. -/
theorem elliptic2DPinn_residual_bound {x y : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1)
    (hy0 : 0 ≤ y) (hy1 : y ≤ 1) :
    |elliptic2DPinnResidual x y| ≤ (1 / 80 : ℝ) := by
  suffices hquad : ∀ x' y' : ℝ, 0 ≤ x' → x' ≤ 1 / 2 → 0 ≤ y' → y' ≤ 1 / 2 →
      |elliptic2DPinnResidual x' y'| ≤ (1 / 80 : ℝ) by
    by_cases hx : x ≤ 1 / 2
    · by_cases hy : y ≤ 1 / 2
      · exact hquad x y hx0 hx hy0 hy
      · rw [← elliptic2DPinnResidual_symm_y]
        exact hquad x (1 - y) hx0 hx (by linarith) (by linarith)
    · by_cases hy : y ≤ 1 / 2
      · rw [← elliptic2DPinnResidual_symm_x]
        exact hquad (1 - x) y (by linarith) (by linarith) hy0 hy
      · rw [← elliptic2DPinnResidual_symm_x, ← elliptic2DPinnResidual_symm_y]
        exact hquad (1 - x) (1 - y) (by linarith) (by linarith) (by linarith) (by linarith)
  intro x' y' hx'0 hx'1 hy'0 hy'1
  obtain ⟨ix, hix, hix_lo, hix_hi⟩ := grid_locate (n := 24) (by norm_num) hx'0 hx'1
  obtain ⟨iy, hiy, hiy_lo, hiy_hi⟩ := grid_locate (n := 24) (by norm_num) hy'0 hy'1
  have hck := residual2DAffGridCheck_true
  simp only [residual2DAffGridCheck, List.all_eq_true, List.mem_range, decide_eq_true_eq] at hck
  have hcell := hck ix hix iy hiy
  let r : ℚ := 1 / (4 * (24 : ℕ) : ℚ)
  let xc : ℚ := ((2 * ix + 1 : ℕ) : ℚ) * r
  let yc : ℚ := ((2 * iy + 1 : ℕ) : ℚ) * r
  have hr_pos : (0 : ℝ) < (r : ℝ) := by dsimp [r]; positivity
  set ξ : ℝ := (x' - (xc : ℝ)) / (r : ℝ)
  set η : ℝ := (y' - (yc : ℝ)) / (r : ℝ)
  have hξ : |ξ| ≤ 1 := by
    rw [abs_le]
    have hxc_lo : (xc : ℝ) - (r : ℝ) = ((ix : ℝ) / 48) := by
      dsimp [xc, r]; push_cast; ring
    have hxc_hi : (xc : ℝ) + (r : ℝ) = (((ix : ℝ) + 1) / 48) := by
      dsimp [xc, r]; push_cast; ring
    push_cast at hix_lo hix_hi
    norm_num at hix_lo hix_hi
    rw [← hxc_lo] at hix_lo
    rw [← hxc_hi] at hix_hi
    constructor
    · rw [le_div_iff₀ hr_pos, neg_one_mul]; linarith
    · rw [div_le_iff₀ hr_pos, one_mul]; linarith
  have hη : |η| ≤ 1 := by
    rw [abs_le]
    have hyc_lo : (yc : ℝ) - (r : ℝ) = ((iy : ℝ) / 48) := by
      dsimp [yc, r]; push_cast; ring
    have hyc_hi : (yc : ℝ) + (r : ℝ) = (((iy : ℝ) + 1) / 48) := by
      dsimp [yc, r]; push_cast; ring
    push_cast at hiy_lo hiy_hi
    norm_num at hiy_lo hiy_hi
    rw [← hyc_lo] at hiy_lo
    rw [← hyc_hi] at hiy_hi
    constructor
    · rw [le_div_iff₀ hr_pos, neg_one_mul]; linarith
    · rw [div_le_iff₀ hr_pos, one_mul]; linarith
  have hx_eq : x' = (xc : ℝ) + (r : ℝ) * ξ := by
    dsimp [ξ]; field_simp [ne_of_gt hr_pos]; ring
  have hy_eq : y' = (yc : ℝ) + (r : ℝ) * η := by
    dsimp [η]; field_simp [ne_of_gt hr_pos]; ring
  have haff := evalResidual2DAff_sound hξ hη hx_eq hy_eq
  have hrange := Aff2.mem_range hξ hη haff
  have hlo : (-(1 / 80 : ℝ)) ≤ ((evalResidual2DAff xc r yc r).lo : ℝ) := by
    have h1 : ((-(1 / 80 : ℚ)) : ℝ) ≤ ((evalResidual2DAff xc r yc r).lo : ℝ) := by
      dsimp [xc, yc, r]; exact_mod_cast hcell.1
    push_cast at h1; linarith
  have hhi : ((evalResidual2DAff xc r yc r).hi : ℝ) ≤ (1 / 80 : ℝ) := by
    have h1 : ((evalResidual2DAff xc r yc r).hi : ℝ) ≤ ((1 / 80 : ℚ) : ℝ) := by
      dsimp [xc, yc, r]; exact_mod_cast hcell.2
    push_cast at h1; linarith
  exact abs_le.mpr ⟨le_trans hlo hrange.1, le_trans hrange.2 hhi⟩

/-- **Flagship 2D Elliptic PINN Theorem — 48× Sharper Global L∞ Error Bound**:
For *every* true `C^{2,2}` solution `u_true` of `-∂_xx u - 2 ∂_yy u + 4 u = f`
with zero Dirichlet BCs on all 4 edges of `[0, 1]²`, our trained 2D ReLU³ PINN satisfies:
`∀ x ∈ [0, 1], ∀ y ∈ [0, 1], |elliptic2DPinn x y - u_true x y| ≤ (1/320) y(1-y) ≤ 1/1280 = 0.00078125`
(**1.5% of peak**!). -/
theorem elliptic2DPinn_true_solution_error_bound
    {v v_x v_xx v_y v_yy : ℝ → ℝ → ℝ}
    (hv_cont : ContinuousOn (fun p : ℝ × ℝ => v p.1 p.2) (Set.Icc 0 1 ×ˢ Set.Icc 0 1))
    (hbx0 : ∀ y ∈ Set.Icc (0 : ℝ) 1, v 0 y = 0)
    (hbx1 : ∀ y ∈ Set.Icc (0 : ℝ) 1, v 1 y = 0)
    (hby0 : ∀ x ∈ Set.Icc (0 : ℝ) 1, v x 0 = 0)
    (hby1 : ∀ x ∈ Set.Icc (0 : ℝ) 1, v x 1 = 0)
    (hvdx : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ y ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt (fun s => v s y) (v_x x y) x)
    (hvdxx : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ y ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt (fun s => v_x s y) (v_xx x y) x)
    (hvdy : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ y ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt (fun t => v x t) (v_y x y) y)
    (hvdyy : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ y ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt (fun t => v_y x t) (v_yy x y) y)
    (hv_pde : ∀ x ∈ Set.Ioo (0 : ℝ) 1, ∀ y ∈ Set.Ioo (0 : ℝ) 1,
      -1 * v_xx x y - 2 * v_yy x y + 4 * v x y - elliptic2DSource x y = 0) :
    ∀ x ∈ Set.Icc (0 : ℝ) 1, ∀ y ∈ Set.Icc (0 : ℝ) 1,
      |elliptic2DPinn x y - v x y| ≤ (1 / 320 : ℝ) * (y * (1 - y)) ∧
      |elliptic2DPinn x y - v x y| ≤ (1 / 1280 : ℝ) := by
  intro x hx y hy
  have herr := elliptic2D_barrier_error_bound
    (ε := 1 / 80) (by norm_num)
    (f := elliptic2DSource)
    (u := elliptic2DPinn) (u_x := elliptic2DPinnDx) (u_xx := elliptic2DPinnDxx)
    (u_y := elliptic2DPinnDy) (u_yy := elliptic2DPinnDyy)
    (v := v) (v_x := v_x) (v_xx := v_xx) (v_y := v_y) (v_yy := v_yy)
    elliptic2DPinn_continuous.continuousOn hv_cont
    (fun r hr => by rw [elliptic2DPinn_bc_x0, hbx0 r hr])
    (fun r hr => by rw [elliptic2DPinn_bc_x1, hbx1 r hr])
    (fun r hr => by rw [elliptic2DPinn_bc_y0, hby0 r hr])
    (fun r hr => by rw [elliptic2DPinn_bc_y1, hby1 r hr])
    (fun r _ s _ => elliptic2DPinn_hasDerivAt_x r s)
    (fun r _ s _ => elliptic2DPinn_hasDerivAt_xx r s)
    (fun r _ s _ => elliptic2DPinn_hasDerivAt_y r s)
    (fun r _ s _ => elliptic2DPinn_hasDerivAt_yy r s)
    hvdx hvdxx hvdy hvdyy
    (fun r hr s hs => by
      have hres := elliptic2DPinn_residual_bound (le_of_lt hr.1) (le_of_lt hr.2) (le_of_lt hs.1) (le_of_lt hs.2)
      unfold elliptic2DPinnResidual at hres
      simpa using hres)
    hv_pde
    x hx y hy
  exact ⟨by linarith [herr.1], by linarith [herr.2]⟩

end Noether.Library.Pinn2D

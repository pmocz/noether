import Noether
import Noether.Generated.OneLongStepError

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

private noncomputable def fluxR (a b c d e f h k g : ℝ) : ℝ × ℝ × ℝ × ℝ :=
  let w := fused_flux_17 (replicate a) (replicate b) (replicate c) (replicate d)
    (replicate e) (replicate f) (replicate h) (replicate k) g
  (w.1 (0, 0, ()), w.2.1 (0, 0, ()), w.2.2.1 (0, 0, ()), w.2.2.2 (0, 0, ()))

private noncomputable def primR (a b c d g : ℝ) : ℝ × ℝ × ℝ × ℝ :=
  let w := primitive_10 (replicate a) (replicate b) (replicate c) (replicate d) g
  (w.1 (0, 0, ()), w.2.1 (0, 0, ()), w.2.2.1 (0, 0, ()), w.2.2.2 (0, 0, ()))

private theorem flux1 (a b c d e f h k) (g) :
    fused_flux_17 a b c d e f h k g =
      (fun i => (fluxR (a i) (b i) (c i) (d i) (e i) (f i) (h i) (k i) g).1,
       fun i => (fluxR (a i) (b i) (c i) (d i) (e i) (f i) (h i) (k i) g).2.1,
       fun i => (fluxR (a i) (b i) (c i) (d i) (e i) (f i) (h i) (k i) g).2.2.1,
       fun i => (fluxR (a i) (b i) (c i) (d i) (e i) (f i) (h i) (k i) g).2.2.2) := rfl
private theorem flux2 (a b c d e f h k) (g) :
    fused_flux_18 a b c d e f h k g =
      (fun i => (fluxR (a i) (b i) (c i) (d i) (e i) (f i) (h i) (k i) g).1,
       fun i => (fluxR (a i) (b i) (c i) (d i) (e i) (f i) (h i) (k i) g).2.1,
       fun i => (fluxR (a i) (b i) (c i) (d i) (e i) (f i) (h i) (k i) g).2.2.1,
       fun i => (fluxR (a i) (b i) (c i) (d i) (e i) (f i) (h i) (k i) g).2.2.2) := rfl
private theorem prim1 (a b c d) (g) :
    primitive_10 a b c d g =
      (fun i => (primR (a i) (b i) (c i) (d i) g).1, fun i => (primR (a i) (b i) (c i) (d i) g).2.1,
       fun i => (primR (a i) (b i) (c i) (d i) g).2.2.1,
       fun i => (primR (a i) (b i) (c i) (d i) g).2.2.2) := rfl

/-! ### Gas that moves along `x` at speed 1, without pressure -/

private def dens (R : ℕ → ℕ → ℝ) {n m : ℕ} : Tensor [n, m] := fun q => R q.1 q.2.1
private noncomputable def heat (R : ℕ → ℕ → ℝ) {n m : ℕ} : Tensor [n, m] := fun q => 0.5 * R q.1 q.2.1
private def zero {n m : ℕ} : Tensor [n, m] := fun _ => 0

private theorem primR_gas {r : ℝ} (hr : r ≠ 0) (g : ℝ) : primR r r 0 (0.5 * r) g = (r, 1, 0, 0) := by
  simp only [primR, primitive_10, replicate, Pi.add_apply, Pi.sub_apply, Pi.mul_apply, Pi.div_apply]
  refine Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ ?_)) <;> dsimp only <;> field_simp <;> ring

/-- Across `x` the flux is the upwind one. -/
private theorem fluxR_x (a b g : ℝ) : fluxR a 1 0 0 b 1 0 0 g = (a, a, 0, 0.5 * a) := by
  simp only [fluxR, fused_flux_17, replicate, map, map₂, Pi.add_apply, Pi.sub_apply, Pi.mul_apply,
    Pi.div_apply, mul_zero, zero_div, Real.sqrt_zero, abs_one, max_self]
  refine Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ ?_)) <;> dsimp only <;> ring

/-- Across `y` nothing moves, whatever the densities. -/
private theorem fluxR_y (a b g : ℝ) : fluxR a 0 1 0 b 0 1 0 g = (0, 0, 0, 0) := by
  simp only [fluxR, fused_flux_17, replicate, map, map₂, Pi.add_apply, Pi.sub_apply, Pi.mul_apply,
    Pi.div_apply, mul_zero, zero_div, Real.sqrt_zero, abs_zero, max_self]
  refine Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ ?_)) <;> dsimp only <;> ring

private noncomputable def upwind (l : ℝ) (R : ℕ → ℕ → ℝ) (x y : ℕ) : ℝ :=
  let d k := 0.25 * (R (k + 1 + x) (2 + y) - R (k - 1 + x) (2 + y))
  R (2 + x) (2 + y) - l * ((R (2 + x) (2 + y) - l * d 2 + d 2) - (R (1 + x) (2 + y) - l * d 1 + d 1))

private theorem lit11 (x : ℕ) : 1 + (1 + x) = 2 + x := by omega
private theorem lit21 (x : ℕ) : 2 + (1 + x) = 3 + x := by omega

private theorem advance_gas (R : ℕ → ℕ → ℝ) (hR : ∀ x y, R x y ≠ 0) (g lx ly : ℝ) :
    advance_9 (dens R) (dens R) zero (heat R) g lx ly
      = (dens (upwind lx R), dens (upwind lx R), zero, heat (upwind lx R)) := by
  have e : ∀ x y, primR (R x y) (R x y) 0 (0.5 * R x y) g = (R x y, 1, 0, 0) :=
    fun x y => primR_gas (hR x y) g
  refine Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ ?_)) <;> funext ⟨i, j, u⟩ <;>
  simp only [advance_9, flux1, flux2, prim1, dens, heat, zero, slice0, slice1, Pi.add_apply,
      Pi.sub_apply, Pi.mul_apply, Pi.div_apply, replicate, Nat.zero_add, lit11, lit21, e,
      sub_self, mul_zero, zero_mul, add_zero, sub_zero, fluxR_x, fluxR_y, upwind, Nat.reduceAdd,
      Nat.reduceSub, one_mul]
  ring

/-- Density `a` in the first column of cells and `b` in the second, over and over. -/
private def two (a b : ℝ) (x _y : ℕ) : ℝ := if x % 2 = 0 then a else b

private theorem two_ne {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (x y : ℕ) : two a b x y ≠ 0 := by
  unfold two; split
  exacts [ha.ne', hb.ne']

private theorem pad_two (a b : ℝ) :
    (padWrap1 (padWrap0 (dens (two a b) : Tensor [2, 2]) 2 2 (m := 6)) 2 2 (p := 6))
      = dens (two a b) := by
  funext ⟨i, j, u⟩
  have h : ((i : ℕ) + 2 - 2 % 2) % 2 % 2 = i % 2 := by omega
  simp only [padWrap1, padWrap0, dens, two, h, Nat.zero_lt_two, dite_true]
private theorem pad_heat (a b : ℝ) :
    (padWrap1 (padWrap0 (heat (two a b) : Tensor [2, 2]) 2 2 (m := 6)) 2 2 (p := 6))
      = heat (two a b) := by
  funext ⟨i, j, u⟩
  have h : ((i : ℕ) + 2 - 2 % 2) % 2 % 2 = i % 2 := by omega
  simp only [padWrap1, padWrap0, heat, two, h, Nat.zero_lt_two, dite_true]
private theorem pad_zero :
    (padWrap1 (padWrap0 (zero : Tensor [2, 2]) 2 2 (m := 6)) 2 2 (p := 6)) = zero := by
  funext ⟨i, j, u⟩
  simp only [padWrap1, padWrap0, zero, Nat.zero_lt_two, dite_true]

private theorem upwind_two (l a b : ℝ) (x y : ℕ) :
    upwind l (two a b) x y = two (a - l * (a - b)) (b - l * (b - a)) x y := by
  rcases Nat.mod_two_eq_zero_or_one x with h | h
  · have h1 : (1 + x) % 2 = 1 := by omega
    have h2 : (2 + x) % 2 = 0 := by omega
    have h3 : (3 + x) % 2 = 1 := by omega
    simp only [upwind, two, h, h1, h2, h3, Nat.reduceAdd, Nat.reduceSub, Nat.zero_add]
    norm_num
  · have h1 : (1 + x) % 2 = 0 := by omega
    have h2 : (2 + x) % 2 = 1 := by omega
    have h3 : (3 + x) % 2 = 0 := by omega
    simp only [upwind, two, h, h1, h2, h3, Nat.reduceAdd, Nat.reduceSub, Nat.zero_add]
    norm_num

private theorem mix_pos {a b l : ℝ} (ha : 0 < a) (hb : 0 < b) (h0 : 0 ≤ l) (h1 : l ≤ 1) :
    0 < a - l * (a - b) := by
  have h : a - l * (a - b) = (1 - l) * a + l * b := by ring
  rw [h]
  rcases h0.eq_or_lt with rfl | h0
  · simpa using ha
  · have := mul_nonneg (sub_nonneg.mpr h1) ha.le
    have := mul_pos h0 hb
    linarith

private theorem step_two {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (g lx ly : ℝ) :
    conserved_step_2 (dens (two a b)) (dens (two a b)) zero (heat (two a b)) g lx ly =
      (dens (two (a - lx * (a - b)) (b - lx * (b - a))), dens (two (a - lx * (a - b)) (b - lx * (b - a))),
       zero, heat (two (a - lx * (a - b)) (b - lx * (b - a)))) := by
  have e : upwind lx (two a b) = two (a - lx * (a - b)) (b - lx * (b - a)) :=
    funext fun x => funext fun y => upwind_two ..
  simp only [conserved_step_2, pad_two, pad_heat, pad_zero, advance_gas _ (two_ne ha hb), e]

/-- The kernel's initial state. -/
private theorem start (rho : Tensor [2]) :
    (cols rho : Tensor [2, 2]) = dens (two (rho (0, ())) (rho (1, ()))) := by
  funext ⟨i, j, u⟩
  fin_cases i <;> rfl
private theorem start_zero (R : ℕ → ℕ → ℝ) : (replicate 0 * dens R : Tensor [2, 2]) = zero :=
  funext fun _ => zero_mul _
private theorem start_heat (R : ℕ → ℕ → ℝ) : (replicate 0.5 * dens R : Tensor [2, 2]) = heat R := rfl

private theorem error_eq (rho : Tensor [2]) (gamma lx ly : ℝ) (h0 : ∀ i, rho i > 0) (h1 : lx ≥ 0)
    (h2 : lx ≤ 1) : one_long_step_error rho gamma lx ly = jumps rho gamma lx ly := by
  have ha : 0 < rho (0, ()) := h0 _
  have hb : 0 < rho (1, ()) := h0 _
  simp only [one_long_step_error, jumps, start, start_zero, start_heat]
  generalize rho (0, ()) = a at *
  generalize rho (1, ()) = b at *
  simp only [step_two ha hb, step_two (mix_pos ha hb h1 h2) (mix_pos hb ha h1 h2), one_long_step]
  funext ⟨i, j, u⟩
  fin_cases i
  · change (a - 2 * lx * (a - b))
      - (a - lx * (a - b) - lx * (a - lx * (a - b) - (b - lx * (b - a)))) = 2 * lx * lx * (b - a)
    ring
  · change (b - 2 * lx * (b - a))
      - (b - lx * (b - a) - lx * (b - lx * (b - a) - (a - lx * (a - b)))) = 2 * lx * lx * (a - b)
    ring

-- noether: one_long_step_error_equivalent_jumps stmt-hash=3f53660333d3
theorem one_long_step_error_equivalent_jumps (rho : Tensor [2]) (gamma : ℝ) (lx : ℝ) (ly : ℝ) (hyp0 : ∀ i, ((rho : Tensor [2]) i) > (0 : ℝ)) (hyp1 : lx ≥ (0 : ℝ)) (hyp2 : lx ≤ (1 : ℝ)) :
    ((one_long_step_error rho gamma lx ly) : Tensor [2, 2]) = ((jumps rho gamma lx ly) : Tensor [2, 2]) := by
  exact error_eq rho gamma lx ly hyp0 hyp1 hyp2

end Noether.Generated

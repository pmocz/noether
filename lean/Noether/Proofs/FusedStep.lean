import Noether
import Noether.Generated.FusedStep

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

/-- The array whose entry `(i, j)` is `T (a + i) (b + j)`. -/
private def sample (T : ℕ → ℕ → ℝ) (a b : ℕ) {n m : ℕ} : Tensor [n, m] :=
  fun q => T (a + q.1) (b + q.2.1)

private noncomputable def fluxR (a b c d e f h k g : ℝ) : ℝ × ℝ × ℝ × ℝ :=
  let w := fused_flux (n := 0) (m := 1) (replicate a) (replicate b) (replicate c) (replicate d)
    (replicate e) (replicate f) (replicate h) (replicate k) g
  (w.1 (0, 0, ()), w.2.1 (0, 0, ()), w.2.2.1 (0, 0, ()), w.2.2.2 (0, 0, ()))

private noncomputable def primR (a b c d g : ℝ) : ℝ × ℝ × ℝ × ℝ :=
  let w := primitive (n := 0) (m := 0) (replicate a) (replicate b) (replicate c) (replicate d) g
  (w.1 (0, 0, ()), w.2.1 (0, 0, ()), w.2.2.1 (0, 0, ()), w.2.2.2 (0, 0, ()))

section
variable {n m : ℕ}
private theorem flux1 (a b c d e f h k : Tensor [n+1, m]) (g) :
    fused_flux a b c d e f h k g =
      (fun i => (fluxR (a i) (b i) (c i) (d i) (e i) (f i) (h i) (k i) g).1,
       fun i => (fluxR (a i) (b i) (c i) (d i) (e i) (f i) (h i) (k i) g).2.1,
       fun i => (fluxR (a i) (b i) (c i) (d i) (e i) (f i) (h i) (k i) g).2.2.1,
       fun i => (fluxR (a i) (b i) (c i) (d i) (e i) (f i) (h i) (k i) g).2.2.2) := rfl
private theorem flux2 (a b c d e f h k : Tensor [n, m+1]) (g) :
    fused_flux_2 a b c d e f h k g =
      (fun i => (fluxR (a i) (b i) (c i) (d i) (e i) (f i) (h i) (k i) g).1,
       fun i => (fluxR (a i) (b i) (c i) (d i) (e i) (f i) (h i) (k i) g).2.1,
       fun i => (fluxR (a i) (b i) (c i) (d i) (e i) (f i) (h i) (k i) g).2.2.1,
       fun i => (fluxR (a i) (b i) (c i) (d i) (e i) (f i) (h i) (k i) g).2.2.2) := rfl
private theorem prim1 (a b c d : Tensor [n+4, m+4]) (g) :
    primitive a b c d g =
      (fun i => (primR (a i) (b i) (c i) (d i) g).1, fun i => (primR (a i) (b i) (c i) (d i) g).2.1,
       fun i => (primR (a i) (b i) (c i) (d i) g).2.2.1,
       fun i => (primR (a i) (b i) (c i) (d i) g).2.2.2) := rfl
end

private theorem lit11 (x : ℕ) : 1 + (1 + x) = 2 + x := by omega
private theorem lit21 (x : ℕ) : 2 + (1 + x) = 3 + x := by omega
private theorem lit31 (x : ℕ) : 3 + (1 + x) = 4 + x := by omega
private theorem litr1 (x : ℕ) : x + 1 = 1 + x := by omega
private theorem litr2 (x : ℕ) : x + 2 = 2 + x := by omega
private theorem litr3 (x : ℕ) : x + 3 = 3 + x := by omega
private theorem litr4 (x : ℕ) : x + 4 = 4 + x := by omega

/-- `t` repeated over the whole plane. -/
private def per {n m : ℕ} (t : Tensor [n, m]) (x y : ℕ) : ℝ :=
  if h : 0 < n ∧ 0 < m then t (⟨x % n, Nat.mod_lt _ h.1⟩, ⟨y % m, Nat.mod_lt _ h.2⟩, ()) else 0

private def Periodic (n m : ℕ) (T : ℕ → ℕ → ℝ) : Prop :=
  ∀ x y x' y', x ≡ x' [MOD n] → y ≡ y' [MOD m] → T x y = T x' y'

private theorem per_periodic {n m : ℕ} (t : Tensor [n, m]) : Periodic n m (per t) := by
  intro x y x' y' hx hy
  have hx : x % n = x' % n := hx
  have hy : y % m = y' % m := hy
  simp only [per, hx, hy]

/-- Ghost cells are a window on the periodic field. -/
private theorem pad_eq {n m N M : ℕ} (t : Tensor [n, m]) (h : ℕ) (h0 : h + n + h = N)
    (h1 : h + m + h = M) :
    padWrap1 (padWrap0 t h h h0) h h h1 = sample (per t) (n - h % n) (m - h % m) := by
  funext ⟨i, j, u⟩
  by_cases hn : 0 < n
  · by_cases hm : 0 < m
    · have e1 := Nat.mod_lt h hn
      have e2 := Nat.mod_lt h hm
      have a1 : (i : ℕ) + n - h % n = n - h % n + i := by omega
      have a2 : (j : ℕ) + m - h % m = m - h % m + j := by omega
      simp only [padWrap1, padWrap0, sample, per, hn, hm, a1, a2, and_self, dite_true]
      rfl
    · simp [padWrap1, sample, per, hm]
  · simp [padWrap1, padWrap0, sample, per, hn]

/-! ### Neighbours on the periodic grid -/

private theorem up_down {n : ℕ} (i : Fin n) : rollPerm n (-1) (rollPerm n 1 i) = i := by
  have h := congrArg (fun e => e i) (rollPerm_add n 1 (-1))
  simpa using h
private theorem down_up {n : ℕ} (i : Fin n) : rollPerm n 1 (rollPerm n (-1) i) = i := by
  have h := congrArg (fun e => e i) (rollPerm_add n (-1) 1)
  simpa using h

private theorem up_val {n : ℕ} (i : Fin n) : (i : ℕ) + 1 ≡ (rollPerm n (-1) i : ℕ) [MOD n] := by
  cases n with
  | zero => exact i.elim0
  | succ m =>
    have h : ((rollPerm (m + 1) (-1) i : Fin (m + 1)) : ℕ)
        = ((show ZMod (m + 1) from i) + 1).val := by
      show ((show ZMod (m + 1) from i) + -((-1 : ℤ) : ZMod (m + 1))).val = _
      rw [Int.cast_neg, Int.cast_one, neg_neg]
    rw [h, ZMod.val_add, ZMod.val_one_eq_one_mod]
    exact ((Nat.mod_modEq _ _).trans ((Nat.mod_modEq 1 _).add_left _)).symm

private theorem down_val {n : ℕ} (i : Fin n) : (rollPerm n 1 i : ℕ) + 1 ≡ i [MOD n] := by
  simpa only [up_down] using up_val (rollPerm n 1 i)

/-- Position `k` of the five cells around `i`. -/
private def nb {n : ℕ} (k : ℕ) (i : Fin n) : Fin n := match k with
  | 0 => rollPerm n 1 (rollPerm n 1 i)
  | 1 => rollPerm n 1 i
  | 2 => i
  | 3 => rollPerm n (-1) i
  | _ => rollPerm n (-1) (rollPerm n (-1) i)

private theorem nb_val {n : ℕ} (k : ℕ) (hk : k ≤ 4) (i : Fin n) :
    (n - 2 % n + (k + i)) % n = (nb k i : ℕ) := by
  have hn := i.pos
  have c : n - 2 % n + 2 ≡ 0 [MOD n] := by
    have h1 : n - 2 % n + 2 % n = n := by have := Nat.mod_lt 2 hn; omega
    have h2 : n - 2 % n + 2 ≡ n - 2 % n + 2 % n [MOD n] := (Nat.mod_modEq 2 n).symm.add_left _
    exact h2.trans (by rw [h1]; simp [Nat.ModEq])
  have key : n - 2 % n + (k + i) ≡ nb k i [MOD n] := by
    refine Nat.ModEq.add_right_cancel' 2 ?_
    have h3 : n - 2 % n + (k + i) + 2 ≡ k + i [MOD n] := by
      have := c.add_right (k + i)
      rw [Nat.zero_add] at this
      rwa [Nat.add_right_comm] at this
    refine h3.trans ?_
    interval_cases k <;> simp only [nb]
    · rw [Nat.zero_add]
      exact ((down_val i).symm.trans ((down_val (rollPerm n 1 i)).symm.add_right 1))
    · rw [Nat.add_comm 1]
      exact (down_val i).symm.add_right 1
    · rw [Nat.add_comm 2]
    · have := (up_val i).add_right 2
      rwa [Nat.add_assoc, Nat.add_comm (i : ℕ)] at this
    · have := ((up_val i).add_right 1).trans (up_val (rollPerm n (-1) i)) |>.add_right 2
      rwa [Nat.add_assoc, Nat.add_assoc, Nat.add_comm (i : ℕ)] at this
  rw [show (n - 2 % n + (k + i)) % n = (nb k i : ℕ) % n from key, Nat.mod_eq_of_lt (nb k i).isLt]

private theorem per_nb {n m : ℕ} (t : Tensor [n, m]) (k l : ℕ) (hk : k ≤ 4) (hl : l ≤ 4)
    (i : Fin n) (j : Fin m) :
    per t (n - 2 % n + (k + i)) (m - 2 % m + (l + j)) = t (nb k i, nb l j, ()) := by
  simp only [per, i.pos, j.pos, and_self, dite_true, nb_val k hk, nb_val l hl]

private theorem per_nb0 {n m : ℕ} (t : Tensor [n, m]) (l : ℕ) (hl : l ≤ 4) (i : Fin n) (j : Fin m) :
    per t (n - 2 % n + i) (m - 2 % m + (l + j)) = t (nb 0 i, nb l j, ()) := by
  simpa only [Nat.zero_add] using per_nb t 0 l (by omega) hl i j

private theorem per_nb1 {n m : ℕ} (t : Tensor [n, m]) (k : ℕ) (hk : k ≤ 4) (i : Fin n) (j : Fin m) :
    per t (n - 2 % n + (k + i)) (m - 2 % m + j) = t (nb k i, nb 0 j, ()) := by
  simpa only [Nat.zero_add] using per_nb t k 0 hk (by omega) i j

/-! ### The algebra, on real numbers -/

private noncomputable def afluxR (a b c d e f h k g : ℝ) : ℝ × ℝ × ℝ × ℝ :=
  let w := adirondax_flux (n := 1) (m := 1) (replicate a) (replicate b) (replicate c) (replicate d)
    (replicate e) (replicate f) (replicate h) (replicate k) g
  (w.1 (0, 0, ()), w.2.1 (0, 0, ()), w.2.2.1 (0, 0, ()), w.2.2.2 (0, 0, ()))

private theorem aflux1 {n m : ℕ} (a b c d e f h k : Tensor [n, m]) (g) :
    adirondax_flux a b c d e f h k g =
      (fun i => (afluxR (a i) (b i) (c i) (d i) (e i) (f i) (h i) (k i) g).1,
       fun i => (afluxR (a i) (b i) (c i) (d i) (e i) (f i) (h i) (k i) g).2.1,
       fun i => (afluxR (a i) (b i) (c i) (d i) (e i) (f i) (h i) (k i) g).2.2.1,
       fun i => (afluxR (a i) (b i) (c i) (d i) (e i) (f i) (h i) (k i) g).2.2.2) := rfl

private theorem aflux_eq (a b c d e f h k g : ℝ) : afluxR a b c d e f h k g = fluxR a b c d e f h k g := by
  simp only [afluxR, fluxR, adirondax_flux, fused_flux, map, map₂, replicate, Pi.add_apply,
    Pi.sub_apply, Pi.mul_apply, Pi.div_apply]
  refine Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ ?_)) <;> dsimp only <;> ring

private theorem primR_conserved {r g : ℝ} (hr : r ≠ 0) (hg : g - 1 ≠ 0) (u v p : ℝ) :
    primR r (r * u) (r * v) (p / (g - 1) + 0.5 * r * (u * u + v * v)) g = (r, u, v, p) := by
  simp only [primR, primitive, replicate, Pi.add_apply, Pi.sub_apply, Pi.mul_apply, Pi.div_apply]
  refine Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ ?_)) <;> dsimp only <;> field_simp
  ring

section
variable {dt dx dy : ℝ} (hx : dx ≠ 0) (hy : dy ≠ 0)
include hx in
private theorem half (d : ℝ) : d / (2 * dx) * dx / 2 = 0.25 * d := by field_simp; ring
include hx hy
private theorem half_r (r u v a b c e : ℝ) :
    r - 0.5 * dt * (u * (a / (2 * dx)) + v * (b / (2 * dy)) + r * (c / (2 * dx) + e / (2 * dy)))
      = r - (dt / dx * (u * (0.25 * a) + r * (0.25 * c)) + dt / dy * (v * (0.25 * b) + r * (0.25 * e))) := by
  field_simp; ring
private theorem half_u (r u v a b c : ℝ) :
    u - 0.5 * dt * (u * (a / (2 * dx)) + v * (b / (2 * dy)) + 1 / r * (c / (2 * dx)))
      = u - (dt / dx * (u * (0.25 * a) + 1 / r * (0.25 * c)) + dt / dy * (v * (0.25 * b))) := by
  generalize 1 / r = q; field_simp; ring
private theorem half_v (r u v a b c : ℝ) :
    v - 0.5 * dt * (u * (a / (2 * dx)) + v * (b / (2 * dy)) + 1 / r * (c / (2 * dy)))
      = v - (dt / dx * (u * (0.25 * a)) + dt / dy * (v * (0.25 * b) + 1 / r * (0.25 * c))) := by
  generalize 1 / r = q; field_simp; ring
private theorem half_p (p g u v a b c e : ℝ) :
    p - 0.5 * dt * (g * p * (c / (2 * dx) + e / (2 * dy)) + u * (a / (2 * dx)) + v * (b / (2 * dy)))
      = p - (dt / dx * (g * p * (0.25 * c) + u * (0.25 * a))
          + dt / dy * (g * p * (0.25 * e) + v * (0.25 * b))) := by
  field_simp; ring
/-- The cell's volume cancels from the update. -/
private theorem update_eq (q f f' h h' : ℝ) :
    q * (dx * dy) + dt * (-(dy * f) + dy * f') + dt * (-(dx * h) + dx * h')
      = (q - (dt / dx * (f - f') + dt / dy * (h - h'))) * (dx * dy) := by
  field_simp; ring
end

private theorem velocity_eq {vol : ℝ} (hv : vol ≠ 0) (q r : ℝ) : q * vol / r / vol = q * (1 / r) := by
  field_simp
/-- Also at zero density, where both sides read `0`. -/
private theorem pressure_eq (r x y : ℝ) :
    0.5 * r * (x * (1 / r) * (x * (1 / r)) + y * (1 / r) * (y * (1 / r)))
      = 0.5 * (x * (x * (1 / r)) + y * (y * (1 / r))) := by
  rcases eq_or_ne r 0 with rfl | hr
  · simp
  · field_simp

private theorem ext2 {n m : ℕ} {a b : Tensor [n, m]} (h : ∀ i j, a (i, j, ()) = b (i, j, ())) :
    a = b :=
  funext fun ⟨i, j, _⟩ => h i j

/-- One fused step is one step of adirondax. -/
private theorem fused_step_eq {m n : ℕ} (rho vx vy p : Tensor [n, m]) (gamma dt dx dy : ℝ)
    (hr : ∀ i, rho i > 0) (hg : gamma > 1) (hx : dx > 0) (hy : dy > 0) :
    fused_step rho vx vy p gamma dt dx dy = adirondax_step rho vx vy p gamma dt dx dy := by
  have hx := hx.ne'
  have hy := hy.ne'
  have hg : gamma - 1 ≠ 0 := by linarith
  have hr : ∀ i, rho i ≠ 0 := fun i => (hr i).ne'
  have hv : dx * dy ≠ 0 := mul_ne_zero hx hy
  refine Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ ?_)) <;> refine ext2 fun i j => ?_ <;>
    simp only [fused_step, conserved_step, pad_eq, advance, flux1, flux2, prim1, sample, slice0,
      slice1, Pi.add_apply, Pi.sub_apply, Pi.mul_apply, Pi.div_apply, replicate,
      Nat.zero_add, primitive_2, lit11, lit21, lit31, per_nb, per_nb0, per_nb1, Nat.reduceLeDiff, conserved, nb,
      primR_conserved (hr _) hg, adirondax_step, aflux1, aflux_eq, roll0, roll1, map, up_down,
      down_up, pow_two, half hx, half hy, half_r hx hy, half_u hx hy, half_v hx hy, half_p hx hy,
      update_eq hx hy, mul_div_cancel_right₀ _ hv, velocity_eq hv, pressure_eq]

-- noether: fused_step_equivalent_adirondax_step stmt-hash=49504cf8d698
theorem fused_step_equivalent_adirondax_step {m n : ℕ} (rho : Tensor [n, m]) (vx : Tensor [n, m]) (vy : Tensor [n, m]) (p : Tensor [n, m]) (gamma : ℝ) (dt : ℝ) (dx : ℝ) (dy : ℝ) (hyp0 : ∀ i, ((rho : Tensor [n, m]) i) > (0 : ℝ)) (hyp1 : gamma > (1 : ℝ)) (hyp2 : dx > (0 : ℝ)) (hyp3 : dy > (0 : ℝ)) :
    ((((fused_step rho vx vy p gamma dt dx dy)).1 : Tensor [n, m]) = (((adirondax_step rho vx vy p gamma dt dx dy)).1 : Tensor [n, m])) ∧ ((((fused_step rho vx vy p gamma dt dx dy)).2.1 : Tensor [n, m]) = (((adirondax_step rho vx vy p gamma dt dx dy)).2.1 : Tensor [n, m])) ∧ ((((fused_step rho vx vy p gamma dt dx dy)).2.2.1 : Tensor [n, m]) = (((adirondax_step rho vx vy p gamma dt dx dy)).2.2.1 : Tensor [n, m])) ∧ ((((fused_step rho vx vy p gamma dt dx dy)).2.2.2 : Tensor [n, m]) = (((adirondax_step rho vx vy p gamma dt dx dy)).2.2.2 : Tensor [n, m])) := by
  rw [fused_step_eq rho vx vy p gamma dt dx dy hyp0 hyp1 hyp2 hyp3]
  exact ⟨rfl, rfl, rfl, rfl⟩

end Noether.Generated

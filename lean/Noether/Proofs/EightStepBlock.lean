import Noether
import Noether.Generated.EightStepBlock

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

/-- What `advance` makes of the 5 x 5 cells from `(a, b)` on. -/
private noncomputable def cell (R X Y E : ℕ → ℕ → ℝ) (g lx ly : ℝ) (a b : ℕ) : ℝ × ℝ × ℝ × ℝ :=
  let w := advance (n := 1) (m := 1) (sample R a b) (sample X a b) (sample Y a b) (sample E a b) g lx ly
  (w.1 (0, 0, ()), w.2.1 (0, 0, ()), w.2.2.1 (0, 0, ()), w.2.2.2 (0, 0, ()))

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

private theorem advance8 {n m : ℕ} : @advance_2 m n = @advance (m + 4) (n + 4) := rfl
private theorem advance1 {n m : ℕ} : @advance_3 m n = @advance (m + 28) (n + 28) := rfl
private theorem advance2 {n m : ℕ} : @advance_4 m n = @advance (m + 24) (n + 24) := rfl
private theorem advance3 {n m : ℕ} : @advance_5 m n = @advance (m + 20) (n + 20) := rfl
private theorem advance4 {n m : ℕ} : @advance_6 m n = @advance (m + 16) (n + 16) := rfl
private theorem advance5 {n m : ℕ} : @advance_7 m n = @advance (m + 12) (n + 12) := rfl
private theorem advance6 {n m : ℕ} : @advance_8 m n = @advance (m + 8) (n + 8) := rfl

private theorem lit11 (x : ℕ) : 1 + (1 + x) = 2 + x := by omega
private theorem lit21 (x : ℕ) : 2 + (1 + x) = 3 + x := by omega
private theorem lit31 (x : ℕ) : 3 + (1 + x) = 4 + x := by omega
private theorem litr1 (x : ℕ) : x + 1 = 1 + x := by omega
private theorem litr2 (x : ℕ) : x + 2 = 2 + x := by omega
private theorem litr3 (x : ℕ) : x + 3 = 3 + x := by omega
private theorem litr4 (x : ℕ) : x + 4 = 4 + x := by omega

/-- Stepping is local: cell `(i, j)` of the result depends on the 5 x 5 cells around it, and in
the same way everywhere. -/
private theorem advance_sample {n m : ℕ} (R X Y E : ℕ → ℕ → ℝ) (g lx ly : ℝ) (a b : ℕ) :
    advance (n := n) (m := m) (sample R a b) (sample X a b) (sample Y a b) (sample E a b) g lx ly =
      (sample (fun x y => (cell R X Y E g lx ly x y).1) a b,
       sample (fun x y => (cell R X Y E g lx ly x y).2.1) a b,
       sample (fun x y => (cell R X Y E g lx ly x y).2.2.1) a b,
       sample (fun x y => (cell R X Y E g lx ly x y).2.2.2) a b) := by
  refine Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ ?_)) <;> funext ⟨i, j, u⟩ <;>
  · simp only [cell, advance, flux1, flux2, prim1, sample, slice0, slice1, Pi.add_apply,
      Pi.sub_apply, Pi.mul_apply, Pi.div_apply, replicate, Fin.val_zero, Nat.add_assoc,
      Nat.add_zero, Nat.zero_add, Nat.reduceAdd, lit11, lit21, lit31]
    simp only [litr1, litr2, litr3, litr4]

/-! ### Periodic fields -/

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

/-- The four conserved fields on the whole plane. -/
private abbrev Plane := (ℕ → ℕ → ℝ) × (ℕ → ℕ → ℝ) × (ℕ → ℕ → ℝ) × (ℕ → ℕ → ℝ)
private abbrev Grid (n m : ℕ) := Tensor [n, m] × Tensor [n, m] × Tensor [n, m] × Tensor [n, m]

private noncomputable def next (g lx ly : ℝ) (S : Plane) : Plane :=
  (fun x y => (cell S.1 S.2.1 S.2.2.1 S.2.2.2 g lx ly x y).1,
   fun x y => (cell S.1 S.2.1 S.2.2.1 S.2.2.2 g lx ly x y).2.1,
   fun x y => (cell S.1 S.2.1 S.2.2.1 S.2.2.2 g lx ly x y).2.2.1,
   fun x y => (cell S.1 S.2.1 S.2.2.1 S.2.2.2 g lx ly x y).2.2.2)

private def look (S : Plane) (a b : ℕ) {n m : ℕ} : Grid n m :=
  (sample S.1 a b, sample S.2.1 a b, sample S.2.2.1 a b, sample S.2.2.2 a b)

private def plane {n m : ℕ} (s : Grid n m) : Plane := (per s.1, per s.2.1, per s.2.2.1, per s.2.2.2)

private def PeriodicP (n m : ℕ) (S : Plane) : Prop :=
  Periodic n m S.1 ∧ Periodic n m S.2.1 ∧ Periodic n m S.2.2.1 ∧ Periodic n m S.2.2.2

private noncomputable def adv {n m : ℕ} (g lx ly : ℝ) (s : Grid (n + 4) (m + 4)) : Grid n m :=
  advance s.1 s.2.1 s.2.2.1 s.2.2.2 g lx ly

private theorem adv_look {n m : ℕ} (g lx ly : ℝ) (S : Plane) (a b : ℕ) :
    adv (n := n) (m := m) g lx ly (look S a b) = look (next g lx ly S) a b :=
  advance_sample ..

private theorem sample_periodic {n m N M : ℕ} {T : ℕ → ℕ → ℝ} (h : Periodic n m T)
    {a b a' b' : ℕ} (ha : a ≡ a' [MOD n]) (hb : b ≡ b' [MOD m]) :
    (sample T a b : Tensor [N, M]) = sample T a' b' :=
  funext fun _ => h _ _ _ _ (ha.add_right _) (hb.add_right _)

private theorem look_periodic {n m N M : ℕ} {S : Plane} (h : PeriodicP n m S)
    {a b a' b' : ℕ} (ha : a ≡ a' [MOD n]) (hb : b ≡ b' [MOD m]) :
    (look S a b : Grid N M) = look S a' b' := by
  simp only [look, sample_periodic h.1 ha hb, sample_periodic h.2.1 ha hb,
    sample_periodic h.2.2.1 ha hb, sample_periodic h.2.2.2 ha hb]

private theorem next_periodic {n m : ℕ} {S : Plane} (h : PeriodicP n m S) (g lx ly : ℝ) :
    PeriodicP n m (next g lx ly S) := by
  have key : ∀ x y x' y', x ≡ x' [MOD n] → y ≡ y' [MOD m] →
      cell S.1 S.2.1 S.2.2.1 S.2.2.2 g lx ly x y = cell S.1 S.2.1 S.2.2.1 S.2.2.2 g lx ly x' y' := by
    intro x y x' y' hx hy
    simp only [cell, sample_periodic h.1 hx hy, sample_periodic h.2.1 hx hy,
      sample_periodic h.2.2.1 hx hy, sample_periodic h.2.2.2 hx hy]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> intro x y x' y' hx hy <;> simp only [next, key x y x' y' hx hy]

private theorem iter_periodic {n m : ℕ} {S : Plane} (h : PeriodicP n m S) (g lx ly : ℝ) (k : ℕ) :
    PeriodicP n m ((next g lx ly)^[k] S) := by
  induction k with
  | zero => exact h
  | succ k ih => rw [Function.iterate_succ_apply']; exact next_periodic ih g lx ly

/-- One separate step, as adirondax takes it: two ghost cells, then `advance`. -/
private noncomputable def one {n m : ℕ} (g lx ly : ℝ) (s : Grid n m) : Grid n m :=
  adv g lx ly (look (plane s) (n - 2 % n) (m - 2 % m))

private theorem conserved_step_eq {n m : ℕ} (g lx ly : ℝ) (s : Grid n m) :
    conserved_step s.1 s.2.1 s.2.2.1 s.2.2.2 g lx ly = one g lx ly s := by
  simp only [conserved_step, pad_eq]; rfl

private theorem per_sample {n m : ℕ} {T : ℕ → ℕ → ℝ} (h : Periodic n m T) (hn : 0 < n) (hm : 0 < m)
    (a b x y : ℕ) : per (sample T a b : Tensor [n, m]) x y = T (a + x) (b + y) := by
  simp only [per, hn, hm, and_self, dite_true, sample]
  exact h _ _ _ _ ((Nat.mod_modEq _ _).add_left _) ((Nat.mod_modEq _ _).add_left _)

private theorem sample_shift (T : ℕ → ℕ → ℝ) (a b c d : ℕ) {n m : ℕ} :
    (sample (fun x y => T (a + x) (b + y)) c d : Tensor [n, m]) = sample T (a + c) (b + d) := by
  funext q; simp only [sample, Nat.add_assoc]

private theorem cell_shift (R X Y E : ℕ → ℕ → ℝ) (g lx ly : ℝ) (a b x y : ℕ) :
    cell (fun x y => R (a + x) (b + y)) (fun x y => X (a + x) (b + y))
      (fun x y => Y (a + x) (b + y)) (fun x y => E (a + x) (b + y)) g lx ly x y
      = cell R X Y E g lx ly (a + x) (b + y) := by
  simp only [cell, sample_shift]

private def shift (a b : ℕ) (S : Plane) : Plane :=
  (fun x y => S.1 (a + x) (b + y), fun x y => S.2.1 (a + x) (b + y),
   fun x y => S.2.2.1 (a + x) (b + y), fun x y => S.2.2.2 (a + x) (b + y))

private theorem next_shift (g lx ly : ℝ) (a b : ℕ) (S : Plane) :
    next g lx ly (shift a b S) = shift a b (next g lx ly S) := by
  simp only [next, shift, cell_shift]

private theorem plane_look {n m : ℕ} {S : Plane} (h : PeriodicP n m S) (hn : 0 < n) (hm : 0 < m)
    (a b : ℕ) : plane (look S a b : Grid n m) = shift a b S := by
  simp only [plane, look, shift]
  refine Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ ?_)) <;> funext x y
  exacts [per_sample h.1 hn hm .., per_sample h.2.1 hn hm .., per_sample h.2.2.1 hn hm ..,
    per_sample h.2.2.2 hn hm ..]

private theorem look_shift (a b c d : ℕ) (S : Plane) {n m : ℕ} :
    (look (shift a b S) c d : Grid n m) = look S (a + c) (b + d) := by
  simp only [look, shift, sample_shift]

/-- `k` separate steps are a window on `k` steps of the periodic plane. -/
private theorem steps_eq {n m : ℕ} (hn : 0 < n) (hm : 0 < m) (g lx ly : ℝ) (s : Grid n m) (k : ℕ) :
    (one g lx ly)^[k + 1] s = look ((next g lx ly)^[k + 1] (plane s))
      ((k + 1) * (n - 2 % n)) ((k + 1) * (m - 2 % m)) := by
  have hp : PeriodicP n m (plane s) :=
    ⟨per_periodic _, per_periodic _, per_periodic _, per_periodic _⟩
  induction k with
  | zero => simp only [Nat.zero_add, Function.iterate_one, one, adv_look, Nat.one_mul]
  | succ k ih =>
    rw [Function.iterate_succ_apply', ih, one, plane_look (iter_periodic hp ..) hn hm, adv_look,
      next_shift, look_shift, ← Function.iterate_succ_apply' (next g lx ly) (k + 1)]
    congr 1 <;> ring

/-- The offsets of the two windows differ by whole periods. -/
private theorem offset (n h k : ℕ) (hn : 0 < n) (hk : h = 2 * k) :
    n - h % n ≡ k * (n - 2 % n) [MOD n] := by
  have e : ∀ j, (n - j % n) + j ≡ 0 [MOD n] := by
    intro j
    have h1 : (n - j % n) + j % n = n := by have := Nat.mod_lt j hn; omega
    have h2 : (n - j % n) + j ≡ (n - j % n) + j % n [MOD n] := ((Nat.mod_modEq j n).symm).add_left _
    rw [h1] at h2
    exact h2.trans (by simp [Nat.ModEq])
  have a := e h
  have b := (e 2).mul_left k
  have c : (n - h % n) + h ≡ k * (n - 2 % n) + h [MOD n] := by
    refine a.trans ?_
    have : k * (n - 2 % n) + h = k * (n - 2 % n + 2) := by rw [hk]; ring
    rw [this]; simpa using b.symm
  exact Nat.ModEq.add_right_cancel' h c

private theorem grid_ext_empty {n m : ℕ} (h : ¬ (0 < n ∧ 0 < m)) (s t : Grid n m) : s = t := by
  have : IsEmpty (Idx [n, m]) := ⟨fun i => h ⟨i.1.pos, i.2.1.pos⟩⟩
  exact Subsingleton.elim _ _

/-- A block of `k` steps on ghost cells copied once is `k` separate steps. -/
private theorem block_eq {n m : ℕ} (g lx ly : ℝ) (s : Grid n m) (k h : ℕ) (hk : h = 2 * (k + 1)) :
    (look ((next g lx ly)^[k + 1] (plane s)) (n - h % n) (m - h % m) : Grid n m)
      = (one g lx ly)^[k + 1] s := by
  by_cases hp : 0 < n ∧ 0 < m
  · rw [steps_eq hp.1 hp.2]
    exact look_periodic (iter_periodic
      ⟨per_periodic _, per_periodic _, per_periodic _, per_periodic _⟩ ..)
      (offset n h _ hp.1 hk) (offset m h _ hp.2 hk)
  · exact grid_ext_empty hp _ _

attribute [local irreducible] advance advance_2 advance_3 advance_4 advance_5 advance_6
  advance_7 advance_8 conserved_step

private theorem eight_step_block_eq {m n : ℕ} (rho mx my en : Tensor [n, m]) (gamma lx ly : ℝ) :
    eight_step_block rho mx my en gamma lx ly = separate_steps_8 rho mx my en gamma lx ly := by
  have r : separate_steps_8 rho mx my en gamma lx ly
      = (one gamma lx ly)^[8] (rho, mx, my, en) := by
    simp only [Function.iterate_succ_apply', Function.iterate_zero, id, ← conserved_step_eq]
    rfl
  have l : eight_step_block rho mx my en gamma lx ly = adv gamma lx ly (adv gamma lx ly
      (adv gamma lx ly (adv gamma lx ly (adv gamma lx ly (adv gamma lx ly (adv gamma lx ly
      (adv gamma lx ly (look (plane (rho, mx, my, en)) (n - 16 % n) (m - 16 % m))))))))) := by
    simp only [eight_step_block, pad_eq, advance1, advance2, advance3, advance4, advance5,
      advance6, advance8]
    rfl
  rw [r, ← block_eq gamma lx ly (rho, mx, my, en) 7 16 rfl, l]
  simp only [adv_look]
  rfl

-- noether: eight_step_block_equivalent_separate_steps_8 stmt-hash=3fa1fbc6cd06
theorem eight_step_block_equivalent_separate_steps_8 {m n : ℕ} (rho : Tensor [n, m]) (mx : Tensor [n, m]) (my : Tensor [n, m]) (en : Tensor [n, m]) (gamma : ℝ) (lx : ℝ) (ly : ℝ) :
    ((((eight_step_block rho mx my en gamma lx ly)).1 : Tensor [n, m]) = (((separate_steps_8 rho mx my en gamma lx ly)).1 : Tensor [n, m])) ∧ ((((eight_step_block rho mx my en gamma lx ly)).2.1 : Tensor [n, m]) = (((separate_steps_8 rho mx my en gamma lx ly)).2.1 : Tensor [n, m])) ∧ ((((eight_step_block rho mx my en gamma lx ly)).2.2.1 : Tensor [n, m]) = (((separate_steps_8 rho mx my en gamma lx ly)).2.2.1 : Tensor [n, m])) ∧ ((((eight_step_block rho mx my en gamma lx ly)).2.2.2 : Tensor [n, m]) = (((separate_steps_8 rho mx my en gamma lx ly)).2.2.2 : Tensor [n, m])) := by
  rw [eight_step_block_eq rho mx my en gamma lx ly]
  exact ⟨rfl, rfl, rfl, rfl⟩

end Noether.Generated

import Noether
import Noether.Generated.Doubled

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

/-- Along one line whose ends are zero, `Σ g g'` telescopes to nothing. -/
private theorem line {n : ℕ} (g D : Fin (n + 2) → ℝ)
    (h0 : g 0 = 0) (h1 : g (Fin.last (n + 1)) = 0)
    (hD : ∀ k : Fin n, D k.succ.castSucc = (g k.succ.succ - g k.castSucc.castSucc) * 0.5) :
    ∑ j, g j * D j = 0 := by
  rw [Fin.sum_univ_castSucc, h1, Fin.sum_univ_succ]
  simp only [Fin.castSucc_zero, h0, zero_mul, zero_add, add_zero, hD]
  let G : ℕ → ℝ := fun k => if h : k < n + 2 then g ⟨k, h⟩ else 0
  have hG : ∀ k (h : k < n + 2), G k = g ⟨k, h⟩ := fun k h => dite_eq_left h
  obtain ⟨p, hp⟩ : ∃ p : ℕ → ℝ, ∀ k, p k = 0.5 * (G k * G (k + 1)) := ⟨_, fun _ => rfl⟩
  have e : ∀ k : Fin n, g k.succ.castSucc * ((g k.succ.succ - g k.castSucc.castSucc) * 0.5)
      = p (k.val + 1) - p k.val := by
    intro k
    rw [hp, hp, hG k.val (by omega), hG (k.val + 1) (by omega), hG (k.val + 1 + 1) (by omega)]
    have x : k.succ.castSucc = (⟨k.val + 1, by omega⟩ : Fin (n + 2)) := rfl
    have y : k.succ.succ = (⟨k.val + 1 + 1, by omega⟩ : Fin (n + 2)) := rfl
    have z : k.castSucc.castSucc = (⟨k.val, by omega⟩ : Fin (n + 2)) := rfl
    rw [x, y, z]; ring
  rw [Finset.sum_congr rfl fun k _ => e k,
    Fin.sum_univ_eq_sum_range (fun k => p (k + 1) - p k) n, Finset.sum_range_sub, hp, hp,
    hG 0 (by omega), hG (n + 1) (by omega)]
  have a : g ⟨0, by omega⟩ = 0 := h0
  have b : g ⟨n + 1, by omega⟩ = 0 := h1
  rw [a, b]; ring

private theorem mid1 {n : ℕ} (X : Tensor [n + 2, n + 2]) (i : Fin (n + 2)) (k : Fin n) :
    gradient_alt2 X (i, k.succ.castSucc, ()) =
      (X (i, k.succ.succ, ()) - X (i, k.castSucc.castSucc, ())) * 0.5 := by
  have h1 : k.val + 1 < 1 + n := by omega
  have h2 : ¬ k.val + 1 < 1 := by omega
  simp only [gradient_alt2, append1, cast1, slice1, face1, broadcastAxis_apply, mul_apply, sub_apply, div_apply, replicate_apply]
  simp only [Fin.val_castSucc, Fin.val_succ, h1, h2, dite_true, dite_false, div_one]
  congr 3 <;> · congr 2; apply Fin.ext; simp; try omega

private theorem mid0 {n : ℕ} (X : Tensor [n + 2, n + 2]) (i : Fin (n + 2)) (k : Fin n) :
    gradient X (k.succ.castSucc, i, ()) =
      (X (k.succ.succ, i, ()) - X (k.castSucc.castSucc, i, ())) * 0.5 := by
  have h1 : k.val + 1 < 1 + n := by omega
  have h2 : ¬ k.val + 1 < 1 := by omega
  simp only [gradient, append0, cast0, slice0, row, broadcastAxis_apply, mul_apply, sub_apply, div_apply, replicate_apply]
  simp only [Fin.val_castSucc, Fin.val_succ, h1, h2, dite_true, dite_false, div_one]
  congr 3 <;> · congr 1; apply Fin.ext; simp; try omega

private theorem total {n : ℕ} (X : Tensor [n + 2, n + 2])
    (t : ∀ i, X (0, i, ()) = 0) (b : ∀ i, X (Fin.last (n + 1), i, ()) = 0)
    (l : ∀ i, X (i, 0, ()) = 0) (r : ∀ i, X (i, Fin.last (n + 1), ()) = 0) : doubled X = 0 := by
  have h1 : ∑ i : Fin (n + 2), ∑ j : Fin (n + 2), X (i, j, ()) * gradient_alt2 X (i, j, ()) = 0 :=
    Finset.sum_eq_zero fun i _ => line (fun j => X (i, j, ())) (fun j => gradient_alt2 X (i, j, ()))
      (l i) (r i) (mid1 X i)
  have h0 : ∑ i : Fin (n + 2), ∑ j : Fin (n + 2), X (i, j, ()) * gradient X (i, j, ()) = 0 := by
    rw [Finset.sum_comm]
    exact Finset.sum_eq_zero fun j _ => line (fun i => X (i, j, ())) (fun i => gradient X (i, j, ()))
      (t j) (b j) (mid0 X j)
  have e : ∀ f : Tensor [n + 2, n + 2], f.sum = ∑ i : Fin (n + 2), ∑ j : Fin (n + 2), f (i, j, ()) := by
    intro f
    unfold Tensor.sum
    erw [Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun i _ => ?_
    erw [Fintype.sum_prod_type]
    exact Finset.sum_congr rfl fun j _ => Finset.sum_singleton (fun u : Unit => f (i, j, u)) ()
  simp only [doubled, e, Tensor.mul_apply, Tensor.sub_apply, mul_sub, Finset.sum_sub_distrib, h0, h1, sub_zero]

-- noether: doubled_blank_border stmt-hash=820016f60978
theorem doubled_blank_border {n : ℕ} (X : Tensor [(n + 2), (n + 2)]) (hyp0 : ((Tensor.slice0 X 0 (m := 1)) : Tensor [1, (n + 2)]) = ((Tensor.replicate (0 : ℝ)) : Tensor [1, (n + 2)])) (hyp1 : ((Tensor.cast0 (Tensor.slice0 X (n + 1) (m := ((n + 2) - (n + 1)))) (m := 1)) : Tensor [1, (n + 2)]) = ((Tensor.replicate (0 : ℝ)) : Tensor [1, (n + 2)])) (hyp2 : ((Tensor.slice1 X 0 (p := 1)) : Tensor [(n + 2), 1]) = ((Tensor.replicate (0 : ℝ)) : Tensor [(n + 2), 1])) (hyp3 : ((Tensor.cast1 (Tensor.slice1 X (n + 1) (p := ((n + 2) - (n + 1)))) (p := 1)) : Tensor [(n + 2), 1]) = ((Tensor.replicate (0 : ℝ)) : Tensor [(n + 2), 1])) (hdom0 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2)]) i ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2), n]) i ≠ 0) (hdom2 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [n, (n + 2)]) i ≠ 0) :
    (doubled X) = (0 : ℝ) := by
  exact total X (fun i => congrFun hyp0 (0, i, ())) (fun i => congrFun hyp1 (0, i, ()))
    (fun i => congrFun hyp2 (i, 0, ())) (fun i => congrFun hyp3 (i, 0, ()))


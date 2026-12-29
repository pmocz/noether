import Noether
import Noether.Generated.Strassen

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

private theorem add_left {n m p : ℕ} (a b : Tensor [n, m]) (c : Tensor [m, p]) :
    (a + b).matmul c = a.matmul c + b.matmul c := by
  funext i; simp [Tensor.matmul, add_mul, Finset.sum_add_distrib]

private theorem add_right {n m p : ℕ} (a : Tensor [n, m]) (b c : Tensor [m, p]) :
    a.matmul (b + c) = a.matmul b + a.matmul c := by
  funext i; simp [Tensor.matmul, mul_add, Finset.sum_add_distrib]

private theorem sub_left {n m p : ℕ} (a b : Tensor [n, m]) (c : Tensor [m, p]) :
    (a - b).matmul c = a.matmul c - b.matmul c := by
  funext i; simp [Tensor.matmul, sub_mul, Finset.sum_sub_distrib]

private theorem sub_right {n m p : ℕ} (a : Tensor [n, m]) (b c : Tensor [m, p]) :
    a.matmul (b - c) = a.matmul b - a.matmul c := by
  funext i; simp [Tensor.matmul, mul_sub, Finset.sum_sub_distrib]

-- noether: strassen_same_as_matmul stmt-hash=fccf410bcfea
theorem strassen_same_as_matmul {m n p : ℕ} (A : Tensor [2, 2, n, m]) (B : Tensor [2, 2, m, p]) :
    ((((((Tensor.matmul ((Tensor.row (Tensor.row A ⟨0, by omega⟩) ⟨0, by omega⟩) + (Tensor.row (Tensor.row A ⟨1, by omega⟩) ⟨1, by omega⟩)) ((Tensor.row (Tensor.row B ⟨0, by omega⟩) ⟨0, by omega⟩) + (Tensor.row (Tensor.row B ⟨1, by omega⟩) ⟨1, by omega⟩))) + (Tensor.matmul (Tensor.row (Tensor.row A ⟨1, by omega⟩) ⟨1, by omega⟩) ((Tensor.row (Tensor.row B ⟨1, by omega⟩) ⟨0, by omega⟩) - (Tensor.row (Tensor.row B ⟨0, by omega⟩) ⟨0, by omega⟩)))) - (Tensor.matmul ((Tensor.row (Tensor.row A ⟨0, by omega⟩) ⟨0, by omega⟩) + (Tensor.row (Tensor.row A ⟨0, by omega⟩) ⟨1, by omega⟩)) (Tensor.row (Tensor.row B ⟨1, by omega⟩) ⟨1, by omega⟩))) + (Tensor.matmul ((Tensor.row (Tensor.row A ⟨0, by omega⟩) ⟨1, by omega⟩) - (Tensor.row (Tensor.row A ⟨1, by omega⟩) ⟨1, by omega⟩)) ((Tensor.row (Tensor.row B ⟨1, by omega⟩) ⟨0, by omega⟩) + (Tensor.row (Tensor.row B ⟨1, by omega⟩) ⟨1, by omega⟩)))) : Tensor [n, p]) = ((((Tensor.replicate (0 : ℝ)) + (Tensor.matmul (Tensor.row (Tensor.row A ⟨0, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row B ⟨0, by omega⟩) ⟨0, by omega⟩))) + (Tensor.matmul (Tensor.row (Tensor.row A ⟨0, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row B ⟨1, by omega⟩) ⟨0, by omega⟩))) : Tensor [n, p])) ∧ ((((Tensor.matmul (Tensor.row (Tensor.row A ⟨0, by omega⟩) ⟨0, by omega⟩) ((Tensor.row (Tensor.row B ⟨0, by omega⟩) ⟨1, by omega⟩) - (Tensor.row (Tensor.row B ⟨1, by omega⟩) ⟨1, by omega⟩))) + (Tensor.matmul ((Tensor.row (Tensor.row A ⟨0, by omega⟩) ⟨0, by omega⟩) + (Tensor.row (Tensor.row A ⟨0, by omega⟩) ⟨1, by omega⟩)) (Tensor.row (Tensor.row B ⟨1, by omega⟩) ⟨1, by omega⟩))) : Tensor [n, p]) = ((((Tensor.replicate (0 : ℝ)) + (Tensor.matmul (Tensor.row (Tensor.row A ⟨0, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row B ⟨0, by omega⟩) ⟨1, by omega⟩))) + (Tensor.matmul (Tensor.row (Tensor.row A ⟨0, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row B ⟨1, by omega⟩) ⟨1, by omega⟩))) : Tensor [n, p])) ∧ ((((Tensor.matmul ((Tensor.row (Tensor.row A ⟨1, by omega⟩) ⟨0, by omega⟩) + (Tensor.row (Tensor.row A ⟨1, by omega⟩) ⟨1, by omega⟩)) (Tensor.row (Tensor.row B ⟨0, by omega⟩) ⟨0, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row A ⟨1, by omega⟩) ⟨1, by omega⟩) ((Tensor.row (Tensor.row B ⟨1, by omega⟩) ⟨0, by omega⟩) - (Tensor.row (Tensor.row B ⟨0, by omega⟩) ⟨0, by omega⟩)))) : Tensor [n, p]) = ((((Tensor.replicate (0 : ℝ)) + (Tensor.matmul (Tensor.row (Tensor.row A ⟨1, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row B ⟨0, by omega⟩) ⟨0, by omega⟩))) + (Tensor.matmul (Tensor.row (Tensor.row A ⟨1, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row B ⟨1, by omega⟩) ⟨0, by omega⟩))) : Tensor [n, p])) ∧ ((((((Tensor.matmul ((Tensor.row (Tensor.row A ⟨0, by omega⟩) ⟨0, by omega⟩) + (Tensor.row (Tensor.row A ⟨1, by omega⟩) ⟨1, by omega⟩)) ((Tensor.row (Tensor.row B ⟨0, by omega⟩) ⟨0, by omega⟩) + (Tensor.row (Tensor.row B ⟨1, by omega⟩) ⟨1, by omega⟩))) - (Tensor.matmul ((Tensor.row (Tensor.row A ⟨1, by omega⟩) ⟨0, by omega⟩) + (Tensor.row (Tensor.row A ⟨1, by omega⟩) ⟨1, by omega⟩)) (Tensor.row (Tensor.row B ⟨0, by omega⟩) ⟨0, by omega⟩))) + (Tensor.matmul (Tensor.row (Tensor.row A ⟨0, by omega⟩) ⟨0, by omega⟩) ((Tensor.row (Tensor.row B ⟨0, by omega⟩) ⟨1, by omega⟩) - (Tensor.row (Tensor.row B ⟨1, by omega⟩) ⟨1, by omega⟩)))) + (Tensor.matmul ((Tensor.row (Tensor.row A ⟨1, by omega⟩) ⟨0, by omega⟩) - (Tensor.row (Tensor.row A ⟨0, by omega⟩) ⟨0, by omega⟩)) ((Tensor.row (Tensor.row B ⟨0, by omega⟩) ⟨0, by omega⟩) + (Tensor.row (Tensor.row B ⟨0, by omega⟩) ⟨1, by omega⟩)))) : Tensor [n, p]) = ((((Tensor.replicate (0 : ℝ)) + (Tensor.matmul (Tensor.row (Tensor.row A ⟨1, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row B ⟨0, by omega⟩) ⟨1, by omega⟩))) + (Tensor.matmul (Tensor.row (Tensor.row A ⟨1, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row B ⟨1, by omega⟩) ⟨1, by omega⟩))) : Tensor [n, p])) := by
  have h0 : (Tensor.replicate (0 : ℝ) : Tensor [n, p]) = 0 := rfl
  simp only [h0, add_left, add_right, sub_left, sub_right]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> abel


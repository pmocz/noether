import Noether
import Noether.Generated.StreamingStd

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: streaming_std_batch_split_invariant stmt-hash=291826803e23
theorem streaming_std_batch_split_invariant {m n : ℕ} (a : Tensor [n]) (b : Tensor [m]) (hdom0 : (((0 : ℝ) + ((n : ℕ) : ℝ))) ≠ 0) (hdom1 : ((((0 : ℝ) + ((n : ℕ) : ℝ)) + ((m : ℕ) : ℝ))) ≠ 0) (hdom2 : (((((0 : ℝ) + (((if (decide ((((n : ℕ) : ℝ) - (0 : ℝ)) > (0 : ℝ))) then ((Tensor.sum (Tensor.map (fun x => x ^ (2 : ℕ)) (a - (Tensor.replicate (Tensor.mean a))))) / (((n : ℕ) : ℝ) - (0 : ℝ))) else Noether.nan) * ((n : ℕ) : ℝ)) + ((((((Tensor.mean a) - (0 : ℝ)) * ((Tensor.mean a) - (0 : ℝ))) * ((n : ℕ) : ℝ)) * (0 : ℝ)) / ((0 : ℝ) + ((n : ℕ) : ℝ))))) + (((if (decide ((((m : ℕ) : ℝ) - (0 : ℝ)) > (0 : ℝ))) then ((Tensor.sum (Tensor.map (fun x => x ^ (2 : ℕ)) (b - (Tensor.replicate (Tensor.mean b))))) / (((m : ℕ) : ℝ) - (0 : ℝ))) else Noether.nan) * ((m : ℕ) : ℝ)) + ((((((Tensor.mean b) - ((0 : ℝ) + ((((Tensor.mean a) - (0 : ℝ)) * ((n : ℕ) : ℝ)) / ((0 : ℝ) + ((n : ℕ) : ℝ))))) * ((Tensor.mean b) - ((0 : ℝ) + ((((Tensor.mean a) - (0 : ℝ)) * ((n : ℕ) : ℝ)) / ((0 : ℝ) + ((n : ℕ) : ℝ)))))) * ((m : ℕ) : ℝ)) * ((0 : ℝ) + ((n : ℕ) : ℝ))) / (((0 : ℝ) + ((n : ℕ) : ℝ)) + ((m : ℕ) : ℝ))))) / (((0 : ℝ) + ((n : ℕ) : ℝ)) + ((m : ℕ) : ℝ)))) > 0) (hdom3 : ((((n : ℕ) : ℝ) - (0 : ℝ))) ≠ 0) (hdom4 : ((((m : ℕ) : ℝ) - (0 : ℝ))) ≠ 0) (hdom5 : ((if (decide (((((n + m) : ℕ) : ℝ) - (0 : ℝ)) > (0 : ℝ))) then ((Tensor.sum (Tensor.map (fun x => x ^ (2 : ℕ)) ((a ++ᵗ b) - (Tensor.replicate (Tensor.mean (a ++ᵗ b)))))) / ((((n + m) : ℕ) : ℝ) - (0 : ℝ))) else Noether.nan)) ≥ 0) (hdom6 : (((((n + m) : ℕ) : ℝ) - (0 : ℝ))) ≠ 0) :
    ((((0 : ℝ) + ((((Tensor.mean a) - (0 : ℝ)) * ((n : ℕ) : ℝ)) / ((0 : ℝ) + ((n : ℕ) : ℝ)))) + ((((Tensor.mean b) - ((0 : ℝ) + ((((Tensor.mean a) - (0 : ℝ)) * ((n : ℕ) : ℝ)) / ((0 : ℝ) + ((n : ℕ) : ℝ))))) * ((m : ℕ) : ℝ)) / (((0 : ℝ) + ((n : ℕ) : ℝ)) + ((m : ℕ) : ℝ)))) = (Tensor.mean (a ++ᵗ b))) ∧ (((· ^ ·) ((((0 : ℝ) + (((_var a (0 : ℝ)) * ((n : ℕ) : ℝ)) + ((((((Tensor.mean a) - (0 : ℝ)) * ((Tensor.mean a) - (0 : ℝ))) * ((n : ℕ) : ℝ)) * (0 : ℝ)) / ((0 : ℝ) + ((n : ℕ) : ℝ))))) + (((_var_2 b (0 : ℝ)) * ((m : ℕ) : ℝ)) + ((((((Tensor.mean b) - ((0 : ℝ) + ((((Tensor.mean a) - (0 : ℝ)) * ((n : ℕ) : ℝ)) / ((0 : ℝ) + ((n : ℕ) : ℝ))))) * ((Tensor.mean b) - ((0 : ℝ) + ((((Tensor.mean a) - (0 : ℝ)) * ((n : ℕ) : ℝ)) / ((0 : ℝ) + ((n : ℕ) : ℝ)))))) * ((m : ℕ) : ℝ)) * ((0 : ℝ) + ((n : ℕ) : ℝ))) / (((0 : ℝ) + ((n : ℕ) : ℝ)) + ((m : ℕ) : ℝ))))) / (((0 : ℝ) + ((n : ℕ) : ℝ)) + ((m : ℕ) : ℝ))) (0.5 : ℝ)) = (_std (a ++ᵗ b) (0 : ℝ))) := by
  have hn : (n:ℝ) ≠ 0 := by simpa using hdom3
  have hm : (m:ℝ) ≠ 0 := by simpa using hdom4
  have hn0 : (0:ℝ) < n := lt_of_le_of_ne (Nat.cast_nonneg n) (Ne.symm hn)
  have hm0 : (0:ℝ) < m := lt_of_le_of_ne (Nat.cast_nonneg m) (Ne.symm hm)
  have hnm : (0:ℝ) < n + m := add_pos hn0 hm0
  simp only [_var, _var_2, _var_3, _std, _where, Tensor.mean_eq, Tensor.card_idx_vec, Tensor.sum_append,
    Tensor.map_append, Tensor.sum_sq_sub_replicate, Nat.cast_add,
    sub_zero, zero_add, gt_iff_lt, hn0, hm0, hnm, decide_true, if_true, mul_zero,
    zero_div, add_zero]
  constructor
  · field_simp
    ring
  · rw [Real.sqrt_eq_rpow, show (0.5:ℝ) = 1/2 by norm_num]
    congr 1
    field_simp
    ring


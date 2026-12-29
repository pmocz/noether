import Noether
import Noether.Generated.Softmax

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: softmax_sums_to_one stmt-hash=76f947af8ae5
theorem softmax_sums_to_one {n : ℕ} (x : Tensor [(n + 1)]) (c : ℝ) (hdom0 : ∀ i, ((Tensor.replicate (Tensor.sum (Tensor.map Real.exp (x - (Tensor.replicate (Tensor.maximum x)))))) : Tensor [(n + 1)]) i ≠ 0) :
    (Tensor.sum (softmax_sums_to_one_custom_jvp_call x)) = (1 : ℝ) := by
  simp only [softmax_sums_to_one_custom_jvp_call, Tensor.softmax_sub_const]
  exact Tensor.softmax_sum x ⟨((0 : Fin (n + 1)), ())⟩


-- noether: softmax_entries_in_unit_interval stmt-hash=673550da7168
theorem softmax_entries_in_unit_interval {n : ℕ} (x : Tensor [(n + 1)]) (c : ℝ) (hdom0 : ∀ i, ((Tensor.replicate (Tensor.sum (Tensor.map Real.exp (x - (Tensor.replicate (Tensor.maximum x)))))) : Tensor [(n + 1)]) i ≠ 0) :
    ∀ i0, ((((softmax_entries_in_unit_interval_custom_jvp_call x) : Tensor [(n + 1)]) i0) > (0 : ℝ)) ∧ ((((softmax_entries_in_unit_interval_custom_jvp_call x) : Tensor [(n + 1)]) i0) ≤ (1 : ℝ)) := by
  intro i
  simp only [softmax_entries_in_unit_interval_custom_jvp_call, Tensor.softmax_sub_const]
  exact Tensor.softmax_mem x i


-- noether: softmax_shift_invariant stmt-hash=de2f24389beb
theorem softmax_shift_invariant {n : ℕ} (x : Tensor [(n + 1)]) (c : ℝ) (hdom0 : ∀ i, ((Tensor.replicate (Tensor.sum (Tensor.map Real.exp ((x + (Tensor.replicate c)) - (Tensor.replicate (Tensor.maximum (x + (Tensor.replicate c)))))))) : Tensor [(n + 1)]) i ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (Tensor.sum (Tensor.map Real.exp (x - (Tensor.replicate (Tensor.maximum x)))))) : Tensor [(n + 1)]) i ≠ 0) :
    ((softmax_shift_invariant_custom_jvp_call (x + (Tensor.replicate c))) : Tensor [(n + 1)]) = ((softmax_shift_invariant_custom_jvp_call x) : Tensor [(n + 1)]) := by
  simp only [softmax_shift_invariant_custom_jvp_call, Tensor.softmax_sub_const, Tensor.softmax_add_const]


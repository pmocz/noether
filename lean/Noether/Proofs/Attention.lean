import Noether
import Noether.Generated.Attention

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: attention_output_within_values_box stmt-hash=00436716b002
theorem attention_output_within_values_box {L d e : ℕ} (q : Tensor [d]) (k : Tensor [(L + 1), d]) (v : Tensor [(L + 1), e]) (lo : ℝ) (hi : ℝ) (b : Tensor [d]) (hyp0 : ∀ i0, (((v : Tensor [(L + 1), e]) i0) ≥ lo) ∧ (((v : Tensor [(L + 1), e]) i0) ≤ hi)) (hdom0 : ∀ i, ((Tensor.replicate (Tensor.sum (Tensor.map Real.exp ((Tensor.matvec k (q / (Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))))) - (Tensor.replicate (Tensor.maximum (Tensor.matvec k (q / (Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))))))))))) : Tensor [(L + 1)]) i ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))) : Tensor [d]) i ≠ 0) (hdom2 : (((d : ℕ) : ℝ)) ≥ 0) :
    ∀ i1, ((((Tensor.matvec (Tensor.transpose v) (attention_output_within_values_box_custom_jvp_call (Tensor.matvec k (q / (Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))))))) : Tensor [e]) i1) ≥ lo) ∧ ((((Tensor.matvec (Tensor.transpose v) (attention_output_within_values_box_custom_jvp_call (Tensor.matvec k (q / (Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))))))) : Tensor [e]) i1) ≤ hi) := by
  intro j
  simp only [attention_output_within_values_box_custom_jvp_call, Tensor.softmax_sub_const]
  set s := Tensor.matvec k (q / Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ)))
  exact Tensor.matvec_transpose_convex_mem v _ (fun i => (Tensor.softmax_mem s i).1.le)
    (Tensor.softmax_sum s ⟨((0 : Fin (L + 1)), ())⟩) hyp0 j


-- noether: attention_key_bias_is_irrelevant stmt-hash=8ffd7628419a
theorem attention_key_bias_is_irrelevant {L d e : ℕ} (q : Tensor [d]) (k : Tensor [(L + 1), d]) (v : Tensor [(L + 1), e]) (lo : ℝ) (hi : ℝ) (b : Tensor [d]) (hdom0 : ∀ i, ((Tensor.replicate (Tensor.sum (Tensor.map Real.exp ((Tensor.matvec (k + (Tensor.rows b)) (q / (Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))))) - (Tensor.replicate (Tensor.maximum (Tensor.matvec (k + (Tensor.rows b)) (q / (Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))))))))))) : Tensor [(L + 1)]) i ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))) : Tensor [d]) i ≠ 0) (hdom2 : (((d : ℕ) : ℝ)) ≥ 0) (hdom3 : ∀ i, ((Tensor.replicate (Tensor.sum (Tensor.map Real.exp ((Tensor.matvec k (q / (Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))))) - (Tensor.replicate (Tensor.maximum (Tensor.matvec k (q / (Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))))))))))) : Tensor [(L + 1)]) i ≠ 0) :
    ((Tensor.matvec (Tensor.transpose v) (attention_key_bias_is_irrelevant_custom_jvp_call (Tensor.matvec (k + (Tensor.rows b)) (q / (Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))))))) : Tensor [e]) = ((Tensor.matvec (Tensor.transpose v) (attention_key_bias_is_irrelevant_custom_jvp_call (Tensor.matvec k (q / (Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))))))) : Tensor [e]) := by
  simp only [attention_key_bias_is_irrelevant_custom_jvp_call, Tensor.softmax_sub_const,
    Tensor.matvec_add_rows, Tensor.softmax_add_const]


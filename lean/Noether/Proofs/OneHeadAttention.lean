import Noether
import Noether.Generated.OneHeadAttention

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: one_head_attention_key_bias_does_nothing stmt-hash=2520ce189750
theorem one_head_attention_key_bias_does_nothing {L d e : ℕ} (q : Tensor [d]) (k : Tensor [L, d]) (v : Tensor [L, e]) (b : Tensor [d]) (hdom0 : ∀ i, ((Tensor.replicate (Tensor.sum (Tensor.map Real.exp ((Tensor.matvec (k + (Tensor.rows b)) (q / (Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))))) - (Tensor.replicate (Tensor.maximum (Tensor.matvec (k + (Tensor.rows b)) (q / (Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))))))))))) : Tensor [L]) i ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))) : Tensor [d]) i ≠ 0) (hdom2 : (((d : ℕ) : ℝ)) ≥ 0) (hdom3 : ∀ i, ((Tensor.replicate (Tensor.sum (Tensor.map Real.exp ((Tensor.matvec k (q / (Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))))) - (Tensor.replicate (Tensor.maximum (Tensor.matvec k (q / (Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))))))))))) : Tensor [L]) i ≠ 0) :
    ((Tensor.matvec (Tensor.transpose v) (one_head_attention_key_bias_does_nothing_custom_jvp_call (Tensor.matvec (k + (Tensor.rows b)) (q / (Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))))))) : Tensor [e]) = ((Tensor.matvec (Tensor.transpose v) (one_head_attention_key_bias_does_nothing_custom_jvp_call (Tensor.matvec k (q / (Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))))))) : Tensor [e]) := by
  simp only [one_head_attention_key_bias_does_nothing_custom_jvp_call, Tensor.softmax_sub_const,
    Tensor.matvec_add_rows, Tensor.softmax_add_const]


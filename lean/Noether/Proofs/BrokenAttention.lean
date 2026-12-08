import Noether
import Noether.Generated.BrokenAttention

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: broken_attention_value_bias_is_irrelevant stmt-hash=aeb65d1db894
theorem broken_attention_value_bias_is_irrelevant {L d e : ℕ} (q : Tensor [d]) (k : Tensor [(L + 1), d]) (v : Tensor [(L + 1), e]) (c : Tensor [e]) (hdom0 : ∀ i, ((Tensor.replicate (Tensor.sum (Tensor.map Real.exp ((Tensor.matvec k (q / (Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))))) - (Tensor.replicate (Tensor.maximum (Tensor.matvec k (q / (Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))))))))))) : Tensor [(L + 1)]) i ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))) : Tensor [d]) i ≠ 0) (hdom2 : (((d : ℕ) : ℝ)) ≥ 0) :
    (Tensor.matvec (Tensor.transpose (v + (Tensor.rows c))) (broken_attention_value_bias_is_irrelevant_custom_jvp_call (Tensor.matvec k (q / (Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))))))) = (Tensor.matvec (Tensor.transpose v) (broken_attention_value_bias_is_irrelevant_custom_jvp_call (Tensor.matvec k (q / (Tensor.replicate (Real.sqrt ((d : ℕ) : ℝ))))))) := by
  sorry


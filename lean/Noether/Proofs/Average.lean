import Noether
import Noether.Generated.Average

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: average_streaming_equals_batch stmt-hash=f4b0ebe6788a
theorem average_streaming_equals_batch {m n : ℕ} (a : Tensor [n]) (b : Tensor [m]) (hdom0 : ((((0 : ℝ) + ((n : ℕ) : ℝ)) + ((m : ℕ) : ℝ))) ≠ 0) :
    ((((0 : ℝ) + (Tensor.sum a)) + (Tensor.sum b)) / (((0 : ℝ) + ((n : ℕ) : ℝ)) + ((m : ℕ) : ℝ))) = (Tensor.mean (a ++ᵗ b)) := by
  simp only [Tensor.mean_eq, Tensor.card_idx_vec, Tensor.sum_append, Nat.cast_add, zero_add]


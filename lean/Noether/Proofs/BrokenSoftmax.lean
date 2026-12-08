import Noether
import Noether.Generated.BrokenSoftmax

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: broken_softmax_sums_to_one stmt-hash=d6d729a964b5
theorem broken_softmax_sums_to_one {n : ℕ} (x : Tensor [n]) (hdom0 : ∀ i, ((Tensor.replicate (Tensor.sum (Tensor.map Real.exp (x - (Tensor.replicate (Tensor.maximum x)))))) : Tensor [n]) i ≠ 0) :
    (Tensor.sum (broken_softmax_sums_to_one_custom_jvp_call x)) = (1 : ℝ) := by
  sorry


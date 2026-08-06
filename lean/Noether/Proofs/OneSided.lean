import Noether
import Noether.Generated.OneSided

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: one_sided_conserves_u stmt-hash=c5f82bcc0e40
theorem one_sided_conserves_u {n : ℕ} (u : Tensor [n]) (c : ℝ) :
    (Tensor.sum (one_sided u c)) = (Tensor.sum u) := by
  sorry


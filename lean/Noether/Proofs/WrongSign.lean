import Noether
import Noether.Generated.WrongSign

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: wrong_sign_conserves_u stmt-hash=92893e1452dc
theorem wrong_sign_conserves_u {n : ℕ} (u : Tensor [n]) (lam : ℝ) :
    (Tensor.sum (wrong_sign u lam)) = (Tensor.sum u) := by
  sorry


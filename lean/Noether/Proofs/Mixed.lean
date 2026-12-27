import Noether
import Noether.Generated.Mixed

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

/-- Every entry, on an edge or not, is the same mixed difference of `X`. -/
private theorem commute {n : ℕ} (X : Tensor [n + 2, n + 2]) :
    gradient (gradient_alt2 X) = gradient_alt2 (gradient X) := by
  funext i
  simp only [gradient, gradient_alt2, append0, append1, cast0, cast1, slice0, slice1, row, face1,
    broadcastAxis_apply, Idx.dropInserted, mul_apply, sub_apply, div_apply, replicate_apply]
  split_ifs <;> ring

-- noether: mixed_commutes stmt-hash=7ee697083fef
theorem mixed_commutes {n : ℕ} (X : Tensor [(n + 2), (n + 2)]) (hdom0 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2)]) i ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2), n]) i ≠ 0) (hdom2 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [n, (n + 2)]) i ≠ 0) :
    ((X * (gradient (gradient_alt2 X))) : Tensor [(n + 2), (n + 2)]) = ((X * (gradient_alt2 (gradient X))) : Tensor [(n + 2), (n + 2)]) := by
  rw [commute]


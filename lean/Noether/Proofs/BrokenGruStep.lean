import Noether
import Noether.Generated.BrokenGruStep

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: broken_gru_step_lands_in_unit_box_from_anywhere stmt-hash=2ded81b58f8d
theorem broken_gru_step_lands_in_unit_box_from_anywhere {m n : ℕ} (h : Tensor [n]) (x : Tensor [m]) (wi : Tensor [m, (3 * n)]) (bi : Tensor [(3 * n)]) (wh : Tensor [n, (3 * n)]) :
    ∀ i0, (((((((Tensor.replicate (1 : ℝ)) - (Tensor.map Noether.sigmoid ((Tensor.slice ((Tensor.matvec (Tensor.transpose wi) x) + bi) n) + (Tensor.slice (Tensor.matvec (Tensor.transpose wh) h) n)))) * (Tensor.map Real.tanh ((Tensor.slice ((Tensor.matvec (Tensor.transpose wi) x) + bi) (2 * n)) + ((Tensor.map Noether.sigmoid ((Tensor.slice ((Tensor.matvec (Tensor.transpose wi) x) + bi) 0) + (Tensor.slice (Tensor.matvec (Tensor.transpose wh) h) 0))) * (Tensor.slice (Tensor.matvec (Tensor.transpose wh) h) (2 * n)))))) + ((Tensor.map Noether.sigmoid ((Tensor.slice ((Tensor.matvec (Tensor.transpose wi) x) + bi) n) + (Tensor.slice (Tensor.matvec (Tensor.transpose wh) h) n))) * h)) : Tensor [n]) i0) ≥ ((-1) : ℝ)) ∧ (((((((Tensor.replicate (1 : ℝ)) - (Tensor.map Noether.sigmoid ((Tensor.slice ((Tensor.matvec (Tensor.transpose wi) x) + bi) n) + (Tensor.slice (Tensor.matvec (Tensor.transpose wh) h) n)))) * (Tensor.map Real.tanh ((Tensor.slice ((Tensor.matvec (Tensor.transpose wi) x) + bi) (2 * n)) + ((Tensor.map Noether.sigmoid ((Tensor.slice ((Tensor.matvec (Tensor.transpose wi) x) + bi) 0) + (Tensor.slice (Tensor.matvec (Tensor.transpose wh) h) 0))) * (Tensor.slice (Tensor.matvec (Tensor.transpose wh) h) (2 * n)))))) + ((Tensor.map Noether.sigmoid ((Tensor.slice ((Tensor.matvec (Tensor.transpose wi) x) + bi) n) + (Tensor.slice (Tensor.matvec (Tensor.transpose wh) h) n))) * h)) : Tensor [n]) i0) ≤ (1 : ℝ)) := by
  sorry


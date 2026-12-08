import Noether
import Noether.Generated.BrokenLstmStep

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: broken_lstm_step_cell_state_stays_in_unit_box stmt-hash=0c534726b7b8
theorem broken_lstm_step_cell_state_stays_in_unit_box {m n : ℕ} (c : Tensor [n]) (h : Tensor [n]) (x : Tensor [m]) (wii : Tensor [m, n]) (wif : Tensor [m, n]) (wig : Tensor [m, n]) (wio : Tensor [m, n]) (whi : Tensor [n, n]) (whf : Tensor [n, n]) (whg : Tensor [n, n]) (who : Tensor [n, n]) (bhi : Tensor [n]) (bhf : Tensor [n]) (bhg : Tensor [n]) (bho : Tensor [n]) (hyp0 : ∀ i0, (((c : Tensor [n]) i0) ≥ ((-1) : ℝ)) ∧ (((c : Tensor [n]) i0) ≤ (1 : ℝ))) :
    ∀ i1, ((((((Tensor.map Noether.sigmoid ((Tensor.matvec (Tensor.transpose wif) x) + ((Tensor.matvec (Tensor.transpose whf) h) + bhf))) * c) + ((Tensor.map Noether.sigmoid ((Tensor.matvec (Tensor.transpose wii) x) + ((Tensor.matvec (Tensor.transpose whi) h) + bhi))) * (Tensor.map Real.tanh ((Tensor.matvec (Tensor.transpose wig) x) + ((Tensor.matvec (Tensor.transpose whg) h) + bhg))))) : Tensor [n]) i1) ≥ ((-1) : ℝ)) ∧ ((((((Tensor.map Noether.sigmoid ((Tensor.matvec (Tensor.transpose wif) x) + ((Tensor.matvec (Tensor.transpose whf) h) + bhf))) * c) + ((Tensor.map Noether.sigmoid ((Tensor.matvec (Tensor.transpose wii) x) + ((Tensor.matvec (Tensor.transpose whi) h) + bhi))) * (Tensor.map Real.tanh ((Tensor.matvec (Tensor.transpose wig) x) + ((Tensor.matvec (Tensor.transpose whg) h) + bhg))))) : Tensor [n]) i1) ≤ (1 : ℝ)) := by
  sorry


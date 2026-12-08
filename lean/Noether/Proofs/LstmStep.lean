import Noether
import Noether.Generated.LstmStep

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: lstm_step_hidden_strictly_inside_unit_box stmt-hash=2b3e761e1c65
theorem lstm_step_hidden_strictly_inside_unit_box {m n : ℕ} (c : Tensor [n]) (h : Tensor [n]) (x : Tensor [m]) (wii : Tensor [m, n]) (wif : Tensor [m, n]) (wig : Tensor [m, n]) (wio : Tensor [m, n]) (whi : Tensor [n, n]) (whf : Tensor [n, n]) (whg : Tensor [n, n]) (who : Tensor [n, n]) (bhi : Tensor [n]) (bhf : Tensor [n]) (bhg : Tensor [n]) (bho : Tensor [n]) :
    ∀ i0, (((((Tensor.map Noether.sigmoid ((Tensor.matvec (Tensor.transpose wio) x) + ((Tensor.matvec (Tensor.transpose who) h) + bho))) * (Tensor.map Real.tanh (((Tensor.map Noether.sigmoid ((Tensor.matvec (Tensor.transpose wif) x) + ((Tensor.matvec (Tensor.transpose whf) h) + bhf))) * c) + ((Tensor.map Noether.sigmoid ((Tensor.matvec (Tensor.transpose wii) x) + ((Tensor.matvec (Tensor.transpose whi) h) + bhi))) * (Tensor.map Real.tanh ((Tensor.matvec (Tensor.transpose wig) x) + ((Tensor.matvec (Tensor.transpose whg) h) + bhg))))))) : Tensor [n]) i0) > ((-1) : ℝ)) ∧ (((((Tensor.map Noether.sigmoid ((Tensor.matvec (Tensor.transpose wio) x) + ((Tensor.matvec (Tensor.transpose who) h) + bho))) * (Tensor.map Real.tanh (((Tensor.map Noether.sigmoid ((Tensor.matvec (Tensor.transpose wif) x) + ((Tensor.matvec (Tensor.transpose whf) h) + bhf))) * c) + ((Tensor.map Noether.sigmoid ((Tensor.matvec (Tensor.transpose wii) x) + ((Tensor.matvec (Tensor.transpose whi) h) + bhi))) * (Tensor.map Real.tanh ((Tensor.matvec (Tensor.transpose wig) x) + ((Tensor.matvec (Tensor.transpose whg) h) + bhg))))))) : Tensor [n]) i0) < (1 : ℝ)) := by
  intro i
  simp only [Tensor.add_apply, Tensor.mul_apply, Tensor.sub_apply, Tensor.map_apply,
    Tensor.replicate_apply]
  exact gated_tanh_mem _ _


-- noether: lstm_step_cell_grows_at_most_one_per_step stmt-hash=3c8b2fdbeff5
theorem lstm_step_cell_grows_at_most_one_per_step {m n : ℕ} (c : Tensor [n]) (h : Tensor [n]) (x : Tensor [m]) (wii : Tensor [m, n]) (wif : Tensor [m, n]) (wig : Tensor [m, n]) (wio : Tensor [m, n]) (whi : Tensor [n, n]) (whf : Tensor [n, n]) (whg : Tensor [n, n]) (who : Tensor [n, n]) (bhi : Tensor [n]) (bhf : Tensor [n]) (bhg : Tensor [n]) (bho : Tensor [n]) :
    ∀ i0, (((Tensor.map abs (((Tensor.map Noether.sigmoid ((Tensor.matvec (Tensor.transpose wif) x) + ((Tensor.matvec (Tensor.transpose whf) h) + bhf))) * c) + ((Tensor.map Noether.sigmoid ((Tensor.matvec (Tensor.transpose wii) x) + ((Tensor.matvec (Tensor.transpose whi) h) + bhi))) * (Tensor.map Real.tanh ((Tensor.matvec (Tensor.transpose wig) x) + ((Tensor.matvec (Tensor.transpose whg) h) + bhg)))))) : Tensor [n]) i0) ≤ ((((Tensor.map abs c) + (Tensor.replicate (1 : ℝ))) : Tensor [n]) i0) := by
  intro i
  simp only [Tensor.add_apply, Tensor.mul_apply, Tensor.sub_apply, Tensor.map_apply,
    Tensor.replicate_apply]
  exact lstm_cell_abs_le _ _ _ _


import Noether
import Noether.Generated.GruStep

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: gru_step_state_stays_in_unit_box stmt-hash=94caea1d36e9
theorem gru_step_state_stays_in_unit_box {m n : ℕ} (h : Tensor [n]) (x : Tensor [m]) (wi : Tensor [m, (3 * n)]) (bi : Tensor [(3 * n)]) (wh : Tensor [n, (3 * n)]) (hyp0 : ∀ i0, (((h : Tensor [n]) i0) ≥ ((-1) : ℝ)) ∧ (((h : Tensor [n]) i0) ≤ (1 : ℝ))) :
    ∀ i1, (((((((Tensor.replicate (1 : ℝ)) - (Tensor.map Noether.sigmoid ((Tensor.slice ((Tensor.matvec (Tensor.transpose wi) x) + bi) n (m := n)) + (Tensor.slice (Tensor.matvec (Tensor.transpose wh) h) n (m := n))))) * (Tensor.map Real.tanh ((Tensor.slice ((Tensor.matvec (Tensor.transpose wi) x) + bi) (2 * n) (m := n)) + ((Tensor.map Noether.sigmoid ((Tensor.slice ((Tensor.matvec (Tensor.transpose wi) x) + bi) 0 (m := n)) + (Tensor.slice (Tensor.matvec (Tensor.transpose wh) h) 0 (m := n)))) * (Tensor.slice (Tensor.matvec (Tensor.transpose wh) h) (2 * n) (m := n)))))) + ((Tensor.map Noether.sigmoid ((Tensor.slice ((Tensor.matvec (Tensor.transpose wi) x) + bi) n (m := n)) + (Tensor.slice (Tensor.matvec (Tensor.transpose wh) h) n (m := n)))) * h)) : Tensor [n]) i1) ≥ ((-1) : ℝ)) ∧ (((((((Tensor.replicate (1 : ℝ)) - (Tensor.map Noether.sigmoid ((Tensor.slice ((Tensor.matvec (Tensor.transpose wi) x) + bi) n (m := n)) + (Tensor.slice (Tensor.matvec (Tensor.transpose wh) h) n (m := n))))) * (Tensor.map Real.tanh ((Tensor.slice ((Tensor.matvec (Tensor.transpose wi) x) + bi) (2 * n) (m := n)) + ((Tensor.map Noether.sigmoid ((Tensor.slice ((Tensor.matvec (Tensor.transpose wi) x) + bi) 0 (m := n)) + (Tensor.slice (Tensor.matvec (Tensor.transpose wh) h) 0 (m := n)))) * (Tensor.slice (Tensor.matvec (Tensor.transpose wh) h) (2 * n) (m := n)))))) + ((Tensor.map Noether.sigmoid ((Tensor.slice ((Tensor.matvec (Tensor.transpose wi) x) + bi) n (m := n)) + (Tensor.slice (Tensor.matvec (Tensor.transpose wh) h) n (m := n)))) * h)) : Tensor [n]) i1) ≤ (1 : ℝ)) := by
  intro i
  simp only [Tensor.add_apply, Tensor.mul_apply, Tensor.sub_apply, Tensor.map_apply,
    Tensor.replicate_apply]
  exact gru_blend_mem (hyp0 i)

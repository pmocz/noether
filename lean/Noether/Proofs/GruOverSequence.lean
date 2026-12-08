import Noether
import Noether.Generated.GruOverSequence

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: gru_over_sequence_state_stays_in_unit_box stmt-hash=3cd11c18c93b
theorem gru_over_sequence_state_stays_in_unit_box {m n t : ℕ} (h : Tensor [n]) (xs : Tensor [t, m]) (wi : Tensor [m, (3 * n)]) (bi : Tensor [(3 * n)]) (wh : Tensor [n, (3 * n)]) (hyp0 : ∀ i0, (((h : Tensor [n]) i0) ≥ ((-1) : ℝ)) ∧ (((h : Tensor [n]) i0) ≤ (1 : ℝ))) :
    ∀ i1, ((((Noether.scan (fun c x => gru_over_sequence_state_stays_in_unit_box_body wi bi wh c x) h t (fun k => Tensor.row xs k)) : Tensor [n]) i1) ≥ ((-1) : ℝ)) ∧ ((((Noether.scan (fun c x => gru_over_sequence_state_stays_in_unit_box_body wi bi wh c x) h t (fun k => Tensor.row xs k)) : Tensor [n]) i1) ≤ (1 : ℝ)) := by
  intro i
  refine scan_invariant_of (P := fun c : Tensor [n] => ∀ j, c j ≥ -1 ∧ c j ≤ 1)
    (Q := fun _ => True) ?_ hyp0 t _ (fun _ => trivial) i
  intro c x hc _ j
  simp only [gru_over_sequence_state_stays_in_unit_box_body, Tensor.add_apply, Tensor.mul_apply,
    Tensor.sub_apply, Tensor.map_apply, Tensor.replicate_apply]
  exact gru_blend_mem (hc j)


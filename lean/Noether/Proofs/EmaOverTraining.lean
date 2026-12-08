import Noether
import Noether.Generated.EmaOverTraining

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: ema_over_training_run_stays_in_box stmt-hash=0cd1e8069b26
theorem ema_over_training_run_stays_in_box {n t : ℕ} (avg : Tensor [n]) (params : Tensor [t, n]) (decay : ℝ) (lo : ℝ) (hi : ℝ) (hyp0 : decay ≥ (0 : ℝ)) (hyp1 : decay < (1 : ℝ)) (hyp2 : ∀ i0, (((avg : Tensor [n]) i0) ≥ lo) ∧ (((avg : Tensor [n]) i0) ≤ hi)) (hyp3 : ∀ i1, (((params : Tensor [t, n]) i1) ≥ lo) ∧ (((params : Tensor [t, n]) i1) ≤ hi)) :
    ∀ i2, ((((Noether.scan (fun c x => ema_over_training_run_stays_in_box_body decay c x) avg t (fun k => Tensor.row params k)) : Tensor [n]) i2) ≥ lo) ∧ ((((Noether.scan (fun c x => ema_over_training_run_stays_in_box_body decay c x) avg t (fun k => Tensor.row params k)) : Tensor [n]) i2) ≤ hi) := by
  intro i
  refine scan_invariant_of (P := fun c : Tensor [n] => ∀ j, c j ≥ lo ∧ c j ≤ hi)
    (Q := fun x : Tensor [n] => ∀ j, x j ≥ lo ∧ x j ≤ hi) ?_ hyp2 t _ (fun k j => hyp3 (k, j)) i
  intro c x hc hx j
  have h := convex_mem (r := 1 - decay) (by linarith) (by linarith) (hc j) (hx j)
  simp only [ema_over_training_run_stays_in_box_body, Tensor.add_apply, Tensor.mul_apply,
    Tensor.replicate_apply, sub_sub_cancel] at h ⊢
  exact h


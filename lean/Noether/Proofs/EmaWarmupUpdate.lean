import Noether
import Noether.Generated.EmaWarmupUpdate

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: ema_warmup_update_stays_in_box stmt-hash=9d3d6ef768f5
theorem ema_warmup_update_stays_in_box {n : ℕ} (avg : Tensor [n]) (param : Tensor [n]) (decay : ℝ) (count : ℝ) (lo : ℝ) (hi : ℝ) (hyp0 : decay ≥ (0 : ℝ)) (hyp1 : decay < (1 : ℝ)) (hyp2 : count ≥ (0 : ℝ)) (hyp3 : ∀ i0, (((avg : Tensor [n]) i0) ≥ lo) ∧ (((avg : Tensor [n]) i0) ≤ hi)) (hyp4 : ∀ i1, (((param : Tensor [n]) i1) ≥ lo) ∧ (((param : Tensor [n]) i1) ≤ hi)) (hdom0 : (((1 : ℝ) + ((count + (1 : ℝ)) * (decay / (((1 : ℝ) - decay) * (1000 : ℝ)))))) ≠ 0) (hdom1 : ((((1 : ℝ) - decay) * (1000 : ℝ))) ≠ 0) :
    ∀ i2, ((((((Tensor.replicate ((1 : ℝ) - (max ((1 : ℝ) - decay) ((1 : ℝ) / ((1 : ℝ) + ((count + (1 : ℝ)) * (decay / (((1 : ℝ) - decay) * (1000 : ℝ))))))))) * avg) + ((Tensor.replicate ((1 : ℝ) - ((1 : ℝ) - (max ((1 : ℝ) - decay) ((1 : ℝ) / ((1 : ℝ) + ((count + (1 : ℝ)) * (decay / (((1 : ℝ) - decay) * (1000 : ℝ)))))))))) * param)) : Tensor [n]) i2) ≥ lo) ∧ ((((((Tensor.replicate ((1 : ℝ) - (max ((1 : ℝ) - decay) ((1 : ℝ) / ((1 : ℝ) + ((count + (1 : ℝ)) * (decay / (((1 : ℝ) - decay) * (1000 : ℝ))))))))) * avg) + ((Tensor.replicate ((1 : ℝ) - ((1 : ℝ) - (max ((1 : ℝ) - decay) ((1 : ℝ) / ((1 : ℝ) + ((count + (1 : ℝ)) * (decay / (((1 : ℝ) - decay) * (1000 : ℝ)))))))))) * param)) : Tensor [n]) i2) ≤ hi) := by
  obtain ⟨r0, r1⟩ := warmup_rate_mem (W := 1000) hyp0 hyp1 (by norm_num) (by linarith : 0 ≤ count + 1)
  intro i
  simp only [Tensor.add_apply, Tensor.mul_apply, Tensor.replicate_apply, sub_sub_cancel]
  exact convex_mem r0 r1 (hyp3 i) (hyp4 i)


-- noether: ema_warmup_update_warmup_ends_on_schedule stmt-hash=8948c1ac6f17
theorem ema_warmup_update_warmup_ends_on_schedule {n : ℕ} (avg : Tensor [n]) (param : Tensor [n]) (decay : ℝ) (count : ℝ) (lo : ℝ) (hi : ℝ) (hyp0 : decay ≥ (0 : ℝ)) (hyp1 : decay < (1 : ℝ)) (hyp2 : count = (999 : ℝ)) (hdom0 : (((1 : ℝ) + ((count + (1 : ℝ)) * (decay / (((1 : ℝ) - decay) * (1000 : ℝ)))))) ≠ 0) (hdom1 : ((((1 : ℝ) - decay) * (1000 : ℝ))) ≠ 0) :
    ((((Tensor.replicate ((1 : ℝ) - (max ((1 : ℝ) - decay) ((1 : ℝ) / ((1 : ℝ) + ((count + (1 : ℝ)) * (decay / (((1 : ℝ) - decay) * (1000 : ℝ))))))))) * avg) + ((Tensor.replicate ((1 : ℝ) - ((1 : ℝ) - (max ((1 : ℝ) - decay) ((1 : ℝ) / ((1 : ℝ) + ((count + (1 : ℝ)) * (decay / (((1 : ℝ) - decay) * (1000 : ℝ)))))))))) * param)) : Tensor [n]) = ((((Tensor.replicate decay) * avg) + ((Tensor.replicate ((1 : ℝ) - decay)) * param)) : Tensor [n]) := by
  subst hyp2
  rw [show (999 : ℝ) + 1 = 1000 by norm_num, warmup_rate_after hyp0 hyp1 (by norm_num) le_rfl]
  ext i
  simp only [Tensor.add_apply, Tensor.mul_apply, Tensor.replicate_apply]
  ring


-- noether: ema_warmup_update_plain_ema_after_warmup stmt-hash=45b708131acc
theorem ema_warmup_update_plain_ema_after_warmup {n : ℕ} (avg : Tensor [n]) (param : Tensor [n]) (decay : ℝ) (count : ℝ) (lo : ℝ) (hi : ℝ) (hyp0 : decay ≥ (0 : ℝ)) (hyp1 : decay < (1 : ℝ)) (hyp2 : count ≥ (999 : ℝ)) (hdom0 : (((1 : ℝ) + ((count + (1 : ℝ)) * (decay / (((1 : ℝ) - decay) * (1000 : ℝ)))))) ≠ 0) (hdom1 : ((((1 : ℝ) - decay) * (1000 : ℝ))) ≠ 0) :
    ((((Tensor.replicate ((1 : ℝ) - (max ((1 : ℝ) - decay) ((1 : ℝ) / ((1 : ℝ) + ((count + (1 : ℝ)) * (decay / (((1 : ℝ) - decay) * (1000 : ℝ))))))))) * avg) + ((Tensor.replicate ((1 : ℝ) - ((1 : ℝ) - (max ((1 : ℝ) - decay) ((1 : ℝ) / ((1 : ℝ) + ((count + (1 : ℝ)) * (decay / (((1 : ℝ) - decay) * (1000 : ℝ)))))))))) * param)) : Tensor [n]) = ((((Tensor.replicate decay) * avg) + ((Tensor.replicate ((1 : ℝ) - decay)) * param)) : Tensor [n]) := by
  rw [warmup_rate_after hyp0 hyp1 (by norm_num) (by linarith)]
  ext i
  simp only [Tensor.add_apply, Tensor.mul_apply, Tensor.replicate_apply]
  ring


-- noether: ema_warmup_update_warmup_is_running_mean stmt-hash=4595a27cc1d0
theorem ema_warmup_update_warmup_is_running_mean {n : ℕ} (avg : Tensor [n]) (param : Tensor [n]) (decay : ℝ) (count : ℝ) (lo : ℝ) (hi : ℝ) (hyp0 : decay = ((1000 : ℝ) / 1001)) (hyp1 : count ≥ (0 : ℝ)) (hyp2 : count ≤ (999 : ℝ)) (hdom0 : (((1 : ℝ) + ((count + (1 : ℝ)) * (decay / (((1 : ℝ) - decay) * (1000 : ℝ)))))) ≠ 0) (hdom1 : ((((1 : ℝ) - decay) * (1000 : ℝ))) ≠ 0) (hdom2 : ∀ i, ((Tensor.replicate (count + (2 : ℝ))) : Tensor [n]) i ≠ 0) :
    ((((Tensor.replicate ((1 : ℝ) - (max ((1 : ℝ) - decay) ((1 : ℝ) / ((1 : ℝ) + ((count + (1 : ℝ)) * (decay / (((1 : ℝ) - decay) * (1000 : ℝ))))))))) * avg) + ((Tensor.replicate ((1 : ℝ) - ((1 : ℝ) - (max ((1 : ℝ) - decay) ((1 : ℝ) / ((1 : ℝ) + ((count + (1 : ℝ)) * (decay / (((1 : ℝ) - decay) * (1000 : ℝ)))))))))) * param)) : Tensor [n]) = (((((Tensor.replicate (count + (1 : ℝ))) * avg) + param) / (Tensor.replicate (count + (2 : ℝ)))) : Tensor [n]) := by
  subst hyp0
  rw [show ((1000 : ℝ) / 1001) = 1000 / (1000 + 1) by norm_num,
    warmup_rate_running_mean (by norm_num) (by linarith) (by linarith)]
  ext i
  simp only [Tensor.add_apply, Tensor.mul_apply, Tensor.div_apply, Tensor.replicate_apply]
  have h2 : count + 2 ≠ 0 := by linarith
  rw [show (1 : ℝ) + (count + 1) = count + 2 by ring, sub_sub_cancel, eq_div_iff h2, one_div]
  linear_combination (param i - avg i) * inv_mul_cancel₀ h2


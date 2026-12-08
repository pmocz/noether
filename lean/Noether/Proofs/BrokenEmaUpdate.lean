import Noether
import Noether.Generated.BrokenEmaUpdate

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: broken_ema_update_running_mean_past_warmup stmt-hash=5bf07656ac9c
theorem broken_ema_update_running_mean_past_warmup {n : ℕ} (avg : Tensor [n]) (param : Tensor [n]) (decay : ℝ) (count : ℝ) (hyp0 : decay = ((1000 : ℝ) / 1001)) (hyp1 : count ≥ (1000 : ℝ)) (hdom0 : (((1 : ℝ) + ((count + (1 : ℝ)) * (decay / (((1 : ℝ) - decay) * (1000 : ℝ)))))) ≠ 0) (hdom1 : ((((1 : ℝ) - decay) * (1000 : ℝ))) ≠ 0) (hdom2 : ∀ i, ((Tensor.replicate (count + (2 : ℝ))) : Tensor [n]) i ≠ 0) :
    (((Tensor.replicate ((1 : ℝ) - (max ((1 : ℝ) - decay) ((1 : ℝ) / ((1 : ℝ) + ((count + (1 : ℝ)) * (decay / (((1 : ℝ) - decay) * (1000 : ℝ))))))))) * avg) + ((Tensor.replicate ((1 : ℝ) - ((1 : ℝ) - (max ((1 : ℝ) - decay) ((1 : ℝ) / ((1 : ℝ) + ((count + (1 : ℝ)) * (decay / (((1 : ℝ) - decay) * (1000 : ℝ)))))))))) * param)) = ((((Tensor.replicate (count + (1 : ℝ))) * avg) + param) / (Tensor.replicate (count + (2 : ℝ)))) := by
  sorry


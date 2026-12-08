import Noether
import Noether.Generated.BrokenLayernorm

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: broken_layernorm_scale_invariant_with_eps stmt-hash=2097ce5e8736
theorem broken_layernorm_scale_invariant_with_eps {n : ℕ} (x : Tensor [n]) (eps : ℝ) (c : ℝ) (hyp0 : eps > (0 : ℝ)) (hyp1 : c > (0 : ℝ)) (hdom0 : ((Real.sqrt ((max (0 : ℝ) ((Tensor.mean (Tensor.map (fun x => x ^ (2 : ℕ)) ((Tensor.replicate c) * x))) - ((Tensor.mean ((Tensor.replicate c) * x)) ^ (2 : ℕ)))) + eps))) ≠ 0) (hdom1 : (((max (0 : ℝ) ((Tensor.mean (Tensor.map (fun x => x ^ (2 : ℕ)) ((Tensor.replicate c) * x))) - ((Tensor.mean ((Tensor.replicate c) * x)) ^ (2 : ℕ)))) + eps)) ≥ 0) (hdom2 : ((Real.sqrt ((max (0 : ℝ) ((Tensor.mean (Tensor.map (fun x => x ^ (2 : ℕ)) x)) - ((Tensor.mean x) ^ (2 : ℕ)))) + eps))) ≠ 0) (hdom3 : (((max (0 : ℝ) ((Tensor.mean (Tensor.map (fun x => x ^ (2 : ℕ)) x)) - ((Tensor.mean x) ^ (2 : ℕ)))) + eps)) ≥ 0) :
    ((((Tensor.replicate c) * x) - (Tensor.replicate (Tensor.mean ((Tensor.replicate c) * x)))) * (Tensor.replicate ((1 : ℝ) / (Real.sqrt ((max (0 : ℝ) ((Tensor.mean (Tensor.map (fun x => x ^ (2 : ℕ)) ((Tensor.replicate c) * x))) - ((Tensor.mean ((Tensor.replicate c) * x)) ^ (2 : ℕ)))) + eps))))) = ((x - (Tensor.replicate (Tensor.mean x))) * (Tensor.replicate ((1 : ℝ) / (Real.sqrt ((max (0 : ℝ) ((Tensor.mean (Tensor.map (fun x => x ^ (2 : ℕ)) x)) - ((Tensor.mean x) ^ (2 : ℕ)))) + eps))))) := by
  sorry


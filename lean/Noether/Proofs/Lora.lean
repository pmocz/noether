import Noether
import Noether.Generated.Lora

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: lora_merge_is_exact stmt-hash=8812c9f6f01c
theorem lora_merge_is_exact {m n r : ℕ} (x : Tensor [m]) (w : Tensor [m, n]) (b : Tensor [n]) (a : Tensor [m, r]) (bb : Tensor [r, n]) :
    (((Tensor.matvec (Tensor.transpose w) x) + b) + (Tensor.matvec (Tensor.transpose bb) (Tensor.matvec (Tensor.transpose a) x))) = ((Tensor.matvec (Tensor.transpose (w + (Tensor.matmul a bb))) x) + b) := by
  rw [Tensor.matvec_transpose_add, Tensor.matvec_transpose_matmul]
  ext i
  simp only [Tensor.add_apply]
  ring


-- noether: lora_fresh_adapter_is_a_no_op stmt-hash=e9e9f3a6e73f
theorem lora_fresh_adapter_is_a_no_op {m n r : ℕ} (x : Tensor [m]) (w : Tensor [m, n]) (b : Tensor [n]) (a : Tensor [m, r]) (bb : Tensor [r, n]) (hyp0 : ∀ i0, ((bb : Tensor [r, n]) i0) = (0 : ℝ)) :
    (((Tensor.matvec (Tensor.transpose w) x) + b) + (Tensor.matvec (Tensor.transpose bb) (Tensor.matvec (Tensor.transpose a) x))) = ((Tensor.matvec (Tensor.transpose w) x) + b) := by
  ext i
  simp only [Tensor.add_apply, Tensor.matvec, Tensor.transpose, hyp0, zero_mul,
    Finset.sum_const_zero, add_zero]


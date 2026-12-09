import Noether.Tensor

/-!
# Linear algebra on tensors

What `x @ W` lowers to is `matvec (transpose W) x`. These are the identities that make a chain
of such products, and a sum of weight matrices, into one product: the algebra behind merging a
LoRA adapter into its base layer.
-/

namespace Noether.Tensor

open Finset

variable {m n r : ℕ}

theorem matvec_transpose_add (a b : Tensor [m, n]) (x : Tensor [m]) :
    matvec (transpose (a + b)) x = matvec (transpose a) x + matvec (transpose b) x := by
  ext i
  simp only [matvec, transpose, add_apply]
  rw [← sum_add_distrib]
  exact sum_congr rfl fun j _ => add_mul _ _ _

/-- `x @ (A @ B) = (x @ A) @ B`. -/
theorem matvec_transpose_matmul (a : Tensor [m, r]) (b : Tensor [r, n]) (x : Tensor [m]) :
    matvec (transpose (matmul a b)) x = matvec (transpose b) (matvec (transpose a) x) := by
  ext i
  simp only [matvec, transpose, matmul, sum_mul, mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun k _ => sum_congr rfl fun j _ => ?_
  ring

/-- Adding the same vector `b` to every row of `k` adds the constant `b · q` to every entry of
`k q`. In attention that constant is a shift of all the scores, which softmax ignores. -/
theorem matvec_add_rows (k : Tensor [m, n]) (b q : Tensor [n]) :
    matvec (k + rows b) q = matvec k q + replicate (dot b q) := by
  ext i
  simp only [matvec, dot, add_apply, replicate_apply]
  rw [← sum_add_distrib]
  exact sum_congr rfl fun j _ => add_mul _ _ _

end Noether.Tensor

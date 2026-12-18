import Noether.Tensor
import Noether.Tactic.Attr
import Noether.Lemmas.Sum

/-!
# Reflection

`Tensor.rev` reverses a vector. It moves values without changing them, so it passes through
every pointwise operation; and it turns a shift by `k` into a shift by `-k`. Tagged
`noether_simp`, these lemmas push a reflection down to the inputs, where the two sides of a
mirror-symmetry claim can be compared.
-/

namespace Noether.Tensor

variable {n : ℕ}

@[noether_simp] theorem rev_add (a b : Tensor [n]) : (a + b).rev = a.rev + b.rev := rfl
@[noether_simp] theorem rev_sub (a b : Tensor [n]) : (a - b).rev = a.rev - b.rev := rfl
@[noether_simp] theorem rev_mul (a b : Tensor [n]) : (a * b).rev = a.rev * b.rev := rfl
@[noether_simp] theorem rev_div (a b : Tensor [n]) : (a / b).rev = a.rev / b.rev := rfl
@[noether_simp] theorem rev_neg (a : Tensor [n]) : (-a).rev = -a.rev := rfl
@[noether_simp] theorem rev_map (f : ℝ → ℝ) (a : Tensor [n]) : (map f a).rev = map f a.rev := rfl
@[noether_simp] theorem rev_map₂ (f : ℝ → ℝ → ℝ) (a b : Tensor [n]) :
    (map₂ f a b).rev = map₂ f a.rev b.rev := rfl
@[noether_simp] theorem rev_replicate (c : ℝ) : (replicate c : Tensor [n]).rev = replicate c := rfl

/-- A reflection turns a shift by `k` into a shift by `-k`. -/
@[noether_simp] theorem rev_roll (t : Tensor [n]) (k : ℤ) : (t.roll k).rev = t.rev.roll (-k) := by
  funext i
  simp only [rev, roll, revPerm_rollPerm, neg_neg]

@[noether_simp] theorem rev_rev (t : Tensor [n]) : t.rev.rev = t := by
  funext i
  simp only [rev, revPerm_revPerm, Prod.mk.eta]

/-- Reflection does not change a sum. -/
@[noether_simp] theorem sum_rev (t : Tensor [n]) : t.rev.sum = t.sum := by
  simp only [Tensor.sum, rev]
  exact Fintype.sum_equiv ((revPerm n).prodCongr (Equiv.refl _)) _ _ (fun _ => rfl)

end Noether.Tensor

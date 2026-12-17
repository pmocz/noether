import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.ZMod.Basic

/-!
# Shapes and index types

A shape is a `List ℕ`; the index set of a shape is a nested product of `Fin`s.
Tensors are then plain functions `Idx s → ℝ` (see `Noether/Tensor.lean`), which
means every Mathlib lemma about `Finset.sum` over a `Fintype` applies directly,
with no bridging layer.
-/

namespace Noether

/-- The shape of a tensor. -/
abbrev Shape := List ℕ

/-- Index set of a shape: `Idx [] = Unit`, `Idx (n :: s) = Fin n × Idx s`. -/
@[implicit_reducible] def Idx : Shape → Type
  | [] => Unit
  | n :: s => Fin n × Idx s

instance instFintypeIdx : (s : Shape) → Fintype (Idx s)
  | [] => inferInstanceAs (Fintype Unit)
  | _ :: s =>
    have : Fintype (Idx s) := instFintypeIdx s
    inferInstanceAs (Fintype (Fin _ × Idx s))

instance instDecEqIdx : (s : Shape) → DecidableEq (Idx s)
  | [] => inferInstanceAs (DecidableEq Unit)
  | _ :: s =>
    have : DecidableEq (Idx s) := instDecEqIdx s
    inferInstanceAs (DecidableEq (Fin _ × Idx s))

instance instNonemptyIdxNil : Nonempty (Idx []) := inferInstanceAs (Nonempty Unit)

/-- A shape whose every axis is non-empty has an index: what a softmax's sum to one needs. -/
instance instNonemptyIdxSucc (n : ℕ) (s : Shape) [Nonempty (Idx s)] :
    Nonempty (Idx ((n + 1) :: s)) :=
  inferInstanceAs (Nonempty (Fin (n + 1) × Idx s))

/-- A rank-1 index is just a `Fin n`, up to the trailing `Unit`. -/
@[simp] theorem idx_cons_nil (n : ℕ) : Idx [n] = (Fin n × Unit) := rfl

/-!
## Cyclic shifts

`rollPerm n k` is the cyclic shift of `Fin n` by `k`, packaged as an `Equiv`: it sends `i` to
`i - k`, so that `Tensor.roll t k` reads `t (i - k)` at `i`, as `jnp.roll(t, k)` does.
Packaging it this way is the whole point: `Tensor.sum_roll` then follows from
`Equiv.sum_comp` without any modular arithmetic, so all the `ZMod` reasoning is
confined to this one definition.
-/

/-- Cyclic shift of `Fin n` by `k`, as a permutation.

For `n = 0` the type is empty and the shift is trivially the identity; for
`n = m + 1` we borrow the group structure of `ZMod (m+1)`, which is *definitionally*
`Fin (m+1)`. -/
def rollPerm : (n : ℕ) → ℤ → Equiv.Perm (Fin n)
  | 0, _ => Equiv.refl _
  | (_ + 1), k => Equiv.addRight (-(k : ZMod (_ + 1)))

@[simp] theorem rollPerm_zero_shift (n : ℕ) : rollPerm n 0 = Equiv.refl _ := by
  cases n with
  | zero => rfl
  | succ m =>
    apply Equiv.ext
    intro i
    show (show ZMod (m + 1) from i) + -((0 : ℤ) : ZMod (m + 1)) = i
    rw [Int.cast_zero, neg_zero, add_zero]

theorem rollPerm_add (n : ℕ) (j k : ℤ) :
    (rollPerm n j).trans (rollPerm n k) = rollPerm n (j + k) := by
  cases n with
  | zero => exact Subsingleton.elim _ _
  | succ m =>
    apply Equiv.ext
    intro i
    show (show ZMod (m + 1) from i) + -(j : ZMod (m + 1)) + -(k : ZMod (m + 1))
      = (show ZMod (m + 1) from i) + -((j + k : ℤ) : ZMod (m + 1))
    rw [Int.cast_add, neg_add, add_assoc]

end Noether

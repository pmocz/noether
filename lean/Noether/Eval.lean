import Noether.Tensor
import Noether.Axis
import Mathlib.Tactic.NormNum
import Mathlib.Algebra.BigOperators.Fin

/-!
# Evaluating definitions on concrete tensors

`ℝ` is noncomputable, so a Lean definition cannot be run. What can be done is to prove, by
`norm_num`, that it takes a given value on given rational inputs. `noether validate --lean` does
that for every operation a kernel uses: it applies the operation's Lean rendering to literal
tensors (`Tensor.lit`) and states that the result equals what the NumPy model computes, which
`noether validate` has already compared with JAX. A statement that reduces to `False` is a
disagreement between the Lean definition and JAX.
-/

namespace Noether

/-- The row-major position of an index. -/
def Idx.flat : (s : Shape) → Idx s → ℕ
  | [], _ => 0
  | _ :: s, (i, j) => i.val * s.prod + Idx.flat s j

@[simp] theorem Idx.flat_nil (u : Idx []) : Idx.flat [] u = 0 := rfl

@[simp] theorem Idx.flat_cons {n : ℕ} {s : Shape} (p : Idx (n :: s)) :
    Idx.flat (n :: s) p =
      (show Fin n × Idx s from p).1.val * s.prod + Idx.flat s (show Fin n × Idx s from p).2 :=
  rfl

theorem Idx.forall_cons {n : ℕ} {s : Shape} {P : Idx (n :: s) → Prop} :
    (∀ i, P i) ↔ ∀ a : Fin n, ∀ b : Idx s, P (a, b) := Prod.forall

theorem Idx.forall_nil {P : Idx [] → Prop} : (∀ i, P i) ↔ P () := ⟨fun h => h (), fun h _ => h⟩

theorem Idx.sum_cons {n : ℕ} {s : Shape} (f : Idx (n :: s) → ℝ) :
    ∑ i, f i = ∑ a : Fin n, ∑ b : Idx s, f (a, b) := Fintype.sum_prod_type f

theorem Idx.sum_nil (f : Idx [] → ℝ) : ∑ i, f i = f () := by
  show ∑ i : Unit, f i = f ()
  exact Fintype.sum_unique (ι := Unit) f

theorem Idx.prod_cons {n : ℕ} {s : Shape} (f : Idx (n :: s) → ℝ) :
    ∏ i, f i = ∏ a : Fin n, ∏ b : Idx s, f (a, b) := Fintype.prod_prod_type f

theorem Idx.prod_nil (f : Idx [] → ℝ) : ∏ i, f i = f () := by
  show ∏ i : Unit, f i = f ()
  exact Fintype.prod_unique (ι := Unit) f

theorem Idx.card : (s : Shape) → Fintype.card (Idx s) = s.prod
  | [] => rfl
  | n :: s => by
    show Fintype.card (Fin n × Idx s) = n * s.prod
    rw [Fintype.card_prod, Fintype.card_fin, Idx.card s]

namespace Tensor

/-- The tensor whose entries, in row-major order, are `l`. -/
def lit (s : Shape) (l : List ℝ) : Tensor s := fun i => l.getD (Idx.flat s i) 0

/-- The mask whose entries, in row-major order, are `l`. -/
def Mask.lit (s : Shape) (l : List Bool) : Mask s := fun i => l.getD (Idx.flat s i) false

@[simp] theorem lit_apply (s : Shape) (l : List ℝ) (i : Idx s) :
    lit s l i = l.getD (Idx.flat s i) 0 := rfl

@[simp] theorem Mask.lit_apply (s : Shape) (l : List Bool) (i : Idx s) :
    Mask.lit s l i = l.getD (Idx.flat s i) false := rfl

theorem Mask.ext {s : Shape} {a b : Mask s} (h : ∀ i, a i = b i) : a = b := funext h

/-- `maximum t = v` from a position that attains `v` and a bound at every position. -/
theorem maximum_eq_of {s : Shape} {t : Tensor s} {v : ℝ} (j : Idx s) (hj : t j = v)
    (hle : ∀ i, t i ≤ v) : maximum t = v := by
  haveI : Nonempty (Idx s) := ⟨j⟩
  exact le_antisymm (ciSup_le hle) (hj ▸ le_ciSup (Set.finite_range t).bddAbove j)

/-- `minimum t = v` from a position that attains `v` and a bound at every position. -/
theorem minimum_eq_of {s : Shape} {t : Tensor s} {v : ℝ} (j : Idx s) (hj : t j = v)
    (hge : ∀ i, v ≤ t i) : minimum t = v := by
  haveI : Nonempty (Idx s) := ⟨j⟩
  exact le_antisymm (hj ▸ ciInf_le (Set.finite_range t).bddBelow j) (le_ciInf hge)

end Tensor

open Lean Meta Simp in
/-- The value of a closed `Fin` term as a numeral. `Tensor.roll` reads its input at
`rollPerm n k i`, which is `ZMod` arithmetic on literals; `simp` has no lemmas that evaluate it,
but the term reduces, and the kernel checks the reduction. -/
simproc_decl reduceClosedFinVal (Fin.val _) := fun e => do
  let_expr Fin.val _ x ← e | return .continue
  if x.hasFVar || x.hasMVar then return .continue
  let r ← withTransparency .default <| reduce e (skipTypes := true)
  match r.nat? <|> r.rawNatLit? with
  | some n => return .done { expr := mkNatLit n }
  | none => return .continue

/-- Split a statement about every index of a concrete shape into one statement per index. -/
macro "noether_enum" : tactic =>
  `(tactic| simp only [Idx.forall_cons, Idx.forall_nil, Fin.forall_fin_succ,
    IsEmpty.forall_iff, Fin.forall_fin_zero_pi, and_true, true_and])

/-- Prove that a definition takes a given value on literal tensors, or reduce the claim to
`False` when it does not. -/
macro "noether_eval" : tactic =>
  `(tactic|
    (try first | apply Tensor.ext | apply Tensor.Mask.ext
     try noether_enum
     try simp only [Tensor.sum, Tensor.sum0, Tensor.sumAxis, Tensor.prod, Tensor.mean, Tensor.dot,
       Tensor.matvec, Tensor.matmul, Tensor.batchedMatmul, Tensor.batchedMatvec, Tensor.batchedDot,
       Tensor.vmap0, Tensor.vmap0₂, Idx.sum_cons, Idx.sum_nil, Idx.prod_cons, Idx.prod_nil, Idx.card,
       Fin.sum_univ_succ, Fin.sum_univ_zero, Fin.prod_univ_succ, Fin.prod_univ_zero]
     try simp [Tensor.roll, Tensor.roll0, Tensor.roll1, Tensor.roll2, Tensor.roll3, Tensor.rollAxis,
       Tensor.onAxis, Tensor.broadcastAxis, Shape.removeAxis, Shape.insertAxis,
       Idx.splitAxis, Idx.dropInserted, rollPerm, Tensor.rev, Tensor.rev0, revPerm,
       Tensor.slice, Tensor.slice0, Tensor.slice1, Tensor.get, Tensor.last, Tensor.append,
       Tensor.diff, Tensor.rows,
       Tensor.cols, Tensor.transpose, Tensor.select, Tensor.cmp₂, Tensor.replicate, Tensor.map,
       Tensor.map₂, Tensor.mand, Tensor.mor, Tensor.ofInt, Tensor.ofMask, Tensor.replicateMask, Tensor.allTrue,
       Tensor.row, Tensor.elem, Tensor.face1, Tensor.cast0, Tensor.cast1, Tensor.pad0,
       Tensor.pad1, Tensor.padWrap0, Tensor.padWrap1, Tensor.unflatten, Tensor.flatten,
       Tensor.iota, Tensor.window, Tensor.mnot, Tensor.meq, Tensor.mne, Tensor.allOf, Tensor.anyOf, Tensor.append0,
       Tensor.append1, Noether.fmod, Noether.trunc, Noether.floorR, Noether.ceilR,
       List.getD, Fin.succ, Fin.castSucc, Fin.last, reduceClosedFinVal]
     try norm_num [List.getD, Real.sign_of_pos, Real.sign_of_neg, Real.sign_zero]
     try decide))

end Noether

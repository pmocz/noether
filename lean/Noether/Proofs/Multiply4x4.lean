import Noether
import Noether.Generated.Multiply4x4

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

/-!
AlphaEvolve's 48 multiplications, in three steps:

* `table_is_right`: the 4096 coefficients come out right, checked exactly on Gaussian integers;
* `outBlock_apply`: so the algorithm that the table describes multiplies matrices of blocks;
* `output_block`: the kernel's traced definition is that algorithm, by computation.
-/

set_option maxRecDepth 100000
set_option maxHeartbeats 1000000

namespace AlphaEvolve

/-- A multiplication: its combination of `A`'s blocks, of `B`'s, and its coefficients in the output. -/
def algorithm : List (List (ℤ × ℤ) × List (ℤ × ℤ) × List (ℤ × ℤ)) :=
  let o := (0, 0); let p := (1, 0); let m := (-1, 0); let i := (0, 1); let j := (0, -1)
  let a := (1, 1); let b := (1, -1); let c := (-1, 1); let d := (-1, -1)
  [([a, a, o, o, b, b, o, o, b, b, o, o, b, b, o, o],
     [m, o, o, o, m, o, o, o, p, o, o, o, j, o, o, o],
     [i, j, o, i, m, p, o, m, j, i, o, j, j, i, o, j]),
   ([a, o, o, c, a, o, o, c, d, o, o, b, b, o, o, a],
     [o, i, o, i, o, i, o, i, o, i, o, i, o, p, o, p],
     [j, o, o, j, m, o, o, m, i, o, o, i, j, o, o, j]),
   ([o, m, p, o, o, j, i, o, o, i, j, o, o, j, i, o],
     [o, a, o, o, o, d, o, o, o, a, o, o, o, b, o, o],
     [o, p, m, o, o, m, p, o, o, i, j, o, o, m, p, o]),
   ([j, m, p, m, i, m, p, p, j, m, p, m, m, j, i, i],
     [j, o, i, o, o, j, j, o, o, i, i, o, p, o, m, o],
     [o, d, p, i, o, b, m, i, o, d, p, i, o, d, i, p]),
   ([a, d, o, o, c, b, o, o, c, b, o, o, b, c, o, o],
     [m, o, p, p, p, o, m, m, p, o, m, m, i, o, j, j],
     [o, o, o, j, o, o, o, m, o, o, o, j, o, o, o, i]),
   ([o, o, b, d, o, o, b, d, o, o, c, a, o, o, d, c],
     [o, p, o, p, o, p, o, p, o, p, o, p, o, i, o, i],
     [m, p, m, o, m, p, m, o, i, j, i, o, p, m, p, o]),
   ([i, o, o, p, m, o, o, i, p, o, o, j, m, o, o, i],
     [o, d, o, o, o, a, o, o, o, a, o, o, o, b, o, o],
     [o, p, o, m, o, p, o, m, o, i, o, j, o, p, o, m]),
   ([a, d, o, o, d, a, o, o, d, a, o, o, c, b, o, o],
     [m, o, o, p, p, o, o, m, m, o, o, p, i, o, o, j],
     [o, o, o, p, o, o, o, m, o, o, o, i, o, o, o, m]),
   ([j, j, m, j, p, p, j, p, m, m, j, p, p, p, i, m],
     [p, o, m, m, p, o, m, m, o, p, o, o, o, j, o, o],
     [p, m, j, p, j, i, m, j, j, i, p, j, i, j, m, i]),
   ([c, o, o, d, a, o, o, c, d, o, o, b, d, o, o, b],
     [o, i, i, i, o, i, i, i, o, j, j, j, o, p, p, p],
     [i, o, o, i, j, o, o, j, p, o, o, p, i, o, o, i]),
   ([c, b, o, o, c, b, o, o, b, c, o, o, a, d, o, o],
     [o, i, o, i, o, j, o, j, o, j, o, j, o, m, o, m],
     [o, o, o, m, o, o, o, m, o, o, o, j, o, o, o, m]),
   ([p, p, j, m, m, m, i, p, p, p, i, p, j, j, p, j],
     [j, o, o, i, j, o, o, i, o, i, i, o, o, m, m, o],
     [c, b, i, m, b, c, j, p, a, d, i, p, c, b, m, i]),
   ([o, a, d, o, o, c, b, o, o, c, b, o, o, b, c, o],
     [m, o, p, p, m, o, p, p, p, o, m, m, i, o, j, j],
     [o, m, p, o, o, p, m, o, o, i, j, o, o, m, p, o]),
   ([o, b, c, o, o, b, c, o, o, b, c, o, o, a, d, o],
     [i, o, j, o, j, o, i, o, i, o, j, o, m, o, p, o],
     [o, i, j, o, o, m, p, o, o, i, j, o, o, i, j, o]),
   ([i, m, p, m, p, j, i, i, p, i, j, i, p, j, i, i],
     [o, m, o, o, m, o, o, o, p, o, o, o, o, i, o, o],
     [p, i, j, p, j, m, p, j, i, m, p, i, j, m, p, j]),
   ([o, o, c, a, o, o, b, d, o, o, b, d, o, o, d, c],
     [i, o, o, j, i, o, o, j, j, o, o, i, p, o, o, m],
     [j, i, j, o, i, j, i, o, m, p, m, o, j, i, j, o]),
   ([m, i, i, j, m, j, j, j, m, i, i, j, j, p, p, p],
     [o, p, p, o, p, o, m, o, p, o, m, o, o, j, j, o],
     [d, o, m, j, c, o, m, i, d, o, m, j, a, o, i, p]),
   ([a, a, o, o, a, a, o, o, a, a, o, o, c, c, o, o],
     [j, o, i, o, j, o, i, o, j, o, i, o, p, o, m, o],
     [i, j, o, i, i, j, o, i, p, m, o, p, j, i, o, j]),
   ([i, i, m, i, i, i, m, i, i, i, p, j, m, m, i, p],
     [o, j, o, j, o, j, o, j, j, o, i, o, p, o, m, o],
     [d, a, m, j, d, a, m, j, c, b, m, i, a, d, i, p]),
   ([o, o, b, a, o, o, b, a, o, o, b, a, o, o, a, c],
     [j, o, i, o, i, o, j, o, i, o, j, o, p, o, m, o],
     [o, o, i, o, o, o, i, o, o, o, m, o, o, o, i, o]),
   ([o, a, d, o, o, a, d, o, o, d, a, o, o, b, c, o],
     [o, j, o, j, o, j, o, j, o, i, o, i, o, p, o, p],
     [o, p, m, o, o, i, j, o, o, m, p, o, o, m, p, o]),
   ([i, j, m, j, j, i, p, i, j, i, m, j, m, p, i, m],
     [o, m, m, o, o, p, p, o, m, o, o, p, i, o, o, j],
     [o, o, i, m, o, o, j, p, o, o, j, m, o, o, p, j]),
   ([d, o, o, c, b, o, o, d, b, o, o, d, c, o, o, a],
     [j, o, i, i, j, o, i, i, j, o, i, i, p, o, m, m],
     [o, m, o, p, o, m, o, p, o, i, o, j, o, p, o, m]),
   ([o, o, d, b, o, o, b, a, o, o, b, a, o, o, c, d],
     [m, o, p, p, m, o, p, p, m, o, p, p, i, o, j, j],
     [o, o, m, o, o, o, i, o, o, o, p, o, o, o, m, o]),
   ([m, p, j, m, j, i, p, j, j, i, m, i, i, j, p, j],
     [o, i, o, o, o, j, o, o, j, o, i, i, p, o, m, m],
     [j, i, j, p, m, p, m, j, m, p, m, i, p, m, p, j]),
   ([o, o, b, a, o, o, d, b, o, o, a, c, o, o, a, c],
     [o, i, i, i, o, i, i, i, o, j, j, j, o, m, m, m],
     [o, o, m, o, o, o, j, o, o, o, p, o, o, o, p, o]),
   ([o, a, a, o, o, d, d, o, o, a, a, o, o, b, b, o],
     [o, p, p, o, o, m, m, o, o, m, m, o, o, j, j, o],
     [i, o, i, o, p, o, p, o, i, o, i, o, j, o, j, o]),
   ([j, j, p, i, m, m, j, p, m, m, i, m, m, m, i, m],
     [o, i, i, i, o, i, i, i, j, o, o, o, m, o, o, o],
     [i, j, p, i, m, p, i, m, p, m, i, p, p, m, i, p]),
   ([c, c, o, o, d, d, o, o, a, a, o, o, d, d, o, o],
     [o, p, o, o, o, p, o, o, o, p, o, o, o, j, o, o],
     [p, m, o, p, j, i, o, j, m, p, o, m, p, m, o, p]),
   ([a, o, o, b, d, o, o, c, a, o, o, b, b, o, o, d],
     [o, i, i, o, o, j, j, o, o, i, i, o, o, m, m, o],
     [o, j, o, i, o, p, o, m, o, j, o, i, o, j, o, i]),
   ([o, a, a, o, o, d, d, o, o, d, d, o, o, c, c, o],
     [m, o, o, p, m, o, o, p, m, o, o, p, i, o, o, j],
     [i, o, i, o, p, o, p, o, j, o, j, o, i, o, i, o]),
   ([p, m, j, p, p, m, j, p, m, p, j, p, j, i, p, i],
     [p, o, m, o, m, o, p, o, o, m, o, m, o, i, o, i],
     [o, o, m, j, o, o, m, j, o, o, p, j, o, o, j, m]),
   ([o, o, a, b, o, o, c, a, o, o, b, d, o, o, c, a],
     [o, i, o, o, o, j, o, o, o, j, o, o, o, p, o, o],
     [j, i, j, o, m, p, m, o, j, i, j, o, i, j, i, o]),
   ([p, i, j, j, m, i, j, i, m, j, i, i, i, p, m, p],
     [o, m, o, m, p, o, o, m, m, o, o, p, o, j, o, j],
     [o, d, p, i, o, b, m, i, o, a, m, j, o, a, j, m]),
   ([j, i, m, i, m, p, i, p, p, m, i, p, p, m, i, p],
     [i, o, o, o, j, o, o, o, o, i, i, i, o, m, m, m],
     [p, m, p, i, i, j, i, m, j, i, j, m, j, i, j, m]),
   ([o, o, b, a, o, o, c, d, o, o, b, a, o, o, d, b],
     [o, j, j, o, o, i, i, o, o, j, j, o, o, m, m, o],
     [o, o, i, o, o, o, j, o, o, o, m, o, o, o, j, o]),
   ([o, d, d, o, o, c, c, o, o, b, b, o, o, b, b, o],
     [o, m, m, m, o, m, m, m, o, m, m, m, o, j, j, j],
     [p, o, p, o, p, o, p, o, j, o, j, o, m, o, m, o]),
   ([p, j, j, j, i, m, m, p, i, p, p, p, j, p, p, m],
     [o, i, i, i, j, o, i, i, j, o, i, i, o, m, m, m],
     [j, m, j, p, m, j, m, i, m, i, m, j, p, i, p, j]),
   ([o, b, b, o, o, d, d, o, o, d, d, o, o, d, d, o],
     [i, o, o, o, j, o, o, o, j, o, o, o, m, o, o, o],
     [m, o, m, o, m, o, m, o, j, o, j, o, m, o, m, o]),
   ([m, j, j, j, m, i, i, j, p, i, i, i, i, p, p, m],
     [j, o, o, i, o, i, o, i, o, i, o, i, m, o, o, p],
     [b, o, j, p, d, o, j, m, c, o, i, m, b, o, p, j]),
   ([d, d, o, o, a, a, o, o, d, d, o, o, c, c, o, o],
     [o, i, i, o, o, i, i, o, o, j, j, o, o, p, p, o],
     [j, i, o, j, i, j, o, i, m, p, o, m, j, i, o, j]),
   ([b, o, o, d, c, o, o, a, c, o, o, a, a, o, o, b],
     [p, o, o, m, p, o, o, m, m, o, o, p, i, o, o, j],
     [o, i, o, j, o, m, o, p, o, j, o, i, o, j, o, i]),
   ([a, o, o, c, b, o, o, a, b, o, o, a, b, o, o, a],
     [i, o, o, o, j, o, o, o, i, o, o, o, p, o, o, o],
     [m, o, o, m, p, o, o, p, j, o, o, j, p, o, o, p]),
   ([i, p, m, m, p, i, j, i, m, i, j, j, m, j, i, j],
     [p, o, m, m, o, m, m, m, o, p, p, p, j, o, i, i],
     [m, j, i, m, i, p, m, i, i, m, p, i, j, m, p, j]),
   ([o, o, b, d, o, o, d, c, o, o, d, c, o, o, d, c],
     [j, o, o, o, i, o, o, o, j, o, o, o, p, o, o, o],
     [m, p, m, o, j, i, j, o, m, p, m, o, m, p, m, o]),
   ([c, b, o, o, a, d, o, o, d, a, o, o, d, a, o, o],
     [o, j, j, j, o, i, i, i, o, j, j, j, o, p, p, p],
     [o, o, o, j, o, o, o, p, o, o, o, j, o, o, o, j]),
   ([b, o, o, a, b, o, o, a, b, o, o, a, a, o, o, c],
     [m, o, p, o, p, o, m, o, p, o, m, o, i, o, j, o],
     [j, o, o, j, m, o, o, m, j, o, o, j, i, o, o, i]),
   ([p, i, i, j, i, p, p, p, j, p, p, m, i, p, p, p],
     [p, o, o, o, o, p, o, o, o, p, o, o, i, o, o, o],
     [p, j, p, i, j, p, j, m, i, p, i, m, j, p, j, m])]

/-- Python's `plus`: add, subtract or skip. -/
def plus {α : Type} [Add α] [Sub α] [Neg α] (x : Option α) (y : α) (s : ℤ) : Option α :=
  match s, x with
  | .ofNat 0, x => x
  | .ofNat (_ + 1), none => some y
  | .ofNat (_ + 1), some x => some (x + y)
  | .negSucc _, none => some (-y)
  | .negSucc _, some x => some (x - y)

/-- Python's `combine`: the sum of `c * (re k, im k)`, over the coefficients in the list. -/
def combine {α : Type} [Add α] [Sub α] [Neg α] (re im : ℕ → α) :
    List (ℤ × ℤ) → ℕ → Option α × Option α → Option α × Option α
  | [], _, acc => acc
  | c :: cs, k, acc => combine re im cs (k + 1)
      (plus (plus acc.1 (re k) c.1) (im k) (-c.2), plus (plus acc.2 (im k) c.1) (re k) c.2)

abbrev Block (n m : ℕ) := Tensor [n, m] × Tensor [n, m]

noncomputable def total {n m : ℕ} (z : ℕ → Block n m) (cs : List (ℤ × ℤ)) : Block n m :=
  let s := combine (fun k => (z k).1) (fun k => (z k).2) cs 0 (none, none)
  (s.1.getD 0, s.2.getD 0)

/-- Python's `times`. -/
noncomputable def times {n m p : ℕ} (a : Block n m) (b : Block m p) : Block n p :=
  (a.1.matmul b.1 - a.2.matmul b.2, a.1.matmul b.2 + a.2.matmul b.1)

noncomputable def outBlock {n m p : ℕ} (A : ℕ → Block n m) (B : ℕ → Block m p) (k : ℕ) : Block n p :=
  total (fun r => (algorithm[r]?).elim (0, 0) fun t => times (total A t.1) (total B t.2.1))
    (algorithm.map fun t => t.2.2.getD k (0, 0))

noncomputable def blocks {n m : ℕ} (x y : Tensor [4, 4, n, m]) (k : ℕ) : Block n m :=
  (Tensor.row (Tensor.row x (Fin.ofNat 4 (k / 4))) (Fin.ofNat 4 k),
   Tensor.row (Tensor.row y (Fin.ofNat 4 (k / 4))) (Fin.ofNat 4 k))

open Lean Elab Tactic Meta in
/-- Close `a = b` by `rfl`, checked by the kernel alone. -/
elab "kernel_rfl" : tactic => do
  let g ← getMainGoal
  let some (_, a, _) := (← instantiateMVars (← g.getType)).eq? | throwError "not an equation"
  g.assign (← mkEqRefl a)

/-! ### The table is right: an exact check on Gaussian integers -/

def signs (c : ℤ × ℤ) : ℤ × ℤ := (c.1.sign, c.2.sign)

def mulZ (a b : ℤ × ℤ) : ℤ × ℤ := (a.1 * b.1 - a.2 * b.2, a.1 * b.2 + a.2 * b.1)

/-- The coefficient of `A i * B j` in block `k` of the output: one row of the table's share. -/
def share (k i j : ℕ) (t : List (ℤ × ℤ) × List (ℤ × ℤ) × List (ℤ × ℤ)) : ℤ × ℤ :=
  mulZ (signs (t.2.2.getD k (0, 0))) (mulZ (signs (t.1.getD i (0, 0))) (signs (t.2.1.getD j (0, 0))))

def sumZ {T : Type} (f : T → ℤ × ℤ) : List T → ℤ × ℤ
  | [] => (0, 0)
  | t :: ts => let s := sumZ f ts; let a := f t; (a.1 + s.1, a.2 + s.2)

/-- Eight times the coefficient that a matrix product has. -/
def wanted (k i j : ℕ) : ℤ × ℤ :=
  if i / 4 = k / 4 ∧ i % 4 = j / 4 ∧ j % 4 = k % 4 then (8, 0) else (0, 0)

theorem table_is_right : ∀ k < 16, ∀ i < 16, ∀ j < 16,
    sumZ (share k i j) algorithm = wanted k i j := by decide +kernel

theorem table_sizes : algorithm.length = 48 ∧
    ∀ t ∈ algorithm, t.1.length = 16 ∧ t.2.1.length = 16 := by decide +kernel

/-! ### From the table to blocks -/

attribute [local irreducible] algorithm

noncomputable def toC (c : ℤ × ℤ) : ℂ := ⟨c.1, c.2⟩

theorem toC_mulZ (a b : ℤ × ℤ) : toC (mulZ a b) = toC a * toC b := by
  apply Complex.ext <;> simp [toC, mulZ]

theorem toC_sumZ {T : Type} (f : T → ℤ × ℤ) (d : T) (l : List T) :
    toC (sumZ f l) = ∑ r ∈ Finset.range l.length, toC (f (l.getD r d)) := by
  induction l with
  | nil => apply Complex.ext <;> simp [toC, sumZ]
  | cons t ts ih =>
    rw [List.length_cons, Finset.sum_range_succ']
    simp only [List.getD_cons_succ, List.getD_cons_zero]
    rw [← ih]
    apply Complex.ext <;> simp [toC, sumZ, add_comm]

/-- An entry of a block, as a complex number. -/
noncomputable def entry {s : Shape} (z : Tensor s × Tensor s) (i : Idx s) : ℂ := ⟨z.1 i, z.2 i⟩

theorem plus_apply {s : Shape} (x : Option (Tensor s)) (y : Tensor s) (c : ℤ) (i : Idx s) :
    (plus x y c).getD 0 i = x.getD 0 i + c.sign * y i := by
  rcases c with (_ | n) | n <;> cases x <;>
    simp [plus, sub_eq_add_neg, Int.sign]

theorem combine_apply {s : Shape} (re im : ℕ → Tensor s) (i : Idx s) (cs : List (ℤ × ℤ)) :
    ∀ (k : ℕ) (acc : Option (Tensor s) × Option (Tensor s)),
    entry ((combine re im cs k acc).1.getD 0, (combine re im cs k acc).2.getD 0) i
      = entry (acc.1.getD 0, acc.2.getD 0) i
        + ∑ j ∈ Finset.range cs.length, toC (signs (cs.getD j (0, 0))) * entry (re (k + j), im (k + j)) i := by
  induction cs with
  | nil => intro k acc; simp [combine]
  | cons c cs ih =>
    intro k acc
    rw [combine, ih, List.length_cons, Finset.sum_range_succ']
    simp only [List.getD_cons_succ, List.getD_cons_zero, add_zero]
    have h : ∀ j, k + 1 + j = k + (j + 1) := fun j => by omega
    simp only [h]
    rw [add_comm (Finset.sum _ _), ← add_assoc]
    congr 1
    apply Complex.ext <;>
      simp only [entry, plus_apply, toC, signs, Complex.add_re, Complex.add_im, Complex.mul_re,
        Complex.mul_im, Int.sign_neg, Int.cast_neg] <;> ring

theorem total_apply {n m : ℕ} (z : ℕ → Block n m) (cs : List (ℤ × ℤ)) (i : Idx [n, m]) :
    entry (total z cs) i
      = ∑ j ∈ Finset.range cs.length, toC (signs (cs.getD j (0, 0))) * entry (z j) i := by
  have h := combine_apply (fun k => (z k).1) (fun k => (z k).2) i cs 0 (none, none)
  have h0 : entry ((none : Option (Tensor [n, m])).getD 0, (none : Option (Tensor [n, m])).getD 0) i = 0 := by
    apply Complex.ext <;> simp [entry]
  simp only [h0, zero_add] at h
  exact h

theorem times_apply {n m p : ℕ} (a : Block n m) (b : Block m p) (i : Fin n) (q : Fin p) :
    entry (times a b) (i, q, ()) = ∑ x : Fin m, entry a (i, x, ()) * entry b (x, q, ()) := by
  apply Complex.ext
  · simp [entry, times, Tensor.matmul, Complex.re_sum, Finset.sum_sub_distrib]
  · simp [entry, times, Tensor.matmul, Complex.im_sum, Finset.sum_add_distrib]

/-- Bilinearity: expand the products and collect the coefficient of each `A i * B j`. -/
theorem collect {X : Type} [Fintype X] (R N M : Finset ℕ) (w : ℕ → ℂ) (u v : ℕ → ℕ → ℂ) (A B : ℕ → X → ℂ) :
    ∑ r ∈ R, w r * ∑ x, (∑ i ∈ N, u r i * A i x) * (∑ j ∈ M, v r j * B j x)
      = ∑ i ∈ N, ∑ j ∈ M, (∑ r ∈ R, w r * (u r i * v r j)) * ∑ x, A i x * B j x := by
  have h : ∀ r x, w r * ((∑ i ∈ N, u r i * A i x) * (∑ j ∈ M, v r j * B j x))
      = ∑ i ∈ N, ∑ j ∈ M, w r * (u r i * v r j) * (A i x * B j x) := by
    intro r x
    rw [Finset.sum_mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  calc _ = ∑ r ∈ R, ∑ i ∈ N, ∑ j ∈ M, ∑ x, w r * (u r i * v r j) * (A i x * B j x) := by
        refine Finset.sum_congr rfl fun r _ => ?_
        rw [Finset.mul_sum, Finset.sum_congr rfl fun x _ => h r x, Finset.sum_comm]
        exact Finset.sum_congr rfl fun i _ => Finset.sum_comm
    _ = _ := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [Finset.sum_mul]
        exact Finset.sum_congr rfl fun r _ => (Finset.mul_sum _ _ _).symm

/-- Block `k` of the matrix product: a row of `A` times a column of `B`. -/
noncomputable def product {n m p : ℕ} (A : ℕ → Block n m) (B : ℕ → Block m p) (k : ℕ) : Block n p :=
  let t := fun j => times (A (4 * (k / 4) + j)) (B (4 * j + k % 4))
  (replicate 0 + (t 0).1 + (t 1).1 + (t 2).1 + (t 3).1,
   replicate 0 + (t 0).2 + (t 1).2 + (t 2).2 + (t 3).2)

theorem outBlock_apply {n m p : ℕ} (A : ℕ → Block n m) (B : ℕ → Block m p) (k : ℕ) (hk : k < 16)
    (i : Idx [n, p]) : entry (outBlock A B k) i = 8 * entry (product A B k) i := by
  obtain ⟨a, q, ⟨⟩⟩ := i
  have hr : ∀ r ∈ Finset.range 48, algorithm[r]? = some (algorithm.getD r ([], [], [])) := by
    intro r hr
    have : r < algorithm.length := by rw [table_sizes.1]; exact Finset.mem_range.mp hr
    rw [List.getD, List.getElem?_eq_getElem this]; rfl
  have hs : ∀ r ∈ Finset.range 48, (algorithm.getD r ([], [], [])).1.length = 16 ∧
      (algorithm.getD r ([], [], [])).2.1.length = 16 := by
    intro r h
    exact table_sizes.2 _ (List.mem_of_getElem? (hr r h))
  have h1 : entry (outBlock A B k) (a, q, ()) = ∑ r ∈ Finset.range 48,
      toC (signs ((algorithm.getD r ([], [], [])).2.2.getD k (0, 0))) * ∑ x : Fin m,
        (∑ i ∈ Finset.range 16, toC (signs ((algorithm.getD r ([], [], [])).1.getD i (0, 0)))
            * entry (A i) (a, x, ()))
          * (∑ j ∈ Finset.range 16, toC (signs ((algorithm.getD r ([], [], [])).2.1.getD j (0, 0)))
            * entry (B j) (x, q, ())) := by
    rw [outBlock, total_apply, List.length_map, table_sizes.1]
    refine Finset.sum_congr rfl fun r h => ?_
    congr 1
    · rw [List.getD, List.getElem?_map, hr r h]; rfl
    · rw [hr r h]
      simp only [Option.elim, times_apply, total_apply, (hs r h).1, (hs r h).2]
  have h2 : ∀ i ∈ Finset.range 16, ∀ j ∈ Finset.range 16, (∑ r ∈ Finset.range 48,
      toC (signs ((algorithm.getD r ([], [], [])).2.2.getD k (0, 0)))
        * (toC (signs ((algorithm.getD r ([], [], [])).1.getD i (0, 0)))
          * toC (signs ((algorithm.getD r ([], [], [])).2.1.getD j (0, 0))))) = toC (wanted k i j) := by
    intro i hi j hj
    rw [← table_is_right k hk i (Finset.mem_range.mp hi) j (Finset.mem_range.mp hj),
      toC_sumZ _ ([], [], []), table_sizes.1]
    exact Finset.sum_congr rfl fun r _ => by rw [share, toC_mulZ, toC_mulZ]
  rw [h1, collect]
  rw [Finset.sum_congr rfl fun i hi => Finset.sum_congr rfl fun j hj => by rw [h2 i hi j hj]]
  have h8 : toC (8, 0) = 8 := by apply Complex.ext <;> simp [toC]
  have h0 : toC (0, 0) = 0 := by apply Complex.ext <;> simp [toC]
  have hp : entry (product A B k) (a, q, ()) = ∑ j ∈ Finset.range 4,
      ∑ x : Fin m, entry (A (4 * (k / 4) + j)) (a, x, ()) * entry (B (4 * j + k % 4)) (x, q, ()) := by
    simp only [← times_apply, Finset.sum_range_succ, Finset.sum_range_zero]
    apply Complex.ext <;> simp [entry, product]
  rw [hp]
  generalize hS : (fun i j => ∑ x : Fin m, entry (A i) (a, x, ()) * entry (B j) (x, q, ())) = S
  have hS' : ∀ i j, ∑ x : Fin m, entry (A i) (a, x, ()) * entry (B j) (x, q, ()) = S i j :=
    fun i j => congrFun (congrFun hS i) j
  simp only [hS']
  clear hS hS' h1 h2 hr hs hp
  interval_cases k <;> simp [Finset.sum_range_succ, wanted, h8, h0] <;> ring

theorem real_part {n m p : ℕ} {A : ℕ → Block n m} {B : ℕ → Block m p} (k : ℕ) (hk : k < 16) (i : Idx [n, p]) :
    (outBlock A B k).1 i / 8 = (product A B k).1 i := by
  have h := congrArg Complex.re (outBlock_apply A B k hk i)
  simp [entry] at h
  linarith

theorem imaginary_part {n m p : ℕ} {A : ℕ → Block n m} {B : ℕ → Block m p} (k : ℕ) (hk : k < 16)
    (i : Idx [n, p]) : (outBlock A B k).2 i / 8 = (product A B k).2 i := by
  have h := congrArg Complex.im (outBlock_apply A B k hk i)
  simp [entry] at h
  linarith

/-- One block of the output. The kernel compares the emitted definition with the table's algorithm,
and the statement's right side with `product`; `h` is the equation between the two. -/
macro "output_block " h:term : tactic =>
  `(tactic| (funext x; refine Eq.trans ?_ (($h (by norm_num) x).trans ?_) <;> kernel_rfl))

end AlphaEvolve

open AlphaEvolve

-- noether: multiply_4x4_is_the_product stmt-hash=6cb2e9654de6
theorem multiply_4x4_is_the_product {m n p : ℕ} (Ar : Tensor [4, 4, n, m]) (Ai : Tensor [4, 4, n, m]) (Br : Tensor [4, 4, m, p]) (Bi : Tensor [4, 4, m, p]) (hdom0 : ∀ i, ((Tensor.replicate (8 : ℝ)) : Tensor [32, n, p]) i ≠ 0) :
    (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨0, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨0, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨0, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨0, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨0, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨0, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨16, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨0, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨0, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨0, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨0, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨0, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨1, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨1, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨1, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨1, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨1, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨1, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨17, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨1, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨1, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨1, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨1, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨1, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨2, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨2, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨2, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨2, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨2, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨2, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨18, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨2, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨2, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨2, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨2, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨2, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨3, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨3, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨3, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨3, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨3, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨3, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨19, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨3, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨3, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨3, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨0, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨3, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨0, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨3, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨4, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨0, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨0, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨0, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨0, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨0, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨20, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨0, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨0, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨0, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨0, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨0, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨5, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨1, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨1, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨1, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨1, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨1, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨21, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨1, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨1, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨1, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨1, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨1, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨6, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨2, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨2, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨2, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨2, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨2, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨22, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨2, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨2, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨2, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨2, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨2, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨7, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨3, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨3, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨3, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨3, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨3, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨23, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨3, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨3, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨3, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨1, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨3, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨1, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨3, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨8, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨0, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨0, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨0, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨0, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨0, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨24, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨0, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨0, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨0, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨0, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨0, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨9, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨1, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨1, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨1, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨1, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨1, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨25, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨1, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨1, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨1, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨1, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨1, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨10, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨2, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨2, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨2, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨2, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨2, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨26, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨2, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨2, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨2, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨2, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨2, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨11, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨3, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨3, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨3, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨3, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨3, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨27, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨3, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨3, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨3, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨2, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨3, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨2, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨3, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨12, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨0, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨0, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨0, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨0, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨0, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨28, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨0, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨0, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨0, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨0, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨0, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨0, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨13, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨1, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨1, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨1, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨1, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨1, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨29, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨1, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨1, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨1, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨1, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨1, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨1, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨14, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨2, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨2, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨2, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨2, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨2, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨30, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨2, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨2, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨2, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨2, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨2, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨2, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨15, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨3, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨3, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨3, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨3, by omega⟩)) - (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨3, by omega⟩)))) : Tensor [n, p])) ∧ (((Tensor.row (multiply_4x4 Ar Ai Br Bi) ⟨31, by omega⟩) : Tensor [n, p]) = ((((((Tensor.replicate (0 : ℝ)) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Bi ⟨0, by omega⟩) ⟨3, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨0, by omega⟩) (Tensor.row (Tensor.row Br ⟨0, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Bi ⟨1, by omega⟩) ⟨3, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨1, by omega⟩) (Tensor.row (Tensor.row Br ⟨1, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Bi ⟨2, by omega⟩) ⟨3, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨2, by omega⟩) (Tensor.row (Tensor.row Br ⟨2, by omega⟩) ⟨3, by omega⟩)))) + ((Tensor.matmul (Tensor.row (Tensor.row Ar ⟨3, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Bi ⟨3, by omega⟩) ⟨3, by omega⟩)) + (Tensor.matmul (Tensor.row (Tensor.row Ai ⟨3, by omega⟩) ⟨3, by omega⟩) (Tensor.row (Tensor.row Br ⟨3, by omega⟩) ⟨3, by omega⟩)))) : Tensor [n, p])) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · output_block (real_part (A := blocks Ar Ai) (B := blocks Br Bi) 0)
  · output_block (imaginary_part (A := blocks Ar Ai) (B := blocks Br Bi) 0)
  · output_block (real_part (A := blocks Ar Ai) (B := blocks Br Bi) 1)
  · output_block (imaginary_part (A := blocks Ar Ai) (B := blocks Br Bi) 1)
  · output_block (real_part (A := blocks Ar Ai) (B := blocks Br Bi) 2)
  · output_block (imaginary_part (A := blocks Ar Ai) (B := blocks Br Bi) 2)
  · output_block (real_part (A := blocks Ar Ai) (B := blocks Br Bi) 3)
  · output_block (imaginary_part (A := blocks Ar Ai) (B := blocks Br Bi) 3)
  · output_block (real_part (A := blocks Ar Ai) (B := blocks Br Bi) 4)
  · output_block (imaginary_part (A := blocks Ar Ai) (B := blocks Br Bi) 4)
  · output_block (real_part (A := blocks Ar Ai) (B := blocks Br Bi) 5)
  · output_block (imaginary_part (A := blocks Ar Ai) (B := blocks Br Bi) 5)
  · output_block (real_part (A := blocks Ar Ai) (B := blocks Br Bi) 6)
  · output_block (imaginary_part (A := blocks Ar Ai) (B := blocks Br Bi) 6)
  · output_block (real_part (A := blocks Ar Ai) (B := blocks Br Bi) 7)
  · output_block (imaginary_part (A := blocks Ar Ai) (B := blocks Br Bi) 7)
  · output_block (real_part (A := blocks Ar Ai) (B := blocks Br Bi) 8)
  · output_block (imaginary_part (A := blocks Ar Ai) (B := blocks Br Bi) 8)
  · output_block (real_part (A := blocks Ar Ai) (B := blocks Br Bi) 9)
  · output_block (imaginary_part (A := blocks Ar Ai) (B := blocks Br Bi) 9)
  · output_block (real_part (A := blocks Ar Ai) (B := blocks Br Bi) 10)
  · output_block (imaginary_part (A := blocks Ar Ai) (B := blocks Br Bi) 10)
  · output_block (real_part (A := blocks Ar Ai) (B := blocks Br Bi) 11)
  · output_block (imaginary_part (A := blocks Ar Ai) (B := blocks Br Bi) 11)
  · output_block (real_part (A := blocks Ar Ai) (B := blocks Br Bi) 12)
  · output_block (imaginary_part (A := blocks Ar Ai) (B := blocks Br Bi) 12)
  · output_block (real_part (A := blocks Ar Ai) (B := blocks Br Bi) 13)
  · output_block (imaginary_part (A := blocks Ar Ai) (B := blocks Br Bi) 13)
  · output_block (real_part (A := blocks Ar Ai) (B := blocks Br Bi) 14)
  · output_block (imaginary_part (A := blocks Ar Ai) (B := blocks Br Bi) 14)
  · output_block (real_part (A := blocks Ar Ai) (B := blocks Br Bi) 15)
  · output_block (imaginary_part (A := blocks Ar Ai) (B := blocks Br Bi) 15)

end Noether.Generated

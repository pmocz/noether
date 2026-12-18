import Noether.Index
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Order.ConditionallyCompleteLattice.Finset
import Mathlib.Data.Real.Sign

/-!
# Tensors

`Tensor s = Idx s → ℝ`.  Real-valued, total, and a plain function type, so the
pointwise algebraic structure comes from the `Pi` instances and rewriting is
ordinary `funext` + `simp`.

Every operation here is **total**.  Where JAX would produce `inf` or `nan`
(division by zero, `sqrt` of a negative), Lean's `ℝ` produces a junk value
instead; Noether does not paper over the difference -- it emits the domain
condition as an explicit hypothesis on the generated theorem.  See
`noether/lean/theorem.py`.
-/

namespace Noether

/-- What a NaN literal in the program stands for. NaN is no real number, so this is an opaque
real: a theorem that mentions it holds for every value it could take. -/
opaque nan : ℝ

/-- A real tensor of shape `s`. An `abbrev`, so that `simp` sees a function when it matches a
lemma about `f i` against `t i`. -/
abbrev Tensor (s : Shape) : Type := Idx s → ℝ

namespace Tensor

variable {s : Shape}

-- `Tensor s` is reducible to `Idx s → ℝ`, so its pointwise algebra is Mathlib's `Pi` instances
-- and every `Pi` lemma applies. They are noncomputable, as `ℝ` is. (`Noether/Float/` models
-- rounding over these reals for the float theorems; it is not a computable mirror either.)

-- Stated over any index type, as `Pi.add_apply` is: a goal at a concrete shape carries the
-- unfolded type `Fin n × Unit → ℝ`, which does not unify with `Tensor ?s`.
@[simp] theorem add_apply {ι : Type} (a b : ι → ℝ) (i) : (a + b) i = a i + b i := rfl
@[simp] theorem sub_apply {ι : Type} (a b : ι → ℝ) (i) : (a - b) i = a i - b i := rfl
@[simp] theorem mul_apply {ι : Type} (a b : ι → ℝ) (i) : (a * b) i = a i * b i := rfl
@[simp] theorem div_apply {ι : Type} (a b : ι → ℝ) (i) : (a / b) i = a i / b i := rfl
@[simp] theorem neg_apply {ι : Type} (a : ι → ℝ) (i) : (-a) i = -(a i) := rfl
@[simp] theorem zero_apply {ι : Type} (i : ι) : (0 : ι → ℝ) i = 0 := rfl
@[simp] theorem smul_apply {ι : Type} (c : ℝ) (a : ι → ℝ) (i) : (c • a) i = c * a i := rfl

theorem ext_iff {a b : Tensor s} : a = b ↔ ∀ i, a i = b i := funext_iff

@[ext] theorem ext {a b : Tensor s} (h : ∀ i, a i = b i) : a = b := funext h

/-! ## Construction and mapping -/

/-- The constant tensor -- what a scalar broadcast lowers to. -/
@[implicit_reducible] def replicate (c : ℝ) : Tensor s := fun _ => c

/-- Pointwise application of a real function. -/
@[implicit_reducible] def map (f : ℝ → ℝ) (t : Tensor s) : Tensor s := fun i => f (t i)

/-- Pointwise application of a binary real function. -/
@[implicit_reducible] def map₂ (f : ℝ → ℝ → ℝ) (a b : Tensor s) : Tensor s := fun i => f (a i) (b i)

/-- Cast of an integer-valued tensor; integers are modelled as reals throughout. -/
@[implicit_reducible] def ofInt (t : Tensor s) : Tensor s := t

@[simp] theorem replicate_apply (c : ℝ) (i : Idx s) : (replicate c : Tensor s) i = c := rfl
@[simp] theorem map_apply (f : ℝ → ℝ) (t : Tensor s) (i) : map f t i = f (t i) := rfl
@[simp] theorem map₂_apply (f : ℝ → ℝ → ℝ) (a b : Tensor s) (i) :
    map₂ f a b i = f (a i) (b i) := rfl
@[simp] theorem ofInt_apply (t : Tensor s) (i) : ofInt t i = t i := rfl

/-! ## Masks and selection -/

/-- A boolean mask over the index set. -/
@[implicit_reducible] def Mask (s : Shape) : Type := Idx s → Bool

/-- Pointwise comparison producing a mask. -/
@[implicit_reducible] def cmp₂ (r : ℝ → ℝ → Prop) [DecidableRel r] (a b : Tensor s) : Mask s :=
  fun i => decide (r (a i) (b i))

/-- Pointwise conjunction and disjunction of masks. -/
@[implicit_reducible] def mand (a b : Mask s) : Mask s := fun i => a i && b i
@[implicit_reducible] def mor (a b : Mask s) : Mask s := fun i => a i || b i

/-- `jnp.isfinite` in the real model, where every value is finite. -/
@[implicit_reducible] def allTrue (_t : Tensor s) : Mask s := fun _ => true

/-- A scalar Bool broadcast to a mask: what `isclose` of two constants becomes under `where`. -/
@[implicit_reducible] def replicateMask (b : Bool) : Mask s := fun _ => b

@[simp] theorem replicateMask_apply (b : Bool) (i : Idx s) : (replicateMask b : Mask s) i = b := rfl
@[simp] theorem mand_apply (a b : Mask s) (i) : mand a b i = (a i && b i) := rfl
@[simp] theorem mor_apply (a b : Mask s) (i) : mor a b i = (a i || b i) := rfl
@[simp] theorem allTrue_apply (t : Tensor s) (i) : allTrue t i = true := rfl
@[simp] theorem cmp₂_apply (r : ℝ → ℝ → Prop) [DecidableRel r] (a b : Tensor s) (i) :
    cmp₂ r a b i = decide (r (a i) (b i)) := rfl

/-- `select m a b` takes from `a` where the mask holds, from `b` otherwise. -/
@[implicit_reducible] def select (m : Mask s) (a b : Tensor s) : Tensor s := fun i => if m i then a i else b i

@[simp] theorem select_apply (m : Mask s) (a b : Tensor s) (i) :
    select m a b i = if m i then a i else b i := rfl

/-- A mask as a tensor of ones and zeros, what `jnp.astype(float)` of a comparison gives. -/
@[implicit_reducible] def ofMask (m : Mask s) : Tensor s := fun i => if m i then 1 else 0

@[simp] theorem ofMask_apply (m : Mask s) (i) : ofMask m i = if m i then 1 else 0 := rfl

/-! ## Reductions -/

/-- Sum over every index. -/
def sum (t : Tensor s) : ℝ := ∑ i, t i

/-- Sum over the leading axis: reduces `(n :: s)` to `s`. -/
@[implicit_reducible] def sum0 {n : ℕ} {s : Shape} (t : Tensor (n :: s)) : Tensor s :=
  fun i => ∑ k : Fin n, t (k, i)

@[simp] theorem sum0_apply {n : ℕ} {s : Shape} (t : Tensor (n :: s)) (i : Idx s) :
    t.sum0 i = ∑ k : Fin n, t (k, i) := rfl

/-- Product over every index. -/
def prod (t : Tensor s) : ℝ := ∏ i, t i

/-- Arithmetic mean.  Kept primitive so that `n ≠ 0` does not leak into every
theorem as a division side condition; for an empty shape this is `0`. -/
noncomputable def mean (t : Tensor s) : ℝ := sum t / (Fintype.card (Idx s) : ℝ)

/-- Maximum over every index (`0` when the index set is empty). -/
noncomputable def maximum (t : Tensor s) : ℝ := ⨆ i, t i

/-- Minimum over every index (`0` when the index set is empty). -/
noncomputable def minimum (t : Tensor s) : ℝ := ⨅ i, t i

/-! ## Rank-1 structure -/

/-- Cyclic shift of a rank-1 tensor, as `jnp.roll`: `(roll t k) i = t (i - k)`.

Defined by composition with the permutation `rollPerm`, which is exactly what
makes `sum_roll` a one-liner. -/
@[implicit_reducible] def roll {n : ℕ} (t : Tensor [n]) (k : ℤ) : Tensor [n] :=
  fun i => t (rollPerm n k i.1, i.2)

/-! ## Shifts along an axis of a grid

`jnp.roll(t, k, axis=0)` and `jnp.roll(t, k, axis=1)` on a tensor of rank two or more. Rank 1
keeps `roll`, so the theorems already proved about it stay as they are. -/

/-- Cyclic shift along the leading axis: `(roll0 t k) (i, r) = t (i - k, r)`. -/
@[implicit_reducible] def roll0 {n : ℕ} {s : Shape} (t : Tensor (n :: s)) (k : ℤ) :
    Tensor (n :: s) :=
  fun i => t (rollPerm n k i.1, i.2)

/-- Cyclic shift along the second axis: `(roll1 t k) (i, j, r) = t (i, j - k, r)`. -/
@[implicit_reducible] def roll1 {n m : ℕ} {s : Shape} (t : Tensor (n :: m :: s)) (k : ℤ) :
    Tensor (n :: m :: s) :=
  fun i => t (i.1, rollPerm m k i.2.1, i.2.2)

/-- Cyclic shift along the third axis: `(roll2 t k) (i, j, l, r) = t (i, j, l - k, r)`. -/
@[implicit_reducible] def roll2 {n m p : ℕ} {s : Shape} (t : Tensor (n :: m :: p :: s)) (k : ℤ) :
    Tensor (n :: m :: p :: s) :=
  fun i => t (i.1, i.2.1, rollPerm p k i.2.2.1, i.2.2.2)

/-- Cyclic shift along the fourth axis: `(roll3 t k) (i, j, l, q, r) = t (i, j, l, q - k, r)`. -/
@[implicit_reducible] def roll3 {n m p q : ℕ} {s : Shape}
    (t : Tensor (n :: m :: p :: q :: s)) (k : ℤ) :
    Tensor (n :: m :: p :: q :: s) :=
  fun i => t (i.1, i.2.1, i.2.2.1, rollPerm q k i.2.2.2.1, i.2.2.2.2)

/-! ## Reflection -/

/-- Reversal of a vector, as `jnp.flip`: `(rev t) i = t (n - 1 - i)`. -/
@[implicit_reducible] def rev {n : ℕ} (t : Tensor [n]) : Tensor [n] :=
  fun i => t (revPerm n i.1, i.2)

/-- Reversal along the leading axis, as `jnp.flip(t, axis=0)`. -/
@[implicit_reducible] def rev0 {n : ℕ} {s : Shape} (t : Tensor (n :: s)) : Tensor (n :: s) :=
  fun i => t (revPerm n i.1, i.2)

/-- First difference, `(diff t) i = t (i+1) - t i`. -/
def diff {n : ℕ} (t : Tensor [n + 1]) : Tensor [n] :=
  fun i => t (i.1.succ, i.2) - t (i.1.castSucc, i.2)

/-- Prefix slice starting at `start`. -/
def slice {n : ℕ} (t : Tensor [n]) (start : ℕ) {m : ℕ} (h : start + m ≤ n := by omega) :
    Tensor [m] :=
  fun i => t (⟨start + i.1, by omega⟩, i.2)

/-- Slice along the leading axis of a multi-dimensional tensor. -/
def slice0 {n : ℕ} {s : Shape} (t : Tensor (n :: s)) (start : ℕ) {m : ℕ}
    (h : start + m ≤ n := by omega) : Tensor (m :: s) :=
  fun i => t (⟨start + i.1, by omega⟩, i.2)

/-- Slice along the second axis of a multi-dimensional tensor. -/
def slice1 {n m : ℕ} {s : Shape} (t : Tensor (n :: m :: s)) (start : ℕ) {p : ℕ}
    (h : start + p ≤ m := by omega) : Tensor (n :: p :: s) :=
  fun i => t (i.1, ⟨start + i.2.1, by omega⟩, i.2.2)

/-- Face `k` along the second axis of a multi-dimensional tensor. -/
@[implicit_reducible] def face1 {n m : ℕ} {s : Shape} (t : Tensor (n :: m :: s)) (k : Fin m) :
    Tensor (n :: s) :=
  fun i => t (i.1, k, i.2)

/-- One entry of a vector, `t[k]`. -/
def get {n : ℕ} (t : Tensor [n]) (k : ℕ) (h : k < n := by omega) : ℝ :=
  t (⟨k, h⟩, ())

/-- Last entry of a non-empty vector, `t[-1]`. -/
def last {n : ℕ} (t : Tensor [n + 1]) : ℝ :=
  t (Fin.last n, ())

/-- Concatenation of two vectors, `jnp.concatenate([a, b])`: `a`'s entries, then `b`'s. -/
def append {n m : ℕ} (a : Tensor [n]) (b : Tensor [m]) : Tensor [n + m] :=
  fun i =>
    if h : i.1.val < n then a (⟨i.1.val, h⟩, ())
    else b (⟨i.1.val - n, by have := i.1.isLt; omega⟩, ())

@[inherit_doc] infixl:65 " ++ᵗ " => append

/-! ## Rows

What `lax.scan` feeds each step: the slice of its `xs` along the leading axis. -/

/-- Row `k` of a tensor, along its leading axis. -/
@[implicit_reducible] def row {m : ℕ} {s : Shape} (t : Tensor (m :: s)) (k : Fin m) : Tensor s := fun i => t (k, i)

/-- Element `k` of a rank-1 tensor, as a real: a scan step's input when `xs` is a vector. -/
@[implicit_reducible] def elem {m : ℕ} (t : Tensor [m]) (k : Fin m) : ℝ := t (k, ())

@[simp] theorem row_apply {m : ℕ} {s : Shape} (t : Tensor (m :: s)) (k : Fin m) (i : Idx s) :
    row t k i = t (k, i) := rfl

@[simp] theorem elem_def {m : ℕ} (t : Tensor [m]) (k : Fin m) : elem t k = t (k, ()) := rfl

/-! ## Broadcasting a vector

`b[None, :]` against an `[m, n]` matrix, as in `k + b`: every row is `b`. And `b[:, None]`:
every column is `b`. -/

@[implicit_reducible] def rows {m n : ℕ} (v : Tensor [n]) : Tensor [m, n] := fun i => v (i.2.1, ())

@[implicit_reducible] def cols {m n : ℕ} (v : Tensor [m]) : Tensor [m, n] := fun i => v (i.1, ())

@[simp] theorem rows_apply {m n : ℕ} (v : Tensor [n]) (i : Idx [m, n]) :
    (rows v : Tensor [m, n]) i = v (i.2.1, ()) := rfl

@[simp] theorem cols_apply {m n : ℕ} (v : Tensor [m]) (i : Idx [m, n]) :
    (cols v : Tensor [m, n]) i = v (i.1, ()) := rfl

/-! ## Contractions -/

def dot {n : ℕ} (a b : Tensor [n]) : ℝ := ∑ i : Fin n, a (i, ()) * b (i, ())

def matvec {m n : ℕ} (a : Tensor [m, n]) (v : Tensor [n]) : Tensor [m] :=
  fun i => ∑ j : Fin n, a (i.1, j, ()) * v (j, ())

def matmul {m k n : ℕ} (a : Tensor [m, k]) (b : Tensor [k, n]) : Tensor [m, n] :=
  fun i => ∑ j : Fin k, a (i.1, j, ()) * b (j, i.2.1, ())

@[implicit_reducible] def transpose {m n : ℕ} (a : Tensor [m, n]) : Tensor [n, m] :=
  fun i => a (i.2.1, i.1, ())

end Tensor
end Noether

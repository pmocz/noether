import Noether.Tensor
import Noether.Lemmas.Sum
import Noether.Tactic.Attr

/-!
# Axis-Polymorphic Lifting and Broadcasting

Instead of duplicating structural operations and lemmas per rank and axis, every axis-indexed
operation factors through a single bijection:

  `Idx.splitAxis s a : Idx s ≃ Fin (s.get a) × Idx (Shape.removeAxis s a)`

From that one equivalence, we obtain:
* `Tensor.onAxis a f`: lift any rank-1 operator `f` to act along axis `a` of any rank-`d` tensor,
  with a single conservation theorem `sum_onAxis`;
* `Tensor.rollAxis a k`: cyclic shift along any axis `a` of any rank, with `sum_rollAxis` as a
  one-line corollary of `sum_onAxis`;
* `Tensor.sumAxis a`: reduce along any axis `a`, with `sum_sumAxis : (t.sumAxis a).sum = t.sum`;
* `Tensor.broadcastAxis a m`: insert a broadcast axis of length `m` at position `a` (the building
  block of general `lax.broadcast_in_dim`), with `sum_broadcastAxis`;
* `Tensor.vmap0` / `Tensor.vmap0₂`: functorial batching along the leading axis (unlocking batched
  `dot_general` / `matmul` / `matvec` / `dot`).
-/

namespace Noether

/-! ## Shape axis manipulation -/

/-- Remove axis `a` from a shape. Reducible, so that Lean reads `Tensor (removeAxis [m, n] 1)` as
`Tensor [m]` where it looks for the arithmetic of a `sumAxis` with another tensor. -/
@[reducible] def Shape.removeAxis : (s : Shape) → Fin s.length → Shape
  | _ :: s, ⟨0, _⟩ => s
  | n :: s, ⟨a + 1, h⟩ => n :: Shape.removeAxis s ⟨a, Nat.lt_of_succ_lt_succ h⟩

/-- Insert a new axis of length `m` at position `a` (clamped at the end if `a ≥ s.length`). -/
@[reducible] def Shape.insertAxis : Shape → ℕ → ℕ → Shape
  | [], 0, m => [m]
  | n :: s, 0, m => m :: n :: s
  | [], _ + 1, m => [m]
  | n :: s, a + 1, m => n :: Shape.insertAxis s a m

/-- Split an index `Idx s` into `(coordinate along axis a, remaining coordinates)`. -/
def Idx.splitAxis : (s : Shape) → (a : Fin s.length) →
    Idx s ≃ Fin (s.get a) × Idx (Shape.removeAxis s a)
  | _ :: _, ⟨0, _⟩ => Equiv.refl _
  | n :: s, ⟨a + 1, h⟩ =>
    let e := Idx.splitAxis s ⟨a, Nat.lt_of_succ_lt_succ h⟩
    { toFun := fun (i, r) =>
        let (k, r') := e r
        (k, (i, r'))
      invFun := fun (k, (i, r')) => (i, e.symm (k, r'))
      left_inv := fun (i, r) => by
        show (i, e.symm (e r)) = (i, r)
        simp
      right_inv := fun (k, (i, r')) => by
        show (let (k', r'') := e (e.symm (k, r')); (k', (i, r''))) = (k, (i, r'))
        simp }

/-- Project an index of `Shape.insertAxis s a m` down to `Idx s` by dropping the inserted axis. -/
def Idx.dropInserted : (s : Shape) → (a : ℕ) → (m : ℕ) →
    Idx (Shape.insertAxis s a m) → Idx s
  | [], 0, _, _ => ()
  | _ :: _, 0, _, (_, r) => r
  | [], _ + 1, _, _ => ()
  | _ :: s, a + 1, m, (i, r) => (i, Idx.dropInserted s a m r)

/-- Equivalence splitting out the inserted axis of length `m` at position `a`. -/
def Idx.splitInserted : (s : Shape) → (a : ℕ) → (m : ℕ) →
    Idx (Shape.insertAxis s a m) ≃ Fin m × Idx s
  | [], 0, _ => Equiv.refl _
  | _ :: _, 0, _ => Equiv.refl _
  | [], _ + 1, _ => Equiv.refl _
  | n :: s, a + 1, m =>
    let e := Idx.splitInserted s a m
    { toFun := fun (i, r) =>
        let (k, r') := e r
        (k, (i, r'))
      invFun := fun (k, (i, r')) => (i, e.symm (k, r'))
      left_inv := fun (i, r) => by
        show (i, e.symm (e r)) = (i, r)
        simp
      right_inv := fun (k, (i, r')) => by
        show (let (k', r'') := e (e.symm (k, r')); (k', (i, r''))) = (k, (i, r'))
        simp }

theorem Idx.dropInserted_eq_snd : (s : Shape) → (a : ℕ) → (m : ℕ) →
    (i : Idx (Shape.insertAxis s a m)) →
    Idx.dropInserted s a m i = (Idx.splitInserted s a m i).2
  | [], 0, _, (_, ()) => rfl
  | _ :: _, 0, _, (_, _) => rfl
  | [], _ + 1, _, (_, ()) => rfl
  | _ :: s, a + 1, m, (i, r) => by
    simp only [Idx.dropInserted, Idx.splitInserted, Equiv.coe_fn_mk]
    exact congrArg (Prod.mk i) (Idx.dropInserted_eq_snd s a m r)

namespace Tensor

/-! ## Axis-polymorphic lifting (`onAxis`, `rollAxis`, `sumAxis`) -/

/-- Lift any rank-1 tensor operator `f` to act along axis `a` of an arbitrary-rank tensor `t`. -/
@[implicit_reducible] def onAxis {s : Shape} (a : Fin s.length)
    (f : Tensor [s.get a] → Tensor [s.get a]) (t : Tensor s) : Tensor s :=
  fun i =>
    let p := Idx.splitAxis s a i
    f (fun j => t ((Idx.splitAxis s a).symm (j.1, p.2))) (p.1, ())

/-- **Universal axis-lifting conservation.** Any rank-1 operator that preserves `sum` preserves
`sum` when lifted along *any* axis of *any* shape. -/
theorem sum_onAxis {s : Shape} (a : Fin s.length)
    {f : Tensor [s.get a] → Tensor [s.get a]}
    (hf : ∀ v : Tensor [s.get a], (f v).sum = v.sum)
    (t : Tensor s) : (t.onAxis a f).sum = t.sum := by
  unfold sum
  rw [← Equiv.sum_comp (Idx.splitAxis s a).symm]
  rw [← Equiv.sum_comp (Idx.splitAxis s a).symm (g := t)]
  rw [Fintype.sum_prod_type, Fintype.sum_prod_type, Finset.sum_comm]
  rw [Finset.sum_comm (f := fun k r => t ((Idx.splitAxis s a).symm (k, r)))]
  refine Finset.sum_congr rfl fun r _ => ?_
  have h1 := hf (fun j : Idx [s.get a] => t ((Idx.splitAxis s a).symm (j.1, r)))
  rw [sum_vec, sum_vec] at h1
  simpa [onAxis] using h1

/-- Cyclic shift along *any* axis `a` of *any* shape `s`. -/
@[implicit_reducible] def rollAxis {s : Shape} (a : Fin s.length) (t : Tensor s) (k : ℤ) :
    Tensor s :=
  t.onAxis a (fun v => v.roll k)

/-- Universal telescoping lemma for cyclic shifts along any axis of any rank. -/
@[noether_simp] theorem sum_rollAxis {s : Shape} (a : Fin s.length) (t : Tensor s) (k : ℤ) :
    (t.rollAxis a k).sum = t.sum :=
  sum_onAxis a (fun v => sum_roll v k) t

/-- Sum along *any* axis `a` of *any* shape `s`. -/
@[implicit_reducible] def sumAxis {s : Shape} (a : Fin s.length) (t : Tensor s) :
    Tensor (Shape.removeAxis s a) :=
  fun r => ∑ k : Fin (s.get a), t ((Idx.splitAxis s a).symm (k, r))

/-- Summing the remaining axes after summing along any axis `a` gives the total sum. -/
@[noether_simp] theorem sum_sumAxis {s : Shape} (a : Fin s.length) (t : Tensor s) :
    (t.sumAxis a).sum = t.sum := by
  unfold sum sumAxis
  rw [← Equiv.sum_comp (Idx.splitAxis s a).symm (g := t)]
  rw [Fintype.sum_prod_type, Finset.sum_comm]

@[noether_simp] theorem sumAxis_add {s : Shape} (a : Fin s.length) (x y : Tensor s) :
    (x + y).sumAxis a = x.sumAxis a + y.sumAxis a := by
  ext r; simp [sumAxis, Finset.sum_add_distrib]

@[noether_simp] theorem sumAxis_sub {s : Shape} (a : Fin s.length) (x y : Tensor s) :
    (x - y).sumAxis a = x.sumAxis a - y.sumAxis a := by
  ext r; simp [sumAxis, Finset.sum_sub_distrib]

@[noether_simp] theorem sumAxis_neg {s : Shape} (a : Fin s.length) (x : Tensor s) :
    (-x).sumAxis a = -x.sumAxis a := by
  ext r; simp [sumAxis]

@[noether_simp] theorem sumAxis_map_neg {s : Shape} (a : Fin s.length) (x : Tensor s) :
    (map (fun z => -z) x).sumAxis a = -x.sumAxis a := by
  ext r; simp [sumAxis, map]

@[noether_simp] theorem sumAxis_replicate_mul {s : Shape} (a : Fin s.length) (c : ℝ) (x : Tensor s) :
    (replicate c * x).sumAxis a = replicate c * x.sumAxis a := by
  ext r; simp [sumAxis, Finset.mul_sum]

/-! ## Reshapes are linear

`unflatten` and `flatten` only move entries, so sums and scalings pass through them: what a
multigrid restriction `u.reshape(n, 2).mean(axis=1)` needs to be linear. -/

@[noether_simp] theorem unflatten_add {m a b : ℕ} (x y : Tensor [m]) (h : a * b = m) :
    (x + y).unflatten h = x.unflatten h + y.unflatten h := rfl

@[noether_simp] theorem unflatten_sub {m a b : ℕ} (x y : Tensor [m]) (h : a * b = m) :
    (x - y).unflatten h = x.unflatten h - y.unflatten h := rfl

@[noether_simp] theorem unflatten_replicate_mul {m a b : ℕ} (c : ℝ) (x : Tensor [m]) (h : a * b = m) :
    (replicate c * x).unflatten h = replicate c * x.unflatten h := rfl

@[noether_simp] theorem flatten_add {m a b : ℕ} (x y : Tensor [a, b]) (h : a * b = m) :
    (x + y).flatten h = x.flatten h + y.flatten h := rfl

@[noether_simp] theorem flatten_sub {m a b : ℕ} (x y : Tensor [a, b]) (h : a * b = m) :
    (x - y).flatten h = x.flatten h - y.flatten h := rfl

@[noether_simp] theorem flatten_replicate_mul {m a b : ℕ} (c : ℝ) (x : Tensor [a, b]) (h : a * b = m) :
    (replicate c * x).flatten h = replicate c * x.flatten h := rfl

/-! ## General axis broadcasting (`broadcastAxis`) -/

/-- Broadcast `t : Tensor s` by inserting a new axis of length `m` at position `a`. -/
@[implicit_reducible] def broadcastAxis {s : Shape} (a : ℕ) (m : ℕ) (t : Tensor s) :
    Tensor (Shape.insertAxis s a m) :=
  fun i => t (Idx.dropInserted s a m i)

@[simp] theorem broadcastAxis_apply {s : Shape} (a m : ℕ) (t : Tensor s)
    (i : Idx (Shape.insertAxis s a m)) :
    t.broadcastAxis a m i = t (Idx.dropInserted s a m i) := rfl

@[noether_simp] theorem sum_broadcastAxis {s : Shape} (a m : ℕ) (t : Tensor s) :
    (t.broadcastAxis a m).sum = (m : ℝ) * t.sum := by
  unfold sum
  have h : (∑ i : Idx (Shape.insertAxis s a m), t.broadcastAxis a m i) =
      ∑ i : Idx (Shape.insertAxis s a m), t (Idx.splitInserted s a m i).2 := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [broadcastAxis_apply, Idx.dropInserted_eq_snd]
  rw [h, ← Equiv.sum_comp (Idx.splitInserted s a m).symm]
  simp [Fintype.sum_prod_type, Finset.sum_const, nsmul_eq_mul]

@[noether_simp] theorem broadcastAxis_add {s : Shape} (a m : ℕ) (x y : Tensor s) :
    (x + y).broadcastAxis a m = x.broadcastAxis a m + y.broadcastAxis a m := rfl

@[noether_simp] theorem broadcastAxis_sub {s : Shape} (a m : ℕ) (x y : Tensor s) :
    (x - y).broadcastAxis a m = x.broadcastAxis a m - y.broadcastAxis a m := rfl

@[noether_simp] theorem broadcastAxis_mul {s : Shape} (a m : ℕ) (x y : Tensor s) :
    (x * y).broadcastAxis a m = x.broadcastAxis a m * y.broadcastAxis a m := rfl

/-! ## Functorial batching (`vmap0`, `vmap0₂`) -/

/-- Map a tensor function `f` over the leading batch axis `b`. -/
@[implicit_reducible] def vmap0 {b : ℕ} {s₁ s₂ : Shape}
    (f : Tensor s₁ → Tensor s₂) (t : Tensor (b :: s₁)) : Tensor (b :: s₂) :=
  fun i => f (t.row i.1) i.2

/-- Map a binary tensor function `f` over a shared leading batch axis `b`. -/
@[implicit_reducible] def vmap0₂ {b : ℕ} {s₁ s₂ s₃ : Shape}
    (f : Tensor s₁ → Tensor s₂ → Tensor s₃)
    (x : Tensor (b :: s₁)) (y : Tensor (b :: s₂)) : Tensor (b :: s₃) :=
  fun i => f (x.row i.1) (y.row i.1) i.2

@[simp] theorem vmap0_apply {b : ℕ} {s₁ s₂ : Shape}
    (f : Tensor s₁ → Tensor s₂) (t : Tensor (b :: s₁)) (i : Fin b × Idx s₂) :
    vmap0 f t i = f (t.row i.1) i.2 := rfl

@[simp] theorem vmap0₂_apply {b : ℕ} {s₁ s₂ s₃ : Shape}
    (f : Tensor s₁ → Tensor s₂ → Tensor s₃)
    (x : Tensor (b :: s₁)) (y : Tensor (b :: s₂)) (i : Fin b × Idx s₃) :
    vmap0₂ f x y i = f (x.row i.1) (y.row i.1) i.2 := rfl

/-- Batching preserves conservation: if `f` conserves `sum`, `vmap0 f` conserves `sum`. -/
@[noether_simp] theorem sum_vmap0 {b : ℕ} {s : Shape}
    {f : Tensor s → Tensor s} (hf : ∀ v, (f v).sum = v.sum) (t : Tensor (b :: s)) :
    (vmap0 f t).sum = t.sum := by
  show (∑ p : Fin b × Idx s, f (t.row p.1) p.2) = ∑ p : Fin b × Idx s, t p
  rw [Fintype.sum_prod_type, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun k _ => ?_
  exact hf (t.row k)

/-- Batched matrix-matrix product along a leading batch axis. -/
@[implicit_reducible] def batchedMatmul {b m k n : ℕ}
    (x : Tensor [b, m, k]) (y : Tensor [b, k, n]) : Tensor [b, m, n] :=
  vmap0₂ matmul x y

/-- Batched matrix-vector product along a leading batch axis. -/
@[implicit_reducible] def batchedMatvec {b m n : ℕ}
    (x : Tensor [b, m, n]) (y : Tensor [b, n]) : Tensor [b, m] :=
  vmap0₂ matvec x y

@[noether_simp] theorem matvec_add {m n : ℕ}
    (A : Tensor [m, n]) (x y : Tensor [n]) :
    A.matvec (x + y) = A.matvec x + A.matvec y := by
  ext i
  simp only [matvec, add_apply]
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => by ring

@[noether_simp] theorem matvec_replicate_mul {m n : ℕ}
    (A : Tensor [m, n]) (c : ℝ) (x : Tensor [n]) :
    A.matvec (replicate c * x) = replicate c * A.matvec x := by
  ext i
  simp only [matvec, mul_apply, replicate_apply]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => by ring

@[noether_simp] theorem batchedMatvec_add {b m n : ℕ}
    (A : Tensor [b, m, n]) (x y : Tensor [b, n]) :
    A.batchedMatvec (x + y) = A.batchedMatvec x + A.batchedMatvec y := by
  ext i
  simp only [batchedMatvec, vmap0₂_apply, add_apply, matvec, row_apply]
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => by ring

@[noether_simp] theorem batchedMatvec_replicate_mul {b m n : ℕ}
    (A : Tensor [b, m, n]) (c : ℝ) (x : Tensor [b, n]) :
    A.batchedMatvec (replicate c * x) = replicate c * A.batchedMatvec x := by
  ext i
  simp only [batchedMatvec, vmap0₂_apply, mul_apply, replicate_apply, matvec, row_apply]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => by ring

/-- Batched inner product along a leading batch axis. -/
@[implicit_reducible] def batchedDot {b n : ℕ}
    (x : Tensor [b, n]) (y : Tensor [b, n]) : Tensor [b] :=
  fun i => dot (x.row i.1) (y.row i.1)

end Tensor
end Noether

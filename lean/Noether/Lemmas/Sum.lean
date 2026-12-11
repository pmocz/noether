import Noether.Tensor
import Noether.Tactic.Attr

/-!
# Reduction lemmas

The load-bearing one is `sum_roll`: the sum of a tensor is invariant under a
cyclic shift.  That single fact is the entire mathematical content of "the
fluxes telescope on a periodic grid", and it is why finite-volume conservation
comes out automatically.

Because `roll` is *defined* as composition with a permutation, `sum_roll` is
`Equiv.sum_comp` and nothing more.  All the modular arithmetic lives in
`rollPerm`.
-/

namespace Noether.Tensor

variable {s : Shape}

/-! ## Linearity of `sum` -/

@[noether_simp] theorem sum_add (a b : Tensor s) : (a + b).sum = a.sum + b.sum := by
  simp [sum, Finset.sum_add_distrib]

@[noether_simp] theorem sum_sub (a b : Tensor s) : (a - b).sum = a.sum - b.sum := by
  simp [sum, Finset.sum_sub_distrib]

@[noether_simp] theorem sum_neg (a : Tensor s) : (-a).sum = -a.sum := by
  simp [sum]

/-- A unary minus lowers to `map (fun x => -x)`, not to `Neg`. -/
@[noether_simp] theorem sum_map_neg (a : Tensor s) : (map (fun x => -x) a).sum = -a.sum := by
  simp [sum, map]

@[noether_simp] theorem sum_zero : (0 : Tensor s).sum = 0 := by
  simp [sum]

@[noether_simp] theorem sum_smul (c : ℝ) (t : Tensor s) : (c • t).sum = c * t.sum := by
  simp [sum, Finset.mul_sum]

/-- A broadcast scalar times a tensor.  This is the shape a jaxpr `mul` takes
after `replicate` is made explicit, so it fires constantly. -/
@[noether_simp] theorem sum_replicate_mul (c : ℝ) (t : Tensor s) :
    ((replicate c : Tensor s) * t).sum = c * t.sum := by
  simp [sum, Finset.mul_sum]

@[noether_simp] theorem sum_mul_replicate (c : ℝ) (t : Tensor s) :
    (t * (replicate c : Tensor s)).sum = t.sum * c := by
  simp [sum, Finset.sum_mul]

@[noether_simp] theorem sum_replicate (c : ℝ) :
    (replicate c : Tensor s).sum = (Fintype.card (Idx s) : ℝ) * c := by
  simp [sum, Finset.sum_const, nsmul_eq_mul]

/-! ## Cyclic shift -/

/-- `roll` is composition with a permutation of the index set. -/
theorem roll_eq_comp {n : ℕ} (t : Tensor [n]) (k : ℤ) :
    t.roll k = fun i => t (((rollPerm n k).prodCongr (Equiv.refl Unit)) i) := rfl

/-- **The telescoping lemma.**  A cyclic shift permutes the index set, and
`Finset.sum` over a `Fintype` does not care about permutations. -/
@[noether_simp] theorem sum_roll {n : ℕ} (t : Tensor [n]) (k : ℤ) :
    (t.roll k).sum = t.sum := by
  rw [roll_eq_comp]
  exact Equiv.sum_comp _ t

@[simp] theorem roll_zero {n : ℕ} (t : Tensor [n]) : t.roll 0 = t := by
  funext i
  simp [roll]

/-- Adjacent shifts merge.  Tagged `noether_equiv` because an equivariance goal
normalises to "rolls pushed to the leaves, then merged"; without this, the two
sides of `f (roll u) = roll (f u)` end up with `(u.roll 1).roll (-1)` on one side
and `(u.roll (-1)).roll 1` on the other, which are equal but not syntactically so. -/
@[noether_equiv] theorem roll_roll {n : ℕ} (t : Tensor [n]) (j k : ℤ) :
    (t.roll j).roll k = t.roll (k + j) := by
  funext i
  show t ((rollPerm n j) ((rollPerm n k) i.1), i.2) = t ((rollPerm n (k + j)) i.1, i.2)
  rw [← rollPerm_add n k j]
  rfl

/-! ## Shifts along an axis of a grid

The same telescoping, one axis at a time: a shift along either axis permutes the index set.
The `apply` lemmas are `noether_equiv`, so a pointwise goal reads every shifted value as the
tensor at a shifted index, and two shifts in either order meet at the same term. -/

@[noether_simp] theorem sum_roll0 {n : ℕ} {s : Shape} (t : Tensor (n :: s)) (k : ℤ) :
    (t.roll0 k).sum = t.sum :=
  Equiv.sum_comp ((rollPerm n k).prodCongr (Equiv.refl _)) t

@[noether_simp] theorem sum_roll1 {n m : ℕ} {s : Shape} (t : Tensor (n :: m :: s)) (k : ℤ) :
    (t.roll1 k).sum = t.sum :=
  Equiv.sum_comp ((Equiv.refl _).prodCongr ((rollPerm m k).prodCongr (Equiv.refl _))) t

@[noether_equiv] theorem roll0_apply {n : ℕ} {s : Shape} (t : Tensor (n :: s)) (k : ℤ)
    (i : Fin n × Idx s) : t.roll0 k i = t (rollPerm n k i.1, i.2) := rfl

@[noether_equiv] theorem roll1_apply {n m : ℕ} {s : Shape} (t : Tensor (n :: m :: s)) (k : ℤ)
    (i : Fin n × Fin m × Idx s) : t.roll1 k i = t (i.1, rollPerm m k i.2.1, i.2.2) := rfl

/-! ## `roll` commutes with the pointwise algebra

These are what make `Equivariant` provable: a translation-equivariant kernel is
one whose every step commutes with `roll`.

They are tagged `noether_equiv`, **not** `noether_simp`.  Pushing `roll` inward
is the right normal form for an equivariance goal and the wrong one for a
conservation goal: once `roll` sits under a `map`, `sum_roll` can no longer fire
and the telescoping argument is lost. -/

@[noether_equiv] theorem roll_add {n : ℕ} (a b : Tensor [n]) (k : ℤ) :
    (a + b).roll k = a.roll k + b.roll k := rfl

@[noether_equiv] theorem roll_sub {n : ℕ} (a b : Tensor [n]) (k : ℤ) :
    (a - b).roll k = a.roll k - b.roll k := rfl

@[noether_equiv] theorem roll_mul {n : ℕ} (a b : Tensor [n]) (k : ℤ) :
    (a * b).roll k = a.roll k * b.roll k := rfl

@[noether_equiv] theorem roll_map {n : ℕ} (f : ℝ → ℝ) (t : Tensor [n]) (k : ℤ) :
    (map f t).roll k = map f (t.roll k) := rfl

@[noether_equiv] theorem roll_replicate {n : ℕ} (c : ℝ) (k : ℤ) :
    (replicate c : Tensor [n]).roll k = replicate c := rfl

/-- Summing after a shift-and-map is the same as mapping then summing: the
bridge lemma that keeps conservation provable even when a `roll` has already
been pushed under a `map`. -/
@[noether_simp] theorem sum_map_roll {n : ℕ} (f : ℝ → ℝ) (t : Tensor [n]) (k : ℤ) :
    (map f (t.roll k)).sum = (map f t).sum := by
  rw [← roll_map, sum_roll]

/-! ## Bounds -/

theorem le_maximum {s : Shape} (t : Tensor s) (i : Idx s) : t i ≤ t.maximum :=
  Finite.le_ciSup t i

theorem minimum_le {s : Shape} (t : Tensor s) (i : Idx s) : t.minimum ≤ t i :=
  Finite.ciInf_le t i

/-! ## Nonnegativity -/

theorem sum_nonneg {s : Shape} {t : Tensor s} (h : ∀ i, 0 ≤ t i) : 0 ≤ t.sum :=
  Finset.sum_nonneg fun i _ => h i

end Noether.Tensor

attribute [noether_simp] Noether.Tensor.row_apply Noether.Tensor.elem_def

/-! ## Concatenation -/

namespace Noether.Tensor

@[noether_simp] theorem card_idx_vec (n : ℕ) : Fintype.card (Idx [n]) = n := by
  show Fintype.card (Fin n × Unit) = n
  simp

theorem sum_vec {n : ℕ} (t : Tensor [n]) : t.sum = ∑ k : Fin n, t (k, ()) := by
  unfold sum
  exact Fintype.sum_equiv (Equiv.prodPUnit (Fin n) : Idx [n] ≃ Fin n) _ _
    fun i => by rcases i with ⟨k, ⟨⟩⟩; rfl

@[noether_simp] theorem sum_append {n m : ℕ} (a : Tensor [n]) (b : Tensor [m]) :
    (a ++ᵗ b).sum = a.sum + b.sum := by
  rw [sum_vec, sum_vec, sum_vec, Fin.sum_univ_add]
  congr 1
  · exact Finset.sum_congr rfl fun k _ => by simp [append]
  · exact Finset.sum_congr rfl fun k _ => by simp [append]

@[noether_simp] theorem map_append (f : ℝ → ℝ) {n m : ℕ} (a : Tensor [n]) (b : Tensor [m]) :
    map f (a ++ᵗ b) = map f a ++ᵗ map f b := by
  ext i; simp only [map_apply, append]; split_ifs <;> rfl

@[noether_simp] theorem append_sub_replicate {n m : ℕ} (a : Tensor [n]) (b : Tensor [m]) (c : ℝ) :
    a ++ᵗ b - replicate c = (a - replicate c) ++ᵗ (b - replicate c) := by
  ext i; simp only [sub_apply, replicate_apply, append]; split_ifs <;> rfl

end Noether.Tensor

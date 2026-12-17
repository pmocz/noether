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

@[noether_simp] theorem sum_div_replicate (t : Tensor s) (c : ℝ) :
    (t / (replicate c : Tensor s)).sum = t.sum / c := by
  simp [sum, div_eq_mul_inv, Finset.sum_mul]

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

@[noether_simp] theorem sum_roll2 {n m p : ℕ} {s : Shape} (t : Tensor (n :: m :: p :: s)) (k : ℤ) :
    (t.roll2 k).sum = t.sum :=
  Equiv.sum_comp
    ((Equiv.refl _).prodCongr
      ((Equiv.refl _).prodCongr ((rollPerm p k).prodCongr (Equiv.refl _))))
    t

@[noether_simp] theorem sum_roll3 {n m p q : ℕ} {s : Shape}
    (t : Tensor (n :: m :: p :: q :: s)) (k : ℤ) :
    (t.roll3 k).sum = t.sum :=
  Equiv.sum_comp
    ((Equiv.refl _).prodCongr
      ((Equiv.refl _).prodCongr
        ((Equiv.refl _).prodCongr ((rollPerm q k).prodCongr (Equiv.refl _)))))
    t

@[noether_equiv] theorem roll0_apply {n : ℕ} {s : Shape} (t : Tensor (n :: s)) (k : ℤ)
    (i : Fin n × Idx s) : t.roll0 k i = t (rollPerm n k i.1, i.2) := rfl

@[noether_equiv] theorem roll1_apply {n m : ℕ} {s : Shape} (t : Tensor (n :: m :: s)) (k : ℤ)
    (i : Fin n × Fin m × Idx s) : t.roll1 k i = t (i.1, rollPerm m k i.2.1, i.2.2) := rfl

@[noether_equiv] theorem roll2_apply {n m p : ℕ} {s : Shape} (t : Tensor (n :: m :: p :: s))
    (k : ℤ) (i : Fin n × Fin m × Fin p × Idx s) :
    t.roll2 k i = t (i.1, i.2.1, rollPerm p k i.2.2.1, i.2.2.2) := rfl

@[noether_equiv] theorem roll3_apply {n m p q : ℕ} {s : Shape}
    (t : Tensor (n :: m :: p :: q :: s)) (k : ℤ) (i : Fin n × Fin m × Fin p × Fin q × Idx s) :
    t.roll3 k i = t (i.1, i.2.1, i.2.2.1, rollPerm q k i.2.2.2.1, i.2.2.2.2) := rfl

/-! ## Leading-axis sum (`sum0`) -/

/-- Summing the remaining axes after summing the leading axis gives the total sum.
This is what makes multigroup radiation-gas energy conservation telescope automatically. -/
@[noether_simp] theorem sum_sum0 {n : ℕ} {s : Shape} (t : Tensor (n :: s)) :
    (t.sum0).sum = t.sum := by
  show (∑ i : Idx s, ∑ k : Fin n, t (k, i)) = ∑ p : Fin n × Idx s, t p
  rw [Finset.sum_comm, ← Fintype.sum_prod_type']

@[noether_simp] theorem sum0_add {n : ℕ} {s : Shape} (a b : Tensor (n :: s)) :
    (a + b).sum0 = a.sum0 + b.sum0 := by
  ext i; simp [sum0, Finset.sum_add_distrib]

@[noether_simp] theorem sum0_sub {n : ℕ} {s : Shape} (a b : Tensor (n :: s)) :
    (a - b).sum0 = a.sum0 - b.sum0 := by
  ext i; simp [sum0, Finset.sum_sub_distrib]

@[noether_simp] theorem sum0_neg {n : ℕ} {s : Shape} (a : Tensor (n :: s)) :
    (-a).sum0 = -a.sum0 := by
  ext i; simp [sum0]

@[noether_simp] theorem sum0_map_neg {n : ℕ} {s : Shape} (a : Tensor (n :: s)) :
    (map (fun x => -x) a).sum0 = -a.sum0 := by
  ext i; simp [sum0, map]

@[noether_simp] theorem sum0_replicate_mul {n : ℕ} {s : Shape} (c : ℝ) (t : Tensor (n :: s)) :
    ((replicate c : Tensor (n :: s)) * t).sum0 = replicate c * t.sum0 := by
  ext i; simp [sum0, Finset.mul_sum]

@[noether_simp] theorem sum0_mul_replicate {n : ℕ} {s : Shape} (c : ℝ) (t : Tensor (n :: s)) :
    (t * (replicate c : Tensor (n :: s))).sum0 = t.sum0 * replicate c := by
  ext i; simp [sum0, Finset.sum_mul]

/-! ## Finite-volume boundary telescoping (`slice`, `slice0`, `slice1`)

On a non-periodic mesh with `n + 1` faces, the sum of cell flux differences `F[1:] - F[:-1]`
telescopes to the difference of the two boundary faces `F[n] - F[0]`. -/

private theorem fin_sum_sub_succ {n : ℕ} (f : Fin (n + 1) → ℝ) :
    (∑ i : Fin n, (f i.succ - f i.castSucc)) = f (Fin.last n) - f 0 := by
  induction n with
  | zero => simp
  | succ m ih =>
    rw [Fin.sum_univ_castSucc]
    have h := ih (fun i => f i.castSucc)
    simp only [Fin.castSucc_succ, Fin.castSucc_zero] at h
    rw [h, Fin.succ_last]
    ring

@[noether_simp] theorem get_zero {n : ℕ} (t : Tensor [n + 1]) :
    t.get 0 = t (0, ()) := rfl

@[noether_simp] theorem last_def {n : ℕ} (t : Tensor [n + 1]) :
    t.last = t (Fin.last n, ()) := rfl

@[noether_simp] theorem sum_slice_diff {n : ℕ} (F : Tensor [n + 1]) :
    (Tensor.slice F 1 (m := n)).sum - (Tensor.slice F 0 (m := n)).sum =
      F (Fin.last n, ()) - F (0, ()) := by
  rw [← sum_sub]
  show (∑ p : Fin n × Unit, (Tensor.slice F 1 (m := n) - Tensor.slice F 0 (m := n)) p) = _
  rw [Fintype.sum_prod_type]
  simp only [Fintype.sum_unique]
  have heq : (∑ k : Fin n, (Tensor.slice F 1 (m := n) - Tensor.slice F 0 (m := n)) (k, ())) =
      ∑ k : Fin n, (F (k.succ, ()) - F (k.castSucc, ())) := by
    refine Finset.sum_congr rfl fun k _ => ?_
    simp only [sub_apply, slice]
    have h1 : (⟨1 + k.1, by omega⟩ : Fin (n + 1)) = k.succ := Fin.ext (by simp [Fin.succ]; omega)
    have h0 : (⟨0 + k.1, by omega⟩ : Fin (n + 1)) = k.castSucc := Fin.ext (by simp)
    rw [h1, h0]
  rw [heq]
  exact fin_sum_sub_succ (fun k => F (k, ()))

@[noether_simp] theorem sum_slice0_diff {n : ℕ} {s : Shape} (F : Tensor ((n + 1) :: s)) :
    (Tensor.slice0 F 1 (m := n)).sum - (Tensor.slice0 F 0 (m := n)).sum =
      (F.row (Fin.last n)).sum - (F.row 0).sum := by
  rw [← sum_sub]
  show (∑ p : Fin n × Idx s, (Tensor.slice0 F 1 (m := n) - Tensor.slice0 F 0 (m := n)) p) =
    (∑ r : Idx s, F (Fin.last n, r)) - ∑ r : Idx s, F (0, r)
  rw [Fintype.sum_prod_type, Finset.sum_comm, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun r _ => ?_
  have heq : (∑ k : Fin n, (Tensor.slice0 F 1 (m := n) - Tensor.slice0 F 0 (m := n)) (k, r)) =
      ∑ k : Fin n, (F (k.succ, r) - F (k.castSucc, r)) := by
    refine Finset.sum_congr rfl fun k _ => ?_
    simp only [sub_apply, slice0]
    have h1 : (⟨1 + k.1, by omega⟩ : Fin (n + 1)) = k.succ := Fin.ext (by simp [Fin.succ]; omega)
    have h0 : (⟨0 + k.1, by omega⟩ : Fin (n + 1)) = k.castSucc := Fin.ext (by simp)
    rw [h1, h0]
  rw [heq]
  exact fin_sum_sub_succ (fun k => F (k, r))

@[noether_simp] theorem sum_slice1_diff {n m : ℕ} {s : Shape} (F : Tensor (n :: (m + 1) :: s)) :
    (Tensor.slice1 F 1 (p := m)).sum - (Tensor.slice1 F 0 (p := m)).sum =
      (F.face1 (Fin.last m)).sum - (F.face1 0).sum := by
  rw [← sum_sub]
  show (∑ p : Fin n × Fin m × Idx s,
      (Tensor.slice1 F 1 (p := m) - Tensor.slice1 F 0 (p := m)) p) =
    (∑ q : Fin n × Idx s, F (q.1, Fin.last m, q.2)) - ∑ q : Fin n × Idx s, F (q.1, 0, q.2)
  rw [Fintype.sum_prod_type, Fintype.sum_prod_type, Fintype.sum_prod_type,
      ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Fintype.sum_prod_type, Finset.sum_comm, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun r _ => ?_
  have heq : (∑ k : Fin m, (Tensor.slice1 F 1 (p := m) - Tensor.slice1 F 0 (p := m)) (i, k, r)) =
      ∑ k : Fin m, (F (i, k.succ, r) - F (i, k.castSucc, r)) := by
    refine Finset.sum_congr rfl fun k _ => ?_
    simp only [sub_apply, slice1]
    have h1 : (⟨1 + k.1, by omega⟩ : Fin (m + 1)) = k.succ := Fin.ext (by simp [Fin.succ]; omega)
    have h0 : (⟨0 + k.1, by omega⟩ : Fin (m + 1)) = k.castSucc := Fin.ext (by simp)
    rw [h1, h0]
  rw [heq]
  exact fin_sum_sub_succ (fun k => F (i, k, r))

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

import Noether.Lemmas.Positivity
import Noether.Lemmas.Activation
import Noether.Tactic.StepAttr

/-!
# Primitive specifications

What each primitive's result satisfies, given what its arguments satisfy, tagged
`@[noether_step]` for the `noether_step` tactic. A lemma's conclusion ends in the primitive it
specifies (its *subject*), and its premises are facts about the primitive's arguments: the
pointwise signs `Nonneg` and `Pos` for tensors, and `0 ≤ x`, `0 < x` and `b ≤ a` for reals.

`noether_step` walks a kernel's `let`s in order and, for each, applies every spec whose subject
matches it, so a new primitive needs one lemma here rather than a new case in a tactic. A user
can tag a lemma of their own the same way.

The tensor facts about `+`, `*`, `roll`, `min`, `max` and `pow` are the ones `noether_nonneg`
already decomposes by; they are tagged here rather than restated.
-/

namespace Noether.Tensor

variable {s : Shape} {n : ℕ}

theorem Pos.of_forall {t : Tensor s} (h : ∀ i, 0 < t i) : Pos t := by unfold Pos; exact h

theorem Nonneg.iff_forall {t : Tensor s} : Nonneg t ↔ ∀ i, 0 ≤ t i := by unfold Nonneg; rfl
theorem Pos.iff_forall {t : Tensor s} : Pos t ↔ ∀ i, 0 < t i := by unfold Pos; rfl

private theorem nonneg_iff {t : Tensor s} : Nonneg t ↔ ∀ i, 0 ≤ t i := Nonneg.iff_forall
private theorem pos_iff {t : Tensor s} : Pos t ↔ ∀ i, 0 < t i := Pos.iff_forall

/-! ## Tensors: the lemmas `noether_nonneg` and `noether_positive` already use -/

attribute [noether_step] Nonneg.add Nonneg.mul Nonneg.const Nonneg.replicate_mul Nonneg.smul
  Nonneg.roll Nonneg.rpow Nonneg.map₂_min Nonneg.map₂_max_left Nonneg.map₂_max_right
  Pos.add Pos.replicate_mul Pos.roll Pos.rpow Pos.const Pos.map₂_min Pos.map₂_max_left
  Pos.map₂_max_right

/-! ## Tensors: arithmetic -/

@[noether_step] theorem Pos.add_nonneg {a b : Tensor s} (ha : Pos a) (hb : Nonneg b) :
    Pos (a + b) := Pos.of_forall fun i => add_pos_of_pos_of_nonneg (ha.apply i) (hb.apply i)

@[noether_step] theorem Pos.nonneg_add {a b : Tensor s} (ha : Nonneg a) (hb : Pos b) :
    Pos (a + b) := Pos.of_forall fun i => add_pos_of_nonneg_of_pos (ha.apply i) (hb.apply i)

@[noether_step] theorem Pos.mul {a b : Tensor s} (ha : Pos a) (hb : Pos b) : Pos (a * b) :=
  Pos.of_forall fun i => mul_pos (ha.apply i) (hb.apply i)

@[noether_step] theorem Nonneg.div {a b : Tensor s} (ha : Nonneg a) (hb : Nonneg b) :
    Nonneg (a / b) := Nonneg.of_forall fun i => div_nonneg (ha.apply i) (hb.apply i)

@[noether_step] theorem Pos.div {a b : Tensor s} (ha : Pos a) (hb : Pos b) : Pos (a / b) :=
  Pos.of_forall fun i => div_pos (ha.apply i) (hb.apply i)

/-! ## Tensors: pointwise functions -/

@[noether_step] theorem Pos.map_exp (t : Tensor s) : Pos (map Real.exp t) :=
  Pos.of_forall fun i => Real.exp_pos (t i)

@[noether_step] theorem Pos.map_sigmoid (t : Tensor s) : Pos (map sigmoid t) :=
  Pos.of_forall fun i => sigmoid_pos (t i)

@[noether_step] theorem Nonneg.map_sqrt (t : Tensor s) : Nonneg (map Real.sqrt t) :=
  Nonneg.of_forall fun i => Real.sqrt_nonneg (t i)

@[noether_step] theorem Pos.map_sqrt {t : Tensor s} (ht : Pos t) : Pos (map Real.sqrt t) :=
  Pos.of_forall fun i => Real.sqrt_pos.mpr (ht.apply i)

@[noether_step] theorem Nonneg.map_abs (t : Tensor s) : Nonneg (map abs t) :=
  Nonneg.of_forall fun i => abs_nonneg (t i)

@[noether_step] theorem Nonneg.map_sq (t : Tensor s) : Nonneg (map (fun x => x ^ (2 : ℕ)) t) :=
  Nonneg.of_forall fun i => sq_nonneg (t i)

@[noether_step] theorem Nonneg.map_pow {t : Tensor s} {k : ℕ} (ht : Nonneg t) :
    Nonneg (map (fun x => x ^ k) t) := Nonneg.of_forall fun i => pow_nonneg (ht.apply i) k

@[noether_step] theorem Pos.map_pow {t : Tensor s} {k : ℕ} (ht : Pos t) :
    Pos (map (fun x => x ^ k) t) := Pos.of_forall fun i => pow_pos (ht.apply i) k

/-! ## Tensors: selection and layout -/

@[noether_step] theorem Nonneg.select {m : Mask s} {a b : Tensor s} (ha : Nonneg a)
    (hb : Nonneg b) : Nonneg (select m a b) :=
  Nonneg.of_forall fun i => by
    simp only [select_apply]; split <;> [exact ha.apply i; exact hb.apply i]

@[noether_step] theorem Pos.select {m : Mask s} {a b : Tensor s} (ha : Pos a) (hb : Pos b) :
    Pos (select m a b) :=
  Pos.of_forall fun i => by
    simp only [select_apply]; split <;> [exact ha.apply i; exact hb.apply i]

@[noether_step] theorem Nonneg.ofMask (m : Mask s) : Nonneg (ofMask m) :=
  Nonneg.of_forall fun i => by simp only [ofMask_apply]; split <;> norm_num

@[noether_step] theorem Nonneg.roll0 {s : Shape} {t : Tensor (n :: s)} (ht : Nonneg t) (k : ℤ) :
    Nonneg (t.roll0 k) := Nonneg.of_forall fun _ => ht.apply _

@[noether_step] theorem Pos.roll0 {s : Shape} {t : Tensor (n :: s)} (ht : Pos t) (k : ℤ) :
    Pos (t.roll0 k) := Pos.of_forall fun _ => ht.apply _

@[noether_step] theorem Nonneg.roll1 {m : ℕ} {s : Shape} {t : Tensor (n :: m :: s)}
    (ht : Nonneg t) (k : ℤ) : Nonneg (t.roll1 k) := Nonneg.of_forall fun _ => ht.apply _

@[noether_step] theorem Pos.roll1 {m : ℕ} {s : Shape} {t : Tensor (n :: m :: s)} (ht : Pos t)
    (k : ℤ) : Pos (t.roll1 k) := Pos.of_forall fun _ => ht.apply _

@[noether_step] theorem Nonneg.transpose {m : ℕ} {a : Tensor [m, n]} (ha : Nonneg a) :
    Nonneg a.transpose := Nonneg.of_forall fun _ => ha.apply _

@[noether_step] theorem Pos.transpose {m : ℕ} {a : Tensor [m, n]} (ha : Pos a) :
    Pos a.transpose := Pos.of_forall fun _ => ha.apply _

@[noether_step] theorem Nonneg.rows {m : ℕ} {v : Tensor [n]} (hv : Nonneg v) :
    Nonneg (rows v : Tensor [m, n]) := Nonneg.of_forall fun _ => hv.apply _

@[noether_step] theorem Nonneg.cols {m : ℕ} {v : Tensor [m]} (hv : Nonneg v) :
    Nonneg (cols v : Tensor [m, n]) := Nonneg.of_forall fun _ => hv.apply _

@[noether_step] theorem Pos.rows {m : ℕ} {v : Tensor [n]} (hv : Pos v) :
    Pos (rows v : Tensor [m, n]) := Pos.of_forall fun _ => hv.apply _

@[noether_step] theorem Pos.cols {m : ℕ} {v : Tensor [m]} (hv : Pos v) :
    Pos (cols v : Tensor [m, n]) := Pos.of_forall fun _ => hv.apply _

@[noether_step] theorem Nonneg.matvec {m : ℕ} {a : Tensor [m, n]} {v : Tensor [n]}
    (ha : Nonneg a) (hv : Nonneg v) : Nonneg (matvec a v) :=
  Nonneg.of_forall fun _ =>
    Finset.sum_nonneg fun _ _ => mul_nonneg (ha.apply _) (hv.apply _)

@[noether_step] theorem Nonneg.matmul {m k : ℕ} {a : Tensor [m, k]} {b : Tensor [k, n]}
    (ha : Nonneg a) (hb : Nonneg b) : Nonneg (matmul a b) :=
  Nonneg.of_forall fun _ =>
    Finset.sum_nonneg fun _ _ => mul_nonneg (ha.apply _) (hb.apply _)

/-! ## From tensors to reals: reductions and entries -/

@[noether_step] theorem sum_nonneg_of {t : Tensor s} (ht : Nonneg t) : 0 ≤ t.sum :=
  ht.sum_nonneg

@[noether_step] theorem mean_nonneg_of {t : Tensor s} (ht : Nonneg t) : 0 ≤ t.mean :=
  div_nonneg ht.sum_nonneg (Nat.cast_nonneg _)

@[noether_step] theorem dot_nonneg_of {a b : Tensor [n]} (ha : Nonneg a) (hb : Nonneg b) :
    0 ≤ dot a b := Finset.sum_nonneg fun _ _ => mul_nonneg (ha.apply _) (hb.apply _)

@[noether_step] theorem get_nonneg_of {t : Tensor [n]} {k : ℕ} {h : k < n} (ht : Nonneg t) :
    0 ≤ t.get k h := ht.apply _

@[noether_step] theorem get_pos_of {t : Tensor [n]} {k : ℕ} {h : k < n} (ht : Pos t) :
    0 < t.get k h := ht.apply _

@[noether_step] theorem elem_nonneg_of {t : Tensor [n]} {k : Fin n} (ht : Nonneg t) :
    0 ≤ t.elem k := ht.apply _

@[noether_step] theorem elem_pos_of {t : Tensor [n]} {k : Fin n} (ht : Pos t) :
    0 < t.elem k := ht.apply _

end Noether.Tensor

namespace Noether.Step

/-! ## Reals

A kernel's scalar `let`s get sign facts too, so that a later broadcast weight's premise
(`0 ≤ c` for `replicate c * u`) is already in context. Each spec is stated on `ℝ` alone, which
keeps unification away from Mathlib's ordered-field classes. -/

variable {a b : ℝ}

@[noether_step] theorem add_nonneg (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a + b := _root_.add_nonneg ha hb
@[noether_step] theorem add_pos_left (ha : 0 < a) (hb : 0 ≤ b) : 0 < a + b :=
  add_pos_of_pos_of_nonneg ha hb
@[noether_step] theorem add_pos_right (ha : 0 ≤ a) (hb : 0 < b) : 0 < a + b :=
  add_pos_of_nonneg_of_pos ha hb
@[noether_step] theorem sub_nonneg (h : b ≤ a) : 0 ≤ a - b := _root_.sub_nonneg.mpr h
@[noether_step] theorem sub_pos (h : b < a) : 0 < a - b := _root_.sub_pos.mpr h
@[noether_step] theorem mul_nonneg (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a * b := _root_.mul_nonneg ha hb
@[noether_step] theorem mul_pos (ha : 0 < a) (hb : 0 < b) : 0 < a * b := _root_.mul_pos ha hb
@[noether_step] theorem div_nonneg (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a / b := _root_.div_nonneg ha hb
@[noether_step] theorem div_pos (ha : 0 < a) (hb : 0 < b) : 0 < a / b := _root_.div_pos ha hb
@[noether_step] theorem exp_pos : 0 < Real.exp a := Real.exp_pos a
@[noether_step] theorem sigmoid_pos : 0 < Noether.sigmoid a := Noether.sigmoid_pos a
@[noether_step] theorem sqrt_nonneg : 0 ≤ Real.sqrt a := Real.sqrt_nonneg a
@[noether_step] theorem sqrt_pos (ha : 0 < a) : 0 < Real.sqrt a := Real.sqrt_pos.mpr ha
@[noether_step] theorem abs_nonneg : 0 ≤ |a| := _root_.abs_nonneg a
@[noether_step] theorem sq_nonneg : 0 ≤ a ^ (2 : ℕ) := _root_.sq_nonneg a
@[noether_step] theorem pow_nonneg {k : ℕ} (ha : 0 ≤ a) : 0 ≤ a ^ k := _root_.pow_nonneg ha k
@[noether_step] theorem pow_pos {k : ℕ} (ha : 0 < a) : 0 < a ^ k := _root_.pow_pos ha k
@[noether_step] theorem rpow_nonneg (ha : 0 ≤ a) : 0 ≤ a ^ b := Real.rpow_nonneg ha b
@[noether_step] theorem rpow_pos (ha : 0 < a) : 0 < a ^ b := Real.rpow_pos_of_pos ha b
@[noether_step] theorem max_nonneg_left (ha : 0 ≤ a) : 0 ≤ max a b := le_max_of_le_left ha
@[noether_step] theorem max_nonneg_right (hb : 0 ≤ b) : 0 ≤ max a b := le_max_of_le_right hb
@[noether_step] theorem max_pos_left (ha : 0 < a) : 0 < max a b := lt_max_of_lt_left ha
@[noether_step] theorem max_pos_right (hb : 0 < b) : 0 < max a b := lt_max_of_lt_right hb
@[noether_step] theorem min_nonneg (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ min a b := le_min ha hb
@[noether_step] theorem min_pos (ha : 0 < a) (hb : 0 < b) : 0 < min a b := lt_min ha hb

@[noether_step] theorem ite_nonneg {c : Prop} [Decidable c] (ha : 0 ≤ a) (hb : 0 ≤ b) :
    0 ≤ (if c then a else b) := by split <;> assumption

@[noether_step] theorem ite_pos {c : Prop} [Decidable c] (ha : 0 < a) (hb : 0 < b) :
    0 < (if c then a else b) := by split <;> assumption

end Noether.Step

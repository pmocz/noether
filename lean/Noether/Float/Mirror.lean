import Noether.Float.Format
import Noether.Lemmas.Reflect

/-!
# Mirror symmetry in floats

A mirror reflects a grid and may flip a field's sign: momentum changes sign when left and right
swap. Run on mirrored data, a scheme computes every intermediate value again, but in another
place and possibly with the other sign. `mir s d t` is that relation: `t` shifted by `d`,
reflected, and negated unless `s`.

Each lemma here takes one operation of a kernel. If its inputs on the mirrored data are mirrors
of values the original run computed, its output is a mirror of a value the original run
computed. Rounding is odd, so a sign passes through it; rounding is pointwise, so a reflection
does. A two-sided operation such as a face flux reads its cells in the other order on the
mirrored data: the `_swap` forms take the arguments in that order, using that rounded `+`, `*`,
`max` and `min` commute and that `fl (b - a) = -fl (a - b)`.

A generated mirror-symmetry proof chains these lemmas binding by binding through the kernel.
-/

namespace Noether.Float

open Noether.Tensor

variable {n : ℕ} {M : Format}

/-- `t` shifted by `d`, reflected, and negated unless `s`. -/
def mir (s : Bool) (d : ℤ) (t : Tensor [n]) : Tensor [n] :=
  cond s (t.roll d).rev (-(t.roll d).rev)

theorem mir_apply (s : Bool) (d : ℤ) (t : Tensor [n]) (i : Idx [n]) :
    mir s d t i = cond s (t (rollPerm n d (revPerm n i.1), i.2))
      (-(t (rollPerm n d (revPerm n i.1), i.2))) := by
  cases s <;> rfl

namespace mir

theorem of_rev (t : Tensor [n]) : t.rev = mir true 0 t := by
  simp [mir, Tensor.roll_zero]

theorem of_neg_rev (t : Tensor [n]) : -t.rev = mir false 0 t := by
  simp [mir, Tensor.roll_zero]

theorem to_rev {t' t : Tensor [n]} (h : t' = mir true 0 t) : t' = t.rev := by
  rw [h]; simp [mir, Tensor.roll_zero]

theorem to_neg_rev {t' t : Tensor [n]} (h : t' = mir false 0 t) : t' = -t.rev := by
  rw [h]; simp [mir, Tensor.roll_zero]

/-- The same mirror, read against another shift of the same root: what lines up a value with
the argument an operation of the original run actually took, such as `t` against `t.roll (-1)`. -/
theorem shift {s : Bool} {d δ kX kY : ℤ} {X Y R : Tensor [n]} (hX : X = R.roll kX)
    (hY : Y = R.roll kY) (h : kX + d = kY + δ) : mir s d X = mir s δ Y := by
  subst hX hY
  simp only [mir, Tensor.roll_roll]
  rw [show d + kX = δ + kY by omega]

/-- A constant is its own mirror, at any shift. -/
theorem replicate {c' c : ℝ} (h : c' = c) (d : ℤ) :
    (Tensor.replicate c' : Tensor [n]) = mir true d (Tensor.replicate c) := by
  subst h; rfl

private theorem pt {s : Bool} {d : ℤ} {a A : Tensor [n]} (h : a = mir s d A) (i : Idx [n]) :
    a i = cond s (A (rollPerm n d (revPerm n i.1), i.2))
      (-(A (rollPerm n d (revPerm n i.1), i.2))) := by
  rw [h, mir_apply]

/-- A shift of a mirror is a mirror of the shift, reflected the other way: the shift moves by
`-2k`. -/
theorem roll {s : Bool} {d d' k : ℤ} {a A : Tensor [n]} (ha : a = mir s d A)
    (h : d' = d - 2 * k) : a.roll k = mir s d' (A.roll k) := by
  subst ha h
  have key : ((A.roll d).rev).roll k = ((A.roll k).roll (d - 2 * k)).rev := by
    simp only [Tensor.rev_roll, Tensor.roll_roll]
    congr 1; ring
  cases s
  · show -(((A.roll d).rev).roll k) = -(((A.roll k).roll (d - 2 * k)).rev)
    rw [key]
  · exact key

theorem add {s : Bool} {d : ℤ} {a b A B : Tensor [n]} (ha : a = mir s d A) (hb : b = mir s d B) :
    fl M (a + b) = mir s d (fl M (A + B)) := by
  funext i
  simp only [fl_apply, add_apply, pt ha, pt hb, mir_apply]
  cases s
  · simp only [Bool.cond_false]; rw [← neg_add, M.rnd_neg]
  · rfl

theorem add_swap {s : Bool} {d : ℤ} {a b A B : Tensor [n]} (ha : a = mir s d B)
    (hb : b = mir s d A) : fl M (a + b) = mir s d (fl M (A + B)) := by
  rw [add_comm]; exact add hb ha

theorem sub {s : Bool} {d : ℤ} {a b A B : Tensor [n]} (ha : a = mir s d A) (hb : b = mir s d B) :
    fl M (a - b) = mir s d (fl M (A - B)) := by
  funext i
  simp only [fl_apply, sub_apply, pt ha, pt hb, mir_apply]
  cases s
  · simp only [Bool.cond_false]; rw [← neg_sub', M.rnd_neg]
  · rfl

theorem sub_swap {s : Bool} {d : ℤ} {a b A B : Tensor [n]} (ha : a = mir s d B)
    (hb : b = mir s d A) : fl M (a - b) = mir (!s) d (fl M (A - B)) := by
  funext i
  simp only [fl_apply, sub_apply, pt ha, pt hb, mir_apply]
  cases s
  · simp only [Bool.cond_false, Bool.not_false, Bool.cond_true, neg_sub_neg]
  · simp only [Bool.cond_true, Bool.not_true, Bool.cond_false]; rw [← neg_sub, M.rnd_neg]

theorem mul {s t : Bool} {d : ℤ} {a b A B : Tensor [n]} (ha : a = mir s d A)
    (hb : b = mir t d B) : fl M (a * b) = mir (s == t) d (fl M (A * B)) := by
  funext i
  simp only [fl_apply, mul_apply, pt ha, pt hb, mir_apply]
  cases s <;> cases t <;> simp [M.rnd_neg]

theorem mul_swap {s t : Bool} {d : ℤ} {a b A B : Tensor [n]} (ha : a = mir s d B)
    (hb : b = mir t d A) : fl M (a * b) = mir (t == s) d (fl M (A * B)) := by
  rw [mul_comm]; exact mul hb ha

theorem div {s t : Bool} {d : ℤ} {a b A B : Tensor [n]} (ha : a = mir s d A)
    (hb : b = mir t d B) : fl M (a / b) = mir (s == t) d (fl M (A / B)) := by
  funext i
  simp only [fl_apply, div_apply, pt ha, pt hb, mir_apply]
  cases s <;> cases t <;> simp [M.rnd_neg, neg_div, div_neg]

theorem max {d : ℤ} {a b A B : Tensor [n]} (ha : a = mir true d A) (hb : b = mir true d B) :
    Tensor.map₂ Max.max a b = mir true d (Tensor.map₂ Max.max A B) := by
  funext i
  simp only [map₂_apply, pt ha, pt hb, mir_apply]; rfl

theorem max_swap {d : ℤ} {a b A B : Tensor [n]} (ha : a = mir true d B)
    (hb : b = mir true d A) :
    Tensor.map₂ Max.max a b = mir true d (Tensor.map₂ Max.max A B) := by
  funext i
  simp only [map₂_apply, pt ha, pt hb, mir_apply]; exact max_comm _ _

theorem min {d : ℤ} {a b A B : Tensor [n]} (ha : a = mir true d A) (hb : b = mir true d B) :
    Tensor.map₂ Min.min a b = mir true d (Tensor.map₂ Min.min A B) := by
  funext i
  simp only [map₂_apply, pt ha, pt hb, mir_apply]; rfl

theorem min_swap {d : ℤ} {a b A B : Tensor [n]} (ha : a = mir true d B)
    (hb : b = mir true d A) :
    Tensor.map₂ Min.min a b = mir true d (Tensor.map₂ Min.min A B) := by
  funext i
  simp only [map₂_apply, pt ha, pt hb, mir_apply]; exact min_comm _ _

theorem neg {s : Bool} {d : ℤ} {a A : Tensor [n]} (ha : a = mir s d A) :
    Tensor.map (fun x => -x) a = mir s d (Tensor.map (fun x => -x) A) := by
  funext i
  simp only [map_apply, pt ha, mir_apply]
  cases s <;> simp only [Bool.cond_false, Bool.cond_true]

theorem abs {s : Bool} {d : ℤ} {a A : Tensor [n]} (ha : a = mir s d A) :
    Tensor.map _root_.abs a = mir true d (Tensor.map _root_.abs A) := by
  funext i
  simp only [map_apply, pt ha, mir_apply]
  cases s <;> simp only [Bool.cond_false, Bool.cond_true, abs_neg]

theorem sqrt {d : ℤ} {a A : Tensor [n]} (ha : a = mir true d A) :
    fl M (Tensor.map Real.sqrt a) = mir true d (fl M (Tensor.map Real.sqrt A)) := by
  funext i
  simp only [fl_apply, map_apply, pt ha, mir_apply]; rfl

theorem sq {s : Bool} {d : ℤ} {a A : Tensor [n]} (ha : a = mir s d A) :
    fl M (Tensor.map (fun x => x ^ 2) a) = mir true d (fl M (Tensor.map (fun x => x ^ 2) A)) := by
  funext i
  simp only [fl_apply, map_apply, pt ha, mir_apply]
  cases s <;> simp only [Bool.cond_false, Bool.cond_true, even_two, Even.neg_pow]

end mir

end Noether.Float

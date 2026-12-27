import Noether
import Noether.Generated.TinyMnist

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

private theorem gradient_smul {n : ℕ} (c : ℝ) (f : Tensor [n + 2, n + 2]) :
    gradient (replicate c * f) = replicate c * gradient f := by
  funext i
  simp only [gradient, append0, cast0, slice0, row, broadcastAxis_apply, mul_apply, sub_apply,
    div_apply, replicate_apply]
  split_ifs <;> ring

private theorem gradient_alt2_smul {n : ℕ} (c : ℝ) (f : Tensor [n + 2, n + 2]) :
    gradient_alt2 (replicate c * f) = replicate c * gradient_alt2 f := by
  funext i
  simp only [gradient_alt2, append1, cast1, slice1, face1, broadcastAxis_apply, mul_apply,
    sub_apply, div_apply, replicate_apply]
  split_ifs <;> ring

private theorem gradient_const {n : ℕ} (b : ℝ) :
    gradient (replicate b : Tensor [n + 2, n + 2]) = replicate 0 := by
  funext i
  simp only [gradient, append0, cast0, slice0, row, broadcastAxis_apply, mul_apply, sub_apply,
    div_apply, replicate_apply]
  split_ifs <;> ring

private theorem gradient_alt2_const {n : ℕ} (b : ℝ) :
    gradient_alt2 (replicate b : Tensor [n + 2, n + 2]) = replicate 0 := by
  funext i
  simp only [gradient_alt2, append1, cast1, slice1, face1, broadcastAxis_apply, mul_apply,
    sub_apply, div_apply, replicate_apply]
  split_ifs <;> ring

/-- One image's part of every digit's score. -/
private noncomputable def part {d n : ℕ} (W : Tensor [d + 1, n + 2, n + 2])
    (g : Tensor [n + 2, n + 2]) : Tensor [d + 1] :=
  let t : Tensor [d + 1, n + 2, n + 2] := W * (Tensor.broadcastAxis 0 (d + 1) g)
  let u : Tensor [d + 1, n + 2] := Tensor.sumAxis ⟨2, by simp⟩ t
  Tensor.sumAxis ⟨1, by simp⟩ u

private noncomputable def scores {d n : ℕ} (W0 W1 W2 W3 W4 W5 : Tensor [d + 1, n + 2, n + 2])
    (X : Tensor [n + 2, n + 2]) : Tensor [d + 1] :=
  replicate 0 + part W0 (X * (gradient_alt2 X - gradient X))
    + part W1 (X * (gradient_alt2 X - gradient X)) + part W2 (X * gradient (gradient X))
    + part W3 (X * gradient (gradient_alt2 X)) + part W4 (X * gradient_alt2 (gradient X))
    + part W5 (X * gradient_alt2 (gradient_alt2 X))

/-- The first index of the lowest score, as the kernel writes it, whatever its `jnp.where` helper
is called. -/
private noncomputable def lowest {d : ℕ} (s : Tensor [d + 1]) : ℝ :=
  Tensor.minimum (Tensor.select (Tensor.cmp₂ (· ≤ ·) s (replicate s.minimum))
    (replicate 0 + replicate 1 * Tensor.iota) (replicate (1 * ((d + 1 : ℕ) : ℝ))))

private theorem kernel_eq {d n : ℕ} (W0 W1 W2 W3 W4 W5 : Tensor [d + 1, n + 2, n + 2])
    (X : Tensor [n + 2, n + 2]) :
    tiny_mnist W0 W1 W2 W3 W4 W5 X = lowest (scores W0 W1 W2 W3 W4 W5 X) := rfl

private theorem part_smul {d n : ℕ} (W : Tensor [d + 1, n + 2, n + 2]) (c : ℝ)
    (g : Tensor [n + 2, n + 2]) : part W (replicate c * g) = replicate c * part W g := by
  let B : Tensor [n + 2, n + 2] → Tensor [d + 1, n + 2, n + 2] := Tensor.broadcastAxis 0 (d + 1)
  have h : W * B (replicate c * g) = replicate c * (W * B g) := by
    funext i
    simp only [B, mul_apply, broadcastAxis_apply, replicate_apply]
    ring
  change Tensor.sumAxis (s := [d + 1, n + 2]) ⟨1, by simp⟩ (Tensor.sumAxis
    (s := [d + 1, n + 2, n + 2]) ⟨2, by simp⟩ (W * B (replicate c * g))) = _
  rw [h, sumAxis_replicate_mul]
  exact sumAxis_replicate_mul (s := [d + 1, n + 2]) ⟨1, by simp⟩ c _

/-- The scores are quadratic in the image. -/
private theorem scores_smul {d n : ℕ} (W0 W1 W2 W3 W4 W5 : Tensor [d + 1, n + 2, n + 2])
    (X : Tensor [n + 2, n + 2]) (c : ℝ) :
    scores W0 W1 W2 W3 W4 W5 (replicate c * X)
      = replicate (c * c) * scores W0 W1 W2 W3 W4 W5 X := by
  have h : ∀ f : Tensor [n + 2, n + 2],
      replicate c * X * (replicate c * f) = replicate (c * c) * (X * f) := fun f => by
    funext i; simp only [mul_apply, replicate_apply]; ring
  have e : ∀ f g : Tensor [n + 2, n + 2],
      replicate c * f - replicate c * g = replicate c * (f - g) := fun f g => by
    funext i; simp only [mul_apply, sub_apply, replicate_apply]; ring
  unfold scores
  simp only [gradient_smul, gradient_alt2_smul, e, h, part_smul]
  funext i
  simp only [add_apply, mul_apply, replicate_apply]
  ring

private theorem lowest_smul {d : ℕ} (s : Tensor [d + 1]) (r : ℝ) (hr : 0 < r) :
    lowest (replicate r * s) = lowest s := by
  have hm : (replicate r * s).minimum = r * s.minimum := (Real.mul_iInf_of_nonneg hr.le _).symm
  have hc : Tensor.cmp₂ (· ≤ ·) (replicate r * s) (replicate (replicate r * s).minimum)
      = Tensor.cmp₂ (· ≤ ·) s (replicate s.minimum) := by
    funext i
    simp only [Tensor.cmp₂, hm, mul_apply, replicate_apply, mul_le_mul_iff_right₀ hr]
  unfold lowest
  rw [hc]

private theorem lowest_zero {d : ℕ} : lowest (replicate 0 : Tensor [d + 1]) = 0 := by
  have hm : (replicate 0 : Tensor [d + 1]).minimum = 0 := ciInf_const
  have hw : Tensor.select (Tensor.cmp₂ (· ≤ ·) (replicate 0 : Tensor [d + 1]) (replicate 0))
      (replicate 0 + replicate 1 * Tensor.iota) (replicate (1 * ((d + 1 : ℕ) : ℝ)))
      = (Tensor.iota : Tensor [d + 1]) := by
    funext i
    simp [Tensor.cmp₂]
  unfold lowest
  rw [hm, hw]
  have h0 := Tensor.minimum_le (Tensor.iota : Tensor [d + 1]) ((0, ()) : Fin (d + 1) × Unit)
  refine le_antisymm (h0.trans (by simp [Tensor.iota])) ?_
  exact le_ciInf fun i => by simp

private theorem scores_const {d n : ℕ} (W0 W1 W2 W3 W4 W5 : Tensor [d + 1, n + 2, n + 2])
    (b : ℝ) : scores W0 W1 W2 W3 W4 W5 (replicate b) = replicate 0 := by
  have z : ∀ f : Tensor [n + 2, n + 2], f * replicate 0 = replicate 0 * f := fun f => mul_comm _ _
  have e : (replicate 0 - replicate 0 : Tensor [n + 2, n + 2]) = replicate 0 := by
    funext i; simp only [sub_apply, replicate_apply]; ring
  unfold scores
  simp only [gradient_const, gradient_alt2_const, e, z, part_smul]
  funext i
  simp only [add_apply, mul_apply, replicate_apply]
  ring

private theorem contrast {d n : ℕ} (W0 W1 W2 W3 W4 W5 : Tensor [d + 1, n + 2, n + 2])
    (X : Tensor [n + 2, n + 2]) (c : ℝ) (hc : c ≠ 0) :
    tiny_mnist W0 W1 W2 W3 W4 W5 (replicate c * X) = tiny_mnist W0 W1 W2 W3 W4 W5 X := by
  rw [kernel_eq, scores_smul, lowest_smul _ _ (mul_self_pos.mpr hc), ← kernel_eq]

-- noether: tiny_mnist_homogeneous0_X stmt-hash=b8893bbdef0d
theorem tiny_mnist_homogeneous0_X {digits n : ℕ} (W_image0 : Tensor [(digits + 1), (n + 2), (n + 2)]) (W_image1 : Tensor [(digits + 1), (n + 2), (n + 2)]) (W_image2 : Tensor [(digits + 1), (n + 2), (n + 2)]) (W_image3 : Tensor [(digits + 1), (n + 2), (n + 2)]) (W_image4 : Tensor [(digits + 1), (n + 2), (n + 2)]) (W_image5 : Tensor [(digits + 1), (n + 2), (n + 2)]) (X : Tensor [(n + 2), (n + 2)]) (_lambda : ℝ) (hyp0 : _lambda > (0 : ℝ)) (hdom0 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2)]) i ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2), n]) i ≠ 0) (hdom2 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [n, (n + 2)]) i ≠ 0) :
    (tiny_mnist W_image0 W_image1 W_image2 W_image3 W_image4 W_image5 ((Tensor.replicate _lambda) * X)) = (tiny_mnist W_image0 W_image1 W_image2 W_image3 W_image4 W_image5 X) := by
  exact contrast _ _ _ _ _ _ X _lambda hyp0.ne'


-- noether: tiny_mnist_invariant_X stmt-hash=49e5d6c556a8
theorem tiny_mnist_invariant_X {digits n : ℕ} (W_image0 : Tensor [(digits + 1), (n + 2), (n + 2)]) (W_image1 : Tensor [(digits + 1), (n + 2), (n + 2)]) (W_image2 : Tensor [(digits + 1), (n + 2), (n + 2)]) (W_image3 : Tensor [(digits + 1), (n + 2), (n + 2)]) (W_image4 : Tensor [(digits + 1), (n + 2), (n + 2)]) (W_image5 : Tensor [(digits + 1), (n + 2), (n + 2)]) (X : Tensor [(n + 2), (n + 2)]) (hdom0 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2)]) i ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2), n]) i ≠ 0) (hdom2 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [n, (n + 2)]) i ≠ 0) :
    (tiny_mnist W_image0 W_image1 W_image2 W_image3 W_image4 W_image5 (Tensor.map (fun x => -x) X)) = (tiny_mnist W_image0 W_image1 W_image2 W_image3 W_image4 W_image5 X) := by
  have h : Tensor.map (fun x => -x) X = replicate (-1) * X := by
    funext i; simp only [map_apply, mul_apply, replicate_apply]; ring
  rw [h]
  exact contrast _ _ _ _ _ _ X (-1) (by norm_num)


-- noether: tiny_mnist_blank_is_0 stmt-hash=7dba75e085e4
theorem tiny_mnist_blank_is_0 {digits n : ℕ} (W_image0 : Tensor [(digits + 1), (n + 2), (n + 2)]) (W_image1 : Tensor [(digits + 1), (n + 2), (n + 2)]) (W_image2 : Tensor [(digits + 1), (n + 2), (n + 2)]) (W_image3 : Tensor [(digits + 1), (n + 2), (n + 2)]) (W_image4 : Tensor [(digits + 1), (n + 2), (n + 2)]) (W_image5 : Tensor [(digits + 1), (n + 2), (n + 2)]) (X : Tensor [(n + 2), (n + 2)]) (b : ℝ) (hdom0 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2)]) i ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2), n]) i ≠ 0) (hdom2 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [n, (n + 2)]) i ≠ 0) :
    (tiny_mnist W_image0 W_image1 W_image2 W_image3 W_image4 W_image5 (((Tensor.replicate (0 : ℝ)) * X) + (Tensor.replicate b))) = (0 : ℝ) := by
  have h : replicate 0 * X + replicate b = replicate b := by
    funext i; simp only [add_apply, mul_apply, replicate_apply]; ring
  rw [h, kernel_eq, scores_const, lowest_zero]


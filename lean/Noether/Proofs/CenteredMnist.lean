import Noether
import Noether.Generated.CenteredMnist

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

/-- One image's part of the features. -/
private noncomputable def part {k n : ℕ} (F : Tensor [k, n + 2, n + 2])
    (g : Tensor [n + 2, n + 2]) : Tensor [k] :=
  let t : Tensor [k, n + 2, n + 2] := F * (Tensor.broadcastAxis 0 k g)
  let u : Tensor [k, n + 2] := Tensor.sumAxis ⟨2, by simp⟩ t
  Tensor.sumAxis ⟨1, by simp⟩ u

private noncomputable def features {k n : ℕ} (F0 F1 F2 F3 F4 F5 : Tensor [k, n + 2, n + 2])
    (X : Tensor [n + 2, n + 2]) : Tensor [k] :=
  replicate 0 + part F0 (X * (gradient_alt2 X - gradient X))
    + part F1 (X * (gradient_alt2 X - gradient X)) + part F2 (X * gradient (gradient X))
    + part F3 (X * gradient (gradient_alt2 X)) + part F4 (X * gradient_alt2 (gradient X))
    + part F5 (X * gradient_alt2 (gradient_alt2 X))

/-- The first index of the lowest score, as the kernel writes it, whatever its `jnp.where` helper
is called. -/
private noncomputable def lowest {d : ℕ} (s : Tensor [d + 1]) : ℝ :=
  Tensor.minimum (Tensor.select (Tensor.cmp₂ (· ≤ ·) s (replicate s.minimum))
    (replicate 0 + replicate 1 * Tensor.iota) (replicate (1 * ((d + 1 : ℕ) : ℝ))))

/-- The image less its mean, as the kernel writes it. -/
private noncomputable def centre {n : ℕ} (X : Tensor [n + 2, n + 2]) : Tensor [n + 2, n + 2] :=
  X - replicate (X.sum / ((n ^ 2 + 4 * n + 4 : ℕ) : ℝ))

/-- Taking the mean away removes any brightness, and keeps the contrast. -/
private theorem centre_affine {n : ℕ} (X : Tensor [n + 2, n + 2]) (c b : ℝ) :
    centre (replicate c * X + replicate b) = replicate c * centre X := by
  have hN : ((n ^ 2 + 4 * n + 4 : ℕ) : ℝ) ≠ 0 := by positivity
  have hs : (replicate b : Tensor [n + 2, n + 2]).sum = ((n ^ 2 + 4 * n + 4 : ℕ) : ℝ) * b := by
    have hc : Fintype.card (Idx [n + 2, n + 2]) = n ^ 2 + 4 * n + 4 := by
      change Fintype.card (Fin (n + 2) × Fin (n + 2) × Unit) = _
      simp only [Fintype.card_prod, Fintype.card_fin, Fintype.card_unit]
      ring
    rw [Tensor.sum_replicate, hc]
  funext i
  simp only [centre, Tensor.sum_add, Tensor.sum_replicate_mul, hs, add_apply, sub_apply, mul_apply,
    replicate_apply]
  field_simp
  ring

private theorem kernel_eq {d k n : ℕ} (A : Tensor [d + 1, k])
    (F0 F1 F2 F3 F4 F5 : Tensor [k, n + 2, n + 2])
    (X : Tensor [n + 2, n + 2]) :
    centered_mnist A F0 F1 F2 F3 F4 F5 X
      = lowest (A.matvec (features F0 F1 F2 F3 F4 F5 (centre X))) := rfl

private theorem part_smul {k n : ℕ} (F : Tensor [k, n + 2, n + 2]) (c : ℝ)
    (g : Tensor [n + 2, n + 2]) : part F (replicate c * g) = replicate c * part F g := by
  let B : Tensor [n + 2, n + 2] → Tensor [k, n + 2, n + 2] := Tensor.broadcastAxis 0 (k)
  have h : F * B (replicate c * g) = replicate c * (F * B g) := by
    funext i
    simp only [B, mul_apply, broadcastAxis_apply, replicate_apply]
    ring
  change Tensor.sumAxis (s := [k, n + 2]) ⟨1, by simp⟩ (Tensor.sumAxis
    (s := [k, n + 2, n + 2]) ⟨2, by simp⟩ (F * B (replicate c * g))) = _
  rw [h, sumAxis_replicate_mul]
  exact sumAxis_replicate_mul (s := [k, n + 2]) ⟨1, by simp⟩ c _

/-- The features are quadratic in the image. -/
private theorem features_smul {k n : ℕ} (F0 F1 F2 F3 F4 F5 : Tensor [k, n + 2, n + 2])
    (X : Tensor [n + 2, n + 2]) (c : ℝ) :
    features F0 F1 F2 F3 F4 F5 (replicate c * X)
      = replicate (c * c) * features F0 F1 F2 F3 F4 F5 X := by
  have h : ∀ f : Tensor [n + 2, n + 2],
      replicate c * X * (replicate c * f) = replicate (c * c) * (X * f) := fun f => by
    funext i; simp only [mul_apply, replicate_apply]; ring
  have e : ∀ f g : Tensor [n + 2, n + 2],
      replicate c * f - replicate c * g = replicate c * (f - g) := fun f g => by
    funext i; simp only [mul_apply, sub_apply, replicate_apply]; ring
  unfold features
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

/-- Any contrast but zero, either sign, and any brightness: the same digit. -/
private theorem affine {d k n : ℕ} (A : Tensor [d + 1, k])
    (F0 F1 F2 F3 F4 F5 : Tensor [k, n + 2, n + 2])
    (X : Tensor [n + 2, n + 2]) (c b : ℝ) (hc : c ≠ 0) :
    centered_mnist A F0 F1 F2 F3 F4 F5 (replicate c * X + replicate b)
      = centered_mnist A F0 F1 F2 F3 F4 F5 X := by
  rw [kernel_eq, centre_affine, features_smul, matvec_replicate_mul,
    lowest_smul _ _ (mul_self_pos.mpr hc), ← kernel_eq]

-- noether: centered_mnist_homogeneous0_X stmt-hash=7d20bae23588
theorem centered_mnist_homogeneous0_X {digits k n : ℕ} (A : Tensor [(digits + 1), k]) (F_image0 : Tensor [k, (n + 2), (n + 2)]) (F_image1 : Tensor [k, (n + 2), (n + 2)]) (F_image2 : Tensor [k, (n + 2), (n + 2)]) (F_image3 : Tensor [k, (n + 2), (n + 2)]) (F_image4 : Tensor [k, (n + 2), (n + 2)]) (F_image5 : Tensor [k, (n + 2), (n + 2)]) (X : Tensor [(n + 2), (n + 2)]) (_lambda : ℝ) (hyp0 : _lambda > (0 : ℝ)) (hdom0 : ((((((n ^ 2) + (4 * n)) + 4) : ℕ) : ℝ)) ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2)]) i ≠ 0) (hdom2 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2), n]) i ≠ 0) (hdom3 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [n, (n + 2)]) i ≠ 0) :
    (centered_mnist A F_image0 F_image1 F_image2 F_image3 F_image4 F_image5 ((Tensor.replicate _lambda) * X)) = (centered_mnist A F_image0 F_image1 F_image2 F_image3 F_image4 F_image5 X) := by
  have h : replicate _lambda * X = replicate _lambda * X + replicate 0 := by
    funext i; simp only [add_apply, sub_apply, mul_apply, replicate_apply]; ring
  rw [h]
  exact affine _ _ _ _ _ _ _ X _lambda 0 hyp0.ne'


-- noether: centered_mnist_invariant_X_2 stmt-hash=0e135d00c7da
theorem centered_mnist_invariant_X_2 {digits k n : ℕ} (A : Tensor [(digits + 1), k]) (F_image0 : Tensor [k, (n + 2), (n + 2)]) (F_image1 : Tensor [k, (n + 2), (n + 2)]) (F_image2 : Tensor [k, (n + 2), (n + 2)]) (F_image3 : Tensor [k, (n + 2), (n + 2)]) (F_image4 : Tensor [k, (n + 2), (n + 2)]) (F_image5 : Tensor [k, (n + 2), (n + 2)]) (X : Tensor [(n + 2), (n + 2)]) (hdom0 : ((((((n ^ 2) + (4 * n)) + 4) : ℕ) : ℝ)) ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2)]) i ≠ 0) (hdom2 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2), n]) i ≠ 0) (hdom3 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [n, (n + 2)]) i ≠ 0) :
    (centered_mnist A F_image0 F_image1 F_image2 F_image3 F_image4 F_image5 ((Tensor.replicate (1 : ℝ)) - X)) = (centered_mnist A F_image0 F_image1 F_image2 F_image3 F_image4 F_image5 X) := by
  have h : replicate 1 - X = replicate (-1) * X + replicate 1 := by
    funext i; simp only [add_apply, sub_apply, mul_apply, replicate_apply]; ring
  rw [h]
  exact affine _ _ _ _ _ _ _ X (-1) 1 (by norm_num)


-- noether: centered_mnist_ignores_brightness stmt-hash=0e5d226ab7fb
theorem centered_mnist_ignores_brightness {digits k n : ℕ} (A : Tensor [(digits + 1), k]) (F_image0 : Tensor [k, (n + 2), (n + 2)]) (F_image1 : Tensor [k, (n + 2), (n + 2)]) (F_image2 : Tensor [k, (n + 2), (n + 2)]) (F_image3 : Tensor [k, (n + 2), (n + 2)]) (F_image4 : Tensor [k, (n + 2), (n + 2)]) (F_image5 : Tensor [k, (n + 2), (n + 2)]) (X : Tensor [(n + 2), (n + 2)]) (b : ℝ) (hdom0 : ((((((n ^ 2) + (4 * n)) + 4) : ℕ) : ℝ)) ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2)]) i ≠ 0) (hdom2 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2), n]) i ≠ 0) (hdom3 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [n, (n + 2)]) i ≠ 0) :
    (centered_mnist A F_image0 F_image1 F_image2 F_image3 F_image4 F_image5 (X + (Tensor.replicate b))) = (centered_mnist A F_image0 F_image1 F_image2 F_image3 F_image4 F_image5 X) := by
  have h : X + replicate b = replicate 1 * X + replicate b := by
    funext i; simp only [add_apply, sub_apply, mul_apply, replicate_apply]; ring
  rw [h]
  exact affine _ _ _ _ _ _ _ X 1 b one_ne_zero


-- noether: centered_mnist_invariant_X stmt-hash=4c777fd6979a
theorem centered_mnist_invariant_X {digits k n : ℕ} (A : Tensor [(digits + 1), k]) (F_image0 : Tensor [k, (n + 2), (n + 2)]) (F_image1 : Tensor [k, (n + 2), (n + 2)]) (F_image2 : Tensor [k, (n + 2), (n + 2)]) (F_image3 : Tensor [k, (n + 2), (n + 2)]) (F_image4 : Tensor [k, (n + 2), (n + 2)]) (F_image5 : Tensor [k, (n + 2), (n + 2)]) (X : Tensor [(n + 2), (n + 2)]) (hdom0 : ((((((n ^ 2) + (4 * n)) + 4) : ℕ) : ℝ)) ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2)]) i ≠ 0) (hdom2 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2), n]) i ≠ 0) (hdom3 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [n, (n + 2)]) i ≠ 0) :
    (centered_mnist A F_image0 F_image1 F_image2 F_image3 F_image4 F_image5 (Tensor.map (fun x => -x) X)) = (centered_mnist A F_image0 F_image1 F_image2 F_image3 F_image4 F_image5 X) := by
  have h : Tensor.map (fun x => -x) X = replicate (-1) * X + replicate 0 := by
    funext i; simp only [map_apply, add_apply, mul_apply, replicate_apply]; ring
  rw [h]
  exact affine _ _ _ _ _ _ _ X (-1) 0 (by norm_num)


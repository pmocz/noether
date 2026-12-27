import Noether
import Noether.Generated.Score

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
  simp only [gradient, append0, cast0, slice0, row, broadcastAxis_apply, mul_apply, sub_apply, div_apply, replicate_apply]
  split_ifs <;> ring

private theorem gradient_alt2_smul {n : ℕ} (c : ℝ) (f : Tensor [n + 2, n + 2]) :
    gradient_alt2 (replicate c * f) = replicate c * gradient_alt2 f := by
  funext i
  simp only [gradient_alt2, append1, cast1, slice1, face1, broadcastAxis_apply, mul_apply, sub_apply, div_apply, replicate_apply]
  split_ifs <;> ring

private theorem gradient_const {n : ℕ} (b : ℝ) :
    gradient (replicate b : Tensor [n + 2, n + 2]) = replicate 0 := by
  funext i
  simp only [gradient, append0, cast0, slice0, row, broadcastAxis_apply, mul_apply, sub_apply, div_apply, replicate_apply]
  split_ifs <;> ring

private theorem gradient_alt2_const {n : ℕ} (b : ℝ) :
    gradient_alt2 (replicate b : Tensor [n + 2, n + 2]) = replicate 0 := by
  funext i
  simp only [gradient_alt2, append1, cast1, slice1, face1, broadcastAxis_apply, mul_apply, sub_apply, div_apply, replicate_apply]
  split_ifs <;> ring

private theorem score_scale {n : ℕ} (a b c d e g X : Tensor [n + 2, n + 2]) (l : ℝ) :
    score a b c d e g (replicate l * X) = l ^ 2 * score a b c d e g X := by
  simp only [score, gradient_smul, gradient_alt2_smul, Tensor.sum, mul_apply, sub_apply,
    replicate_apply, mul_add, Finset.mul_sum]
  congr 1 <;> [skip; exact Finset.sum_congr rfl fun i _ => by ring]
  congr 1 <;> [skip; exact Finset.sum_congr rfl fun i _ => by ring]
  congr 1 <;> [skip; exact Finset.sum_congr rfl fun i _ => by ring]
  congr 1 <;> [skip; exact Finset.sum_congr rfl fun i _ => by ring]
  congr 1 <;> [skip; exact Finset.sum_congr rfl fun i _ => by ring]
  congr 1 <;> [ring; exact Finset.sum_congr rfl fun i _ => by ring]

private theorem score_const {n : ℕ} (a b c d e g X : Tensor [n + 2, n + 2]) (l : ℝ) :
    score a b c d e g (replicate 0 * X + replicate l) = 0 := by
  have h : replicate 0 * X + replicate l = replicate l := by
    funext i; simp only [add_apply, mul_apply, replicate_apply]; ring
  rw [h]
  simp [score, gradient_const, gradient_alt2_const, Tensor.sum]

-- noether: score_homogeneous2_X stmt-hash=1bdfd822a9f7
theorem score_homogeneous2_X {n : ℕ} (template_image0 : Tensor [(n + 2), (n + 2)]) (template_image1 : Tensor [(n + 2), (n + 2)]) (template_image2 : Tensor [(n + 2), (n + 2)]) (template_image3 : Tensor [(n + 2), (n + 2)]) (template_image4 : Tensor [(n + 2), (n + 2)]) (template_image5 : Tensor [(n + 2), (n + 2)]) (X : Tensor [(n + 2), (n + 2)]) (_lambda : ℝ) (hdom0 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2)]) i ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2), n]) i ≠ 0) (hdom2 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [n, (n + 2)]) i ≠ 0) :
    (score template_image0 template_image1 template_image2 template_image3 template_image4 template_image5 ((Tensor.replicate _lambda) * X)) = ((_lambda ^ (2 : ℕ)) * (score template_image0 template_image1 template_image2 template_image3 template_image4 template_image5 X)) := by
  exact score_scale _ _ _ _ _ _ X _lambda


-- noether: score_same_digit stmt-hash=b7510089b4ed
theorem score_same_digit {n : ℕ} (template_image0 : Tensor [(n + 2), (n + 2)]) (template_image1 : Tensor [(n + 2), (n + 2)]) (template_image2 : Tensor [(n + 2), (n + 2)]) (template_image3 : Tensor [(n + 2), (n + 2)]) (template_image4 : Tensor [(n + 2), (n + 2)]) (template_image5 : Tensor [(n + 2), (n + 2)]) (X : Tensor [(n + 2), (n + 2)]) (other_image0 : Tensor [(n + 2), (n + 2)]) (other_image1 : Tensor [(n + 2), (n + 2)]) (other_image2 : Tensor [(n + 2), (n + 2)]) (other_image3 : Tensor [(n + 2), (n + 2)]) (other_image4 : Tensor [(n + 2), (n + 2)]) (other_image5 : Tensor [(n + 2), (n + 2)]) (c : ℝ) (hyp0 : c ≠ (0 : ℝ)) (hyp1 : (score template_image0 template_image1 template_image2 template_image3 template_image4 template_image5 X) < (score other_image0 other_image1 other_image2 other_image3 other_image4 other_image5 X)) (hdom0 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2)]) i ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2), n]) i ≠ 0) (hdom2 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [n, (n + 2)]) i ≠ 0) :
    (score template_image0 template_image1 template_image2 template_image3 template_image4 template_image5 ((Tensor.replicate c) * X)) < (score other_image0 other_image1 other_image2 other_image3 other_image4 other_image5 ((Tensor.replicate c) * X)) := by
  rw [score_scale, score_scale]
  exact mul_lt_mul_of_pos_left hyp1 (by positivity)


-- noether: score_blank stmt-hash=54f9016dc563
theorem score_blank {n : ℕ} (template_image0 : Tensor [(n + 2), (n + 2)]) (template_image1 : Tensor [(n + 2), (n + 2)]) (template_image2 : Tensor [(n + 2), (n + 2)]) (template_image3 : Tensor [(n + 2), (n + 2)]) (template_image4 : Tensor [(n + 2), (n + 2)]) (template_image5 : Tensor [(n + 2), (n + 2)]) (X : Tensor [(n + 2), (n + 2)]) (b : ℝ) (hdom0 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2)]) i ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2), n]) i ≠ 0) (hdom2 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [n, (n + 2)]) i ≠ 0) :
    (score template_image0 template_image1 template_image2 template_image3 template_image4 template_image5 (((Tensor.replicate (0 : ℝ)) * X) + (Tensor.replicate b))) = (0 : ℝ) := by
  exact score_const _ _ _ _ _ _ X b


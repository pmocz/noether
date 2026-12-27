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

private theorem scale {n : ℕ} (a b c d e g X : Tensor [n + 2, n + 2]) (l : ℝ) :
    tiny_mnist a b c d e g (replicate l * X) = l ^ 2 * tiny_mnist a b c d e g X := by
  simp only [tiny_mnist, gradient_smul, gradient_alt2_smul, Tensor.sum, mul_apply, sub_apply,
    replicate_apply, mul_add, Finset.mul_sum]
  congr 1 <;> [skip; exact Finset.sum_congr rfl fun i _ => by ring]
  congr 1 <;> [skip; exact Finset.sum_congr rfl fun i _ => by ring]
  congr 1 <;> [skip; exact Finset.sum_congr rfl fun i _ => by ring]
  congr 1 <;> [skip; exact Finset.sum_congr rfl fun i _ => by ring]
  congr 1 <;> [skip; exact Finset.sum_congr rfl fun i _ => by ring]
  congr 1 <;> [ring; exact Finset.sum_congr rfl fun i _ => by ring]

private theorem const {n : ℕ} (a b c d e g X : Tensor [n + 2, n + 2]) (l : ℝ) :
    tiny_mnist a b c d e g (replicate 0 * X + replicate l) = 0 := by
  have h : replicate 0 * X + replicate l = replicate l := by
    funext i; simp only [add_apply, mul_apply, replicate_apply]; ring
  rw [h]
  simp [tiny_mnist, gradient_const, gradient_alt2_const, Tensor.sum]


-- noether: tiny_mnist_homogeneous2_X stmt-hash=5d45daea0385
theorem tiny_mnist_homogeneous2_X {n : ℕ} (W_image0 : Tensor [(n + 2), (n + 2)]) (W_image1 : Tensor [(n + 2), (n + 2)]) (W_image2 : Tensor [(n + 2), (n + 2)]) (W_image3 : Tensor [(n + 2), (n + 2)]) (W_image4 : Tensor [(n + 2), (n + 2)]) (W_image5 : Tensor [(n + 2), (n + 2)]) (X : Tensor [(n + 2), (n + 2)]) (_lambda : ℝ) (hdom0 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2)]) i ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2), n]) i ≠ 0) (hdom2 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [n, (n + 2)]) i ≠ 0) :
    (tiny_mnist W_image0 W_image1 W_image2 W_image3 W_image4 W_image5 ((Tensor.replicate _lambda) * X)) = ((_lambda ^ (2 : ℕ)) * (tiny_mnist W_image0 W_image1 W_image2 W_image3 W_image4 W_image5 X)) := by
  exact scale _ _ _ _ _ _ X _lambda


-- noether: tiny_mnist_invariant_X stmt-hash=c59e0cdb4c11
theorem tiny_mnist_invariant_X {n : ℕ} (W_image0 : Tensor [(n + 2), (n + 2)]) (W_image1 : Tensor [(n + 2), (n + 2)]) (W_image2 : Tensor [(n + 2), (n + 2)]) (W_image3 : Tensor [(n + 2), (n + 2)]) (W_image4 : Tensor [(n + 2), (n + 2)]) (W_image5 : Tensor [(n + 2), (n + 2)]) (X : Tensor [(n + 2), (n + 2)]) (hdom0 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2)]) i ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2), n]) i ≠ 0) (hdom2 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [n, (n + 2)]) i ≠ 0) :
    (tiny_mnist W_image0 W_image1 W_image2 W_image3 W_image4 W_image5 (Tensor.map (fun x => -x) X)) = (tiny_mnist W_image0 W_image1 W_image2 W_image3 W_image4 W_image5 X) := by
  have h : Tensor.map (fun x => -x) X = replicate (-1) * X := by
    funext i; simp only [map_apply, mul_apply, replicate_apply]; ring
  rw [h, scale]; ring


-- noether: tiny_mnist_same_digit stmt-hash=b43bd6836de5
theorem tiny_mnist_same_digit {n : ℕ} (W_image0 : Tensor [(n + 2), (n + 2)]) (W_image1 : Tensor [(n + 2), (n + 2)]) (W_image2 : Tensor [(n + 2), (n + 2)]) (W_image3 : Tensor [(n + 2), (n + 2)]) (W_image4 : Tensor [(n + 2), (n + 2)]) (W_image5 : Tensor [(n + 2), (n + 2)]) (X : Tensor [(n + 2), (n + 2)]) (W2_image0 : Tensor [(n + 2), (n + 2)]) (W2_image1 : Tensor [(n + 2), (n + 2)]) (W2_image2 : Tensor [(n + 2), (n + 2)]) (W2_image3 : Tensor [(n + 2), (n + 2)]) (W2_image4 : Tensor [(n + 2), (n + 2)]) (W2_image5 : Tensor [(n + 2), (n + 2)]) (c : ℝ) (hyp0 : c ≠ (0 : ℝ)) (hyp1 : (tiny_mnist W_image0 W_image1 W_image2 W_image3 W_image4 W_image5 X) < (tiny_mnist W2_image0 W2_image1 W2_image2 W2_image3 W2_image4 W2_image5 X)) (hdom0 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2)]) i ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2), n]) i ≠ 0) (hdom2 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [n, (n + 2)]) i ≠ 0) :
    (tiny_mnist W_image0 W_image1 W_image2 W_image3 W_image4 W_image5 ((Tensor.replicate c) * X)) < (tiny_mnist W2_image0 W2_image1 W2_image2 W2_image3 W2_image4 W2_image5 ((Tensor.replicate c) * X)) := by
  rw [scale, scale]
  exact mul_lt_mul_of_pos_left hyp1 (by positivity)


-- noether: tiny_mnist_blank stmt-hash=c512ddf83f7a
theorem tiny_mnist_blank {n : ℕ} (W_image0 : Tensor [(n + 2), (n + 2)]) (W_image1 : Tensor [(n + 2), (n + 2)]) (W_image2 : Tensor [(n + 2), (n + 2)]) (W_image3 : Tensor [(n + 2), (n + 2)]) (W_image4 : Tensor [(n + 2), (n + 2)]) (W_image5 : Tensor [(n + 2), (n + 2)]) (X : Tensor [(n + 2), (n + 2)]) (b : ℝ) (hdom0 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2)]) i ≠ 0) (hdom1 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [(n + 2), n]) i ≠ 0) (hdom2 : ∀ i, ((Tensor.replicate (1 : ℝ)) : Tensor [n, (n + 2)]) i ≠ 0) :
    (tiny_mnist W_image0 W_image1 W_image2 W_image3 W_image4 W_image5 (((Tensor.replicate (0 : ℝ)) * X) + (Tensor.replicate b))) = (0 : ℝ) := by
  exact const _ _ _ _ _ _ X b


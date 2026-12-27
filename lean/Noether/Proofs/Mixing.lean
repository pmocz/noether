import Noether
import Noether.Generated.Mixing

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: mixing_homogeneous1_du stmt-hash=3f947118917d
theorem mixing_homogeneous1_du {h n : ℕ} (theta_a : Tensor [h]) (theta_b : Tensor [h]) (theta_c : Tensor [h]) (theta_out : Tensor [h]) (du : Tensor [n]) (_lambda : ℝ) (hyp0 : _lambda > (0 : ℝ)) :
    ((mixing theta_a theta_b theta_c theta_out ((Tensor.replicate _lambda) * du)) : Tensor [n]) = (((Tensor.replicate _lambda) * (mixing theta_a theta_b theta_c theta_out du)) : Tensor [n]) := by
  have hab : ∀ x : ℝ, _lambda * |x| = |_lambda * x| := fun x => by
    rw [abs_mul, abs_of_pos hyp0]
  funext i
  simp only [mixing, map_apply, map₂_apply, mul_apply, add_apply, sub_apply, replicate_apply,
    cols_apply, rows_apply, roll, transpose, matvec]
  rw [hab, Finset.mul_sum]
  congr 1
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [← mul_sub, ← hab, ← mul_assoc _lambda (max _ _), mul_max_of_nonneg _ _ hyp0.le, mul_zero]
  congr 2
  ring


-- noether: mixing_equivariant_du stmt-hash=c5e5b595f980
theorem mixing_equivariant_du {h n : ℕ} (theta_a : Tensor [h]) (theta_b : Tensor [h]) (theta_c : Tensor [h]) (theta_out : Tensor [h]) (du : Tensor [n]) :
    ((mixing theta_a theta_b theta_c theta_out (Tensor.roll du (1 : ℤ))) : Tensor [n]) = ((Tensor.roll (mixing theta_a theta_b theta_c theta_out du) (1 : ℤ)) : Tensor [n]) := by
  funext i
  have e : ∀ j : ℤ, (du.roll 1).roll j = (du.roll j).roll 1 := fun j => by
    rw [roll_roll, roll_roll, add_comm]
  simp only [mixing, e]
  rfl


-- noether: mixing_mirror stmt-hash=9a9008ad36d5
theorem mixing_mirror {h n : ℕ} (theta_a : Tensor [h]) (theta_b : Tensor [h]) (theta_c : Tensor [h]) (theta_out : Tensor [h]) (du : Tensor [n]) :
    ((mixing theta_a theta_b theta_c theta_out (Tensor.rev du)) : Tensor [n]) = ((Tensor.rev (mixing theta_a theta_b theta_c theta_out du)) : Tensor [n]) := by
  funext i
  have e1 : (du.rev).roll 1 = (du.roll (-1)).rev := by rw [rev_roll]; norm_num
  have e2 : (du.rev).roll (-1) = (du.roll 1).rev := by rw [rev_roll]
  simp only [mixing, e1, e2]
  simp only [map_apply, map₂_apply, mul_apply, add_apply, sub_apply, replicate_apply,
    cols_apply, rows_apply, rev, transpose, matvec]
  congr 1
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [add_comm (du.roll (-1) _) (du.roll 1 _), abs_sub_comm (du.roll 1 _) (du.roll (-1) _)]


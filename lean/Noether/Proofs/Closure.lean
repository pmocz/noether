import Noether
import Noether.Generated.Closure

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: closure_dissipative_u stmt-hash=87dfa1d1f134
theorem closure_dissipative_u {h n : ℕ} (theta_a : Tensor [h]) (theta_b : Tensor [h]) (theta_c : Tensor [h]) (theta_out : Tensor [h]) (u : Tensor [n]) (inv_dx : ℝ) (hyp0 : inv_dx ≥ (0 : ℝ)) :
    (Tensor.sum (u * (closure theta_a theta_b theta_c theta_out u inv_dx))) ≤ (0 : ℝ) := by
  have hm := Spec.Mixing.mixing_nonneg theta_a theta_b theta_c theta_out (u.roll (-1) - u)
  simp only [closure]
  generalize mixing theta_a theta_b theta_c theta_out (u.roll (-1) - u) = m at hm ⊢
  have hs : (u * (m * (u.roll (-1) - u)).roll 1).sum
      = (u.roll (-1) * (m * (u.roll (-1) - u))).sum := by
    rw [mul_comm, sum_roll_mul, mul_comm]
  have key : (u * (replicate inv_dx * (m * (u.roll (-1) - u) - (m * (u.roll (-1) - u)).roll 1))).sum
      = -(inv_dx * (m * ((u.roll (-1) - u) * (u.roll (-1) - u))).sum) := by
    have h1 : (u * (replicate inv_dx * (m * (u.roll (-1) - u) - (m * (u.roll (-1) - u)).roll 1))).sum
        = inv_dx * ((u * (m * (u.roll (-1) - u))).sum
          - (u * (m * (u.roll (-1) - u)).roll 1).sum) := by
      rw [← sum_sub, ← sum_replicate_mul]
      congr 1
      ring
    rw [h1, hs, ← sum_sub, ← mul_neg, ← sum_neg]
    congr 2
    ring
  rw [key]
  have h2 : 0 ≤ (m * ((u.roll (-1) - u) * (u.roll (-1) - u))).sum :=
    sum_nonneg fun i => mul_nonneg (hm i) (mul_self_nonneg _)
  have := mul_nonneg hyp0 h2
  linarith


-- noether: closure_equivariant_u stmt-hash=516449b2054d
theorem closure_equivariant_u {h n : ℕ} (theta_a : Tensor [h]) (theta_b : Tensor [h]) (theta_c : Tensor [h]) (theta_out : Tensor [h]) (u : Tensor [n]) (inv_dx : ℝ) (hyp0 : inv_dx ≥ (0 : ℝ)) :
    ((closure theta_a theta_b theta_c theta_out (Tensor.map (fun x => -x) (Tensor.rev u)) inv_dx) : Tensor [n]) = ((Tensor.map (fun x => -x) (Tensor.rev (closure theta_a theta_b theta_c theta_out u inv_dx))) : Tensor [n]) := by
  have hd : (map (fun x => -x) u.rev).roll (-1) - map (fun x => -x) u.rev
      = ((u.roll (-1) - u).roll 1).rev := by
    have e : (u.roll (-1)).roll 1 = u := by rw [roll_roll]; simp
    rw [roll_sub, e, rev_sub, rev_roll]
    funext i
    simp [roll]
    ring
  simp only [closure]
  rw [hd, Spec.Mixing.mixing_mirror, Spec.Mixing.mixing_equivariant_du]
  generalize mixing theta_a theta_b theta_c theta_out (u.roll (-1) - u) = m
  generalize u.roll (-1) - u = d
  have e2 : ((m.roll 1).rev * (d.roll 1).rev).roll 1 = (m * d).rev := by
    rw [← rev_mul, ← roll_mul]
    have := rev_roll ((m * d).roll 1) (-1)
    rw [roll_roll] at this
    simpa using this.symm
  rw [e2]
  funext i
  simp [roll, rev]
  ring


-- noether: closure_homogeneous2_u stmt-hash=8579f23e2cfa
theorem closure_homogeneous2_u {h n : ℕ} (theta_a : Tensor [h]) (theta_b : Tensor [h]) (theta_c : Tensor [h]) (theta_out : Tensor [h]) (u : Tensor [n]) (inv_dx : ℝ) (_lambda : ℝ) (hyp0 : inv_dx ≥ (0 : ℝ)) (hyp1 : _lambda > (0 : ℝ)) :
    ((closure theta_a theta_b theta_c theta_out ((Tensor.replicate _lambda) * u) inv_dx) : Tensor [n]) = (((Tensor.replicate (_lambda ^ (2 : ℕ))) * (closure theta_a theta_b theta_c theta_out u inv_dx)) : Tensor [n]) := by
  have hd : (replicate _lambda * u).roll (-1) - replicate _lambda * u
      = replicate _lambda * (u.roll (-1) - u) := by
    funext i
    simp [roll]
    ring
  simp only [closure]
  rw [hd, Spec.Mixing.mixing_homogeneous1_du _ _ _ _ _ _ hyp1]
  funext i
  simp [roll]
  ring


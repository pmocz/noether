import Noether
import Noether.Generated.LesRhs

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: les_rhs_dissipative_u stmt-hash=5f9ffcfadbfc
theorem les_rhs_dissipative_u {h n : ℕ} (theta_a : Tensor [h]) (theta_b : Tensor [h]) (theta_c : Tensor [h]) (theta_out : Tensor [h]) (u : Tensor [n]) (inv_dx : ℝ) (nu : ℝ) (hyp0 : inv_dx ≥ (0 : ℝ)) (hyp1 : nu ≥ (0 : ℝ)) :
    (Tensor.sum (u * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) ≤ (0 : ℝ) := by
  have hc := Spec.Closure.closure_dissipative_u theta_a theta_b theta_c theta_out u inv_dx hyp0
  simp only [les_rhs]
  generalize closure theta_a theta_b theta_c theta_out u inv_dx = c at hc ⊢
  generalize (0.16666666666666666 : ℝ) = s
  generalize hr : u.roll (-1) = r
  have hu : u = r.roll 1 := by rw [← hr, roll_roll]; simp
  generalize hF : replicate s * (map (fun x => x ^ 2) u + u * r + map (fun x => x ^ 2) r)
    - replicate (nu * inv_dx) * (r - u) = F
  have h1 : (u * (c - replicate inv_dx * (F - F.roll 1))).sum
      = (u * c).sum - inv_dx * ((u * F).sum - (u * F.roll 1).sum) := by
    rw [← sum_sub, ← sum_replicate_mul, ← sum_sub]
    congr 1
    ring
  have h2 : (u * F.roll 1).sum = (r * F).sum := by rw [mul_comm, sum_roll_mul, hr, mul_comm]
  have h3 : (r * r * r).sum = (u * u * u).sum := by
    rw [← sum_roll (r * r * r) 1, roll_mul, roll_mul, ← hu]
  have h4 : (r * F).sum - (u * F).sum
      = s * ((r * r * r).sum - (u * u * u).sum) - nu * inv_dx * ((r - u) * (r - u)).sum := by
    rw [← sum_sub, ← sum_sub, ← sum_replicate_mul, ← sum_replicate_mul, ← sum_sub, ← hF]
    congr 1
    funext i
    simp only [mul_apply, sub_apply, add_apply, replicate_apply, map_apply]
    ring
  have h5 : 0 ≤ ((r - u) * (r - u)).sum := sum_nonneg fun i => mul_self_nonneg _
  have h6 := mul_nonneg hyp0 (mul_nonneg (mul_nonneg hyp1 hyp0) h5)
  rw [h1, h2]
  rw [h3, sub_self, mul_zero, zero_sub] at h4
  have h7 : inv_dx * ((u * F).sum - (r * F).sum)
      = inv_dx * (nu * inv_dx * ((r - u) * (r - u)).sum) := by
    congr 1
    linarith
  rw [h7]
  linarith


-- noether: les_rhs_galilean_covariant stmt-hash=2c7e572c61e3
theorem les_rhs_galilean_covariant {h n : ℕ} (theta_a : Tensor [h]) (theta_b : Tensor [h]) (theta_c : Tensor [h]) (theta_out : Tensor [h]) (u : Tensor [n]) (inv_dx : ℝ) (nu : ℝ) (boost : ℝ) (hyp0 : inv_dx ≥ (0 : ℝ)) (hyp1 : nu ≥ (0 : ℝ)) :
    ((les_rhs theta_a theta_b theta_c theta_out (u + (Tensor.replicate boost)) inv_dx nu) : Tensor [n]) = (((les_rhs theta_a theta_b theta_c theta_out u inv_dx nu) - ((Tensor.replicate ((0.16666666666666666 : ℝ) * (((3 : ℝ) * boost) * inv_dx))) * ((Tensor.roll u (-1 : ℤ)) - (Tensor.roll u (1 : ℤ))))) : Tensor [n]) := by
  have e : (u.roll (-1)).roll 1 = u := by rw [roll_roll]; simp
  have e' : ∀ i, u (rollPerm n (-1) (rollPerm n 1 i.1), i.2) = u i :=
    congrFun e
  simp only [les_rhs, Spec.Closure.closure_galilean_invariant _ _ _ _ _ _ _ hyp0]
  funext i
  simp only [mul_apply, sub_apply, add_apply, replicate_apply, map_apply, roll, e']
  ring


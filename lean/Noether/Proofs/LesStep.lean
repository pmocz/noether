import Noether
import Noether.Generated.LesStep

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: les_step_energy_never_grows stmt-hash=e875791dd56a
theorem les_step_energy_never_grows {h n : ℕ} (theta_a : Tensor [h]) (theta_b : Tensor [h]) (theta_c : Tensor [h]) (theta_out : Tensor [h]) (u : Tensor [n]) (inv_dx : ℝ) (nu : ℝ) (dt : ℝ) (hyp0 : inv_dx ≥ (0 : ℝ)) (hyp1 : nu ≥ (0 : ℝ)) (hyp2 : dt ≥ (0 : ℝ)) :
    (Tensor.sum ((u + ((Tensor.replicate (dt * (if ((decide ((Noether.customRoot 0x70ad4f649828aee6 ((Tensor.sum ((les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu) * (les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu))), (Tensor.sum ((les_rhs theta_a theta_b theta_c theta_out u inv_dx nu) * (les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu)))) (0 : ℝ)) ≥ (0 : ℝ))) && (decide (((Noether.customRoot 0x70ad4f649828aee6 ((Tensor.sum ((les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu) * (les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu))), (Tensor.sum ((les_rhs theta_a theta_b theta_c theta_out u inv_dx nu) * (les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu)))) (0 : ℝ)) * (Tensor.sum ((les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu) * (les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu)))) ≤ (Tensor.sum ((les_rhs theta_a theta_b theta_c theta_out u inv_dx nu) * (les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu)))))) then (Noether.customRoot 0x70ad4f649828aee6 ((Tensor.sum ((les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu) * (les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu))), (Tensor.sum ((les_rhs theta_a theta_b theta_c theta_out u inv_dx nu) * (les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu)))) (0 : ℝ)) else (0 : ℝ)))) * (les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu))) * (u + ((Tensor.replicate (dt * (if ((decide ((Noether.customRoot 0x70ad4f649828aee6 ((Tensor.sum ((les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu) * (les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu))), (Tensor.sum ((les_rhs theta_a theta_b theta_c theta_out u inv_dx nu) * (les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu)))) (0 : ℝ)) ≥ (0 : ℝ))) && (decide (((Noether.customRoot 0x70ad4f649828aee6 ((Tensor.sum ((les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu) * (les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu))), (Tensor.sum ((les_rhs theta_a theta_b theta_c theta_out u inv_dx nu) * (les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu)))) (0 : ℝ)) * (Tensor.sum ((les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu) * (les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu)))) ≤ (Tensor.sum ((les_rhs theta_a theta_b theta_c theta_out u inv_dx nu) * (les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu)))))) then (Noether.customRoot 0x70ad4f649828aee6 ((Tensor.sum ((les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu) * (les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu))), (Tensor.sum ((les_rhs theta_a theta_b theta_c theta_out u inv_dx nu) * (les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu)))) (0 : ℝ)) else (0 : ℝ)))) * (les_rhs theta_a theta_b theta_c theta_out (u + ((Tensor.replicate ((0.5 : ℝ) * dt)) * (les_rhs theta_a theta_b theta_c theta_out u inv_dx nu))) inv_dx nu))))) ≤ (Tensor.sum (u * u)) := by
  have core : ∀ (v k1 k2 : Tensor [n]) (g : ℝ),
      ((v + replicate ((0.5 : ℝ) * dt) * k1) * k2).sum ≤ 0 → 0 ≤ g →
      g * (k2 * k2).sum ≤ (k1 * k2).sum →
      ((v + replicate (dt * g) * k2) * (v + replicate (dt * g) * k2)).sum ≤ (v * v).sum := by
    intro v k1 k2 g hd hg hle
    have e1 : ((v + replicate ((0.5 : ℝ) * dt) * k1) * k2).sum
        = (v * k2).sum + 0.5 * dt * (k1 * k2).sum := by
      rw [add_mul, sum_add, mul_assoc, sum_replicate_mul]
    have e2 : ((v + replicate (dt * g) * k2) * (v + replicate (dt * g) * k2)).sum
        = (v * v).sum + 2 * (dt * g) * (v * k2).sum + (dt * g) ^ 2 * (k2 * k2).sum := by
      rw [← sum_replicate_mul, ← sum_replicate_mul, ← sum_add, ← sum_add]
      congr 1
      funext i
      simp only [mul_apply, add_apply, replicate_apply]
      ring
    rw [e1] at hd
    rw [e2]
    have h1 := mul_nonneg (mul_nonneg hyp2 hg) (neg_nonneg.2 hd)
    have h2 := mul_nonneg (mul_nonneg (mul_nonneg hyp2 hyp2) hg) (sub_nonneg.2 hle)
    nlinarith
  have hd := Spec.LesRhs.les_rhs_dissipative_u theta_a theta_b theta_c theta_out
    (u + replicate ((0.5 : ℝ) * dt) * les_rhs theta_a theta_b theta_c theta_out u inv_dx nu)
    inv_dx nu hyp0 hyp1
  generalize les_rhs theta_a theta_b theta_c theta_out u inv_dx nu = k1 at hd ⊢
  generalize les_rhs theta_a theta_b theta_c theta_out
    (u + replicate ((0.5 : ℝ) * dt) * k1) inv_dx nu = k2 at hd ⊢
  generalize Noether.customRoot _ _ _ = g
  split
  · next h =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    exact core u k1 k2 g hd h.1 h.2
  · have h0 : replicate (dt * 0) * k2 = 0 := by
      funext i
      simp
    rw [h0, add_zero]


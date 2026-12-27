import Noether
import Noether.Generated.LesRun

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: les_run_energy_never_grows stmt-hash=09b83ddc13f8
theorem les_run_energy_never_grows {h n : ℕ} (theta_a : Tensor [h]) (theta_b : Tensor [h]) (theta_c : Tensor [h]) (theta_out : Tensor [h]) (u : Tensor [n]) (inv_dx : ℝ) (nu : ℝ) (dt : ℝ) (t_end : ℝ) (max_steps : ℝ) (hyp0 : inv_dx ≥ (0 : ℝ)) (hyp1 : nu ≥ (0 : ℝ)) (hyp2 : dt ≥ (0 : ℝ)) :
    (Tensor.sum ((les_run theta_a theta_b theta_c theta_out u inv_dx nu dt t_end max_steps) * (les_run theta_a theta_b theta_c theta_out u inv_dx nu dt t_end max_steps))) ≤ (Tensor.sum (u * u)) := by
  have core : ∀ (v k1 k2 : Tensor [n]) (g dt : ℝ), 0 ≤ dt →
      ((v + replicate ((0.5 : ℝ) * dt) * k1) * k2).sum ≤ 0 → 0 ≤ g →
      g * (k2 * k2).sum ≤ (k1 * k2).sum →
      ((v + replicate (dt * g) * k2) * (v + replicate (dt * g) * k2)).sum ≤ (v * v).sum := by
    intro v k1 k2 g dt hyp2 hd hg hle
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
  simp only [les_run]
  refine (whileLoop_invariant
    (P := fun c : Tensor [n] × ℝ × ℝ × ℝ => (c.1 * c.1).sum ≤ (u * u).sum ∧ 0 ≤ c.2.2.1)
    (fun c hc => ⟨le_trans ?_ hc.1, ?_⟩) ⟨le_rfl, hyp2⟩).1
  · obtain ⟨v, t, s, i⟩ := c
    have hs : 0 ≤ s := hc.2
    have hd := Spec.LesRhs.les_rhs_dissipative_u theta_a theta_b theta_c theta_out
      (v + replicate ((0.5 : ℝ) * s) * les_rhs theta_a theta_b theta_c theta_out v inv_dx nu)
      inv_dx nu hyp0 hyp1
    simp only [les_run_body]
    generalize les_rhs theta_a theta_b theta_c theta_out v inv_dx nu = k1 at hd ⊢
    generalize les_rhs theta_a theta_b theta_c theta_out
      (v + replicate ((0.5 : ℝ) * s) * k1) inv_dx nu = k2 at hd ⊢
    generalize Noether.customRoot _ _ _ = g
    split
    · next h =>
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      exact core v k1 k2 g s hs hd h.1 h.2
    · have h0 : replicate (s * 0) * k2 = 0 := by
        funext i
        simp
      rw [h0, add_zero]
  · have hs := hc.2
    simp only [les_run_body]
    generalize c.2.2.1 = s at hs ⊢
    split_ifs
    all_goals first
      | positivity
      | exact le_min hyp2 (by positivity)


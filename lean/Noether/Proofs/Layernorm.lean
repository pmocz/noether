import Noether
import Noether.Generated.Layernorm

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: layernorm_scale_invariant_without_eps stmt-hash=071cbca6a66d
theorem layernorm_scale_invariant_without_eps {n : ℕ} (x : Tensor [n]) (eps : ℝ) (c : ℝ) (hyp0 : eps = (0 : ℝ)) (hyp1 : c > (0 : ℝ)) (hdom0 : ((Real.sqrt ((max (0 : ℝ) ((Tensor.mean (Tensor.map (fun x => x ^ (2 : ℕ)) ((Tensor.replicate c) * x))) - ((Tensor.mean ((Tensor.replicate c) * x)) ^ (2 : ℕ)))) + eps))) ≠ 0) (hdom1 : (((max (0 : ℝ) ((Tensor.mean (Tensor.map (fun x => x ^ (2 : ℕ)) ((Tensor.replicate c) * x))) - ((Tensor.mean ((Tensor.replicate c) * x)) ^ (2 : ℕ)))) + eps)) ≥ 0) (hdom2 : ((Real.sqrt ((max (0 : ℝ) ((Tensor.mean (Tensor.map (fun x => x ^ (2 : ℕ)) x)) - ((Tensor.mean x) ^ (2 : ℕ)))) + eps))) ≠ 0) (hdom3 : (((max (0 : ℝ) ((Tensor.mean (Tensor.map (fun x => x ^ (2 : ℕ)) x)) - ((Tensor.mean x) ^ (2 : ℕ)))) + eps)) ≥ 0) :
    (((((Tensor.replicate c) * x) - (Tensor.replicate (Tensor.mean ((Tensor.replicate c) * x)))) * (Tensor.replicate ((1 : ℝ) / (Real.sqrt ((max (0 : ℝ) ((Tensor.mean (Tensor.map (fun x => x ^ (2 : ℕ)) ((Tensor.replicate c) * x))) - ((Tensor.mean ((Tensor.replicate c) * x)) ^ (2 : ℕ)))) + eps))))) : Tensor [n]) = (((x - (Tensor.replicate (Tensor.mean x))) * (Tensor.replicate ((1 : ℝ) / (Real.sqrt ((max (0 : ℝ) ((Tensor.mean (Tensor.map (fun x => x ^ (2 : ℕ)) x)) - ((Tensor.mean x) ^ (2 : ℕ)))) + eps))))) : Tensor [n]) := by
  subst hyp0
  simp only [noether_simp]
  have hw := Tensor.var_nonneg x
  set w := (Tensor.map (fun x => x ^ 2) x).mean - x.mean ^ 2
  rw [max_eq_right (by positivity), add_zero, add_zero, Real.sqrt_mul (sq_nonneg c),
    Real.sqrt_sq hyp1.le]
  ext i
  simp only [Tensor.mul_apply, Tensor.replicate_apply]
  rcases eq_or_ne (Real.sqrt w) 0 with h | h
  · simp [h]
  · field_simp


-- noether: layernorm_mean_square_at_most_one stmt-hash=e8573cfbe492
theorem layernorm_mean_square_at_most_one {n : ℕ} (x : Tensor [n]) (eps : ℝ) (c : ℝ) (hyp0 : eps > (0 : ℝ)) (hdom0 : ((Real.sqrt ((max (0 : ℝ) ((Tensor.mean (Tensor.map (fun x => x ^ (2 : ℕ)) x)) - ((Tensor.mean x) ^ (2 : ℕ)))) + eps))) ≠ 0) (hdom1 : (((max (0 : ℝ) ((Tensor.mean (Tensor.map (fun x => x ^ (2 : ℕ)) x)) - ((Tensor.mean x) ^ (2 : ℕ)))) + eps)) ≥ 0) :
    (Tensor.mean (((x - (Tensor.replicate (Tensor.mean x))) * (Tensor.replicate ((1 : ℝ) / (Real.sqrt ((max (0 : ℝ) ((Tensor.mean (Tensor.map (fun x => x ^ (2 : ℕ)) x)) - ((Tensor.mean x) ^ (2 : ℕ)))) + eps))))) * ((x - (Tensor.replicate (Tensor.mean x))) * (Tensor.replicate ((1 : ℝ) / (Real.sqrt ((max (0 : ℝ) ((Tensor.mean (Tensor.map (fun x => x ^ (2 : ℕ)) x)) - ((Tensor.mean x) ^ (2 : ℕ)))) + eps))))))) ≤ (1 : ℝ) := by
  simp only [noether_simp]
  have hw := Tensor.var_nonneg x
  set w := (Tensor.map (fun x => x ^ 2) x).mean - x.mean ^ 2 with hw_def
  set k := 1 / Real.sqrt (w + eps)
  have hk : k ^ 2 = 1 / (w + eps) := by
    simp only [k, div_pow, one_pow, Real.sq_sqrt (by linarith : 0 ≤ w + eps)]
  have e : (x - Tensor.replicate x.mean) * Tensor.replicate k *
      ((x - Tensor.replicate x.mean) * Tensor.replicate k) =
      Tensor.replicate (k ^ 2) * Tensor.map (fun x => x ^ 2) (x - Tensor.replicate x.mean) := by
    ext i; simp only [Tensor.mul_apply, Tensor.replicate_apply, Tensor.map_apply]; ring
  rw [e, Tensor.mean_replicate_mul, Tensor.var_eq, ← hw_def, hk, one_div_mul_eq_div,
    div_le_one (by linarith)]
  linarith

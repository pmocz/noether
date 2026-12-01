import Noether
import Noether.Generated.QuarticFields

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: quartic_fields_energy_equation stmt-hash=9069afc8b57d
theorem quartic_fields_energy_equation (rho : ℝ) (t : ℝ) (cv : ℝ) (r : ℝ) (hyp0 : rho > (0 : ℝ)) (hyp1 : t > (0 : ℝ)) (hyp2 : cv > (0 : ℝ)) (hyp3 : r > (0 : ℝ)) (hdom0 : (rho) ≠ 0) (hdom1 : ((rho ^ (2 : ℕ))) ≠ 0) :
    HasDerivAt (fun rho : ℝ => (((cv * (t ^ (4 : ℕ))) * (1 : ℝ)) / rho)) (((((0.6666666865348816 : ℝ) * ((cv * (t ^ (4 : ℕ))) * (1 : ℝ))) - (t * ((0.6666666865348816 : ℝ) * ((cv * ((1 : ℝ) * ((4 : ℝ) * (t ^ (3 : ℕ))))) * (1 : ℝ))))) / (rho ^ (2 : ℕ)))) rho := by
  sorry


-- noether: quartic_fields_sound_speed stmt-hash=1455eca2efaf
theorem quartic_fields_sound_speed (rho : ℝ) (t : ℝ) (cv : ℝ) (r : ℝ) (hyp0 : rho > (0 : ℝ)) (hyp1 : t > (0 : ℝ)) (hyp2 : cv > (0 : ℝ)) (hyp3 : r > (0 : ℝ)) (hdom0 : (rho) ≠ 0) (hdom1 : ((rho * ((((4 : ℝ) * cv) * (t ^ (3 : ℕ))) * (1 : ℝ)))) ≠ 0) :
    (((1.6666666269302368 : ℝ) * ((0.6666666865348816 : ℝ) * ((cv * (t ^ (4 : ℕ))) * (1 : ℝ)))) / rho) = ((0 : ℝ) + ((t * (((0.6666666865348816 : ℝ) * ((cv * ((1 : ℝ) * ((4 : ℝ) * (t ^ (3 : ℕ))))) * (1 : ℝ))) ^ (2 : ℕ))) / (rho * ((((4 : ℝ) * cv) * (t ^ (3 : ℕ))) * (1 : ℝ))))) := by
  sorry


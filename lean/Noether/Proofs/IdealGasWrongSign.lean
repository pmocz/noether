import Noether
import Noether.Generated.IdealGasWrongSign

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: ideal_gas_wrong_sign_entropy_is_minus_df_dt stmt-hash=e29e727319ba
theorem ideal_gas_wrong_sign_entropy_is_minus_df_dt (rho : ℝ) (t : ℝ) (cv : ℝ) (r : ℝ) (hyp0 : rho > (0 : ℝ)) (hyp1 : t > (0 : ℝ)) (hyp2 : cv > (0 : ℝ)) (hyp3 : r > (0 : ℝ)) (hdom0 : (t) > 0) (hdom1 : (rho) > 0) :
    HasDerivAt (fun t : ℝ => (((cv * t) * ((1 : ℝ) - (Real.log t))) + ((r * t) * (Real.log rho)))) (((fun x => -x) ((cv * (Real.log t)) + (r * (Real.log rho))))) t := by
  sorry


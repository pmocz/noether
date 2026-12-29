import Noether
import Noether.Generated.Decode

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

/-- The points' distances from `(x, y)`, on the slanted and widened page. -/
private noncomputable def distances {k : ℕ} (x y : ℝ) (qx qy : Tensor [k + 1]) (a h : ℝ) :
    Tensor [k + 1] :=
  let u : Tensor [k + 1] := replicate ((x + y * (a * 0.17 + 0.1)) * (1 + h * 0.08)) - qx
  let v : Tensor [k + 1] := replicate y - qy
  Tensor.map Real.sqrt (u * u + v * v)

private theorem ink_eq {k : ℕ} (x y : ℝ) (qx qy : Tensor [k + 1]) (a h w : ℝ) :
    ink x y qx qy a h w = min 1 (max 0 (2 + w / 4 - (distances x y qx qy a h).minimum)) := rfl

private theorem distances_apply {k : ℕ} (x y : ℝ) (qx qy : Tensor [k + 1]) (a h : ℝ) (i : Idx [k + 1]) :
    distances x y qx qy a h i = Real.sqrt
      (((x + y * (a * 0.17 + 0.1)) * (1 + h * 0.08) - qx i)
          * ((x + y * (a * 0.17 + 0.1)) * (1 + h * 0.08) - qx i)
        + (y - qy i) * (y - qy i)) := rfl

private theorem minimum_rev {n : ℕ} (t : Tensor [n]) : t.rev.minimum = t.minimum :=
  Equiv.iInf_comp (g := t) ((revPerm n).prodCongr (Equiv.refl Unit))

private theorem ink_turned {k : ℕ} (x y : ℝ) (qx qy : Tensor [k + 1]) (a h w : ℝ) :
    ink (-x) (-y) (-qx) (-qy) a h w = ink x y qx qy a h w := by
  have : distances (-x) (-y) (-qx) (-qy) a h = distances x y qx qy a h := by
    funext i
    rw [distances_apply, distances_apply, neg_apply, neg_apply]
    congr 1; ring
  rw [ink_eq, ink_eq, this]

private theorem ink_backwards {k : ℕ} (x y : ℝ) (qx qy : Tensor [k + 1]) (a h w : ℝ) :
    ink x y qx.rev qy.rev a h w = ink x y qx qy a h w := by
  have : distances x y qx.rev qy.rev a h = (distances x y qx qy a h).rev := rfl
  rw [ink_eq, ink_eq, this, minimum_rev]

/-- A knot's place: its grid position, and its offset. -/
private noncomputable def knot {m : ℕ} (p u : Tensor [m]) : Tensor [m] :=
  replicate 2.1 * p + replicate 0.42 * u

private theorem decode_eq {k m : ℕ} (x y : ℝ) (zoom : Tensor [k + 1, m]) (px py ux uy : Tensor [m])
    (a h w : ℝ) :
    decode x y zoom px py ux uy a h w
      = ink x y (zoom.matvec (knot px ux)) (zoom.matvec (knot py uy)) a h w := rfl

private theorem knot_neg {m : ℕ} (p u : Tensor [m]) : knot (-p) (-u) = -knot p u := by
  funext i
  simp only [knot, add_apply, mul_apply, neg_apply, replicate_apply]
  ring

private theorem matvec_neg {k m : ℕ} (z : Tensor [k, m]) (v : Tensor [m]) :
    z.matvec (-v) = -z.matvec v := by
  funext i
  simp only [Tensor.matvec, neg_apply, mul_neg, Finset.sum_neg_distrib]

private theorem matvec_rev {k m : ℕ} (z : Tensor [k, m]) (v : Tensor [m])
    (hz : z.rev0 = Tensor.transpose (Tensor.rev0 (Tensor.transpose z))) :
    z.matvec v.rev = (z.matvec v).rev := by
  funext i
  have h : ∀ j : Fin m, z (revPerm k i.1, j, ()) = z (i.1, revPerm m j, ()) := fun j =>
    congrFun hz (i.1, j, ())
  simp only [Tensor.matvec, Tensor.rev, h]
  refine Fintype.sum_equiv (revPerm m) _ _ fun j => ?_
  rw [revPerm_revPerm]

-- noether: decode_turned_digit stmt-hash=dc3362ece902
theorem decode_turned_digit {k m : ℕ} (x : ℝ) (y : ℝ) (zoom : Tensor [(k + 1), m]) (px : Tensor [m]) (py : Tensor [m]) (ux : Tensor [m]) (uy : Tensor [m]) (a : ℝ) (h : ℝ) (w : ℝ) (hdom0 : ((4 : ℝ)) ≠ 0) (hdom1 : ∀ i, (((((Tensor.replicate ((((fun x => -x) x) + (((fun x => -x) y) * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - (Tensor.matvec zoom (((Tensor.replicate (2.1 : ℝ)) * (Tensor.map (fun x => -x) px)) + ((Tensor.replicate (0.42 : ℝ)) * (Tensor.map (fun x => -x) ux))))) * ((Tensor.replicate ((((fun x => -x) x) + (((fun x => -x) y) * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - (Tensor.matvec zoom (((Tensor.replicate (2.1 : ℝ)) * (Tensor.map (fun x => -x) px)) + ((Tensor.replicate (0.42 : ℝ)) * (Tensor.map (fun x => -x) ux)))))) + (((Tensor.replicate ((fun x => -x) y)) - (Tensor.matvec zoom (((Tensor.replicate (2.1 : ℝ)) * (Tensor.map (fun x => -x) py)) + ((Tensor.replicate (0.42 : ℝ)) * (Tensor.map (fun x => -x) uy))))) * ((Tensor.replicate ((fun x => -x) y)) - (Tensor.matvec zoom (((Tensor.replicate (2.1 : ℝ)) * (Tensor.map (fun x => -x) py)) + ((Tensor.replicate (0.42 : ℝ)) * (Tensor.map (fun x => -x) uy))))))) : Tensor [(k + 1)]) i ≥ 0) (hdom2 : ∀ i, (((((Tensor.replicate ((x + (y * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - (Tensor.matvec zoom (((Tensor.replicate (2.1 : ℝ)) * px) + ((Tensor.replicate (0.42 : ℝ)) * ux)))) * ((Tensor.replicate ((x + (y * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - (Tensor.matvec zoom (((Tensor.replicate (2.1 : ℝ)) * px) + ((Tensor.replicate (0.42 : ℝ)) * ux))))) + (((Tensor.replicate y) - (Tensor.matvec zoom (((Tensor.replicate (2.1 : ℝ)) * py) + ((Tensor.replicate (0.42 : ℝ)) * uy)))) * ((Tensor.replicate y) - (Tensor.matvec zoom (((Tensor.replicate (2.1 : ℝ)) * py) + ((Tensor.replicate (0.42 : ℝ)) * uy)))))) : Tensor [(k + 1)]) i ≥ 0) :
    (decode ((fun x => -x) x) ((fun x => -x) y) zoom (Tensor.map (fun x => -x) px) (Tensor.map (fun x => -x) py) (Tensor.map (fun x => -x) ux) (Tensor.map (fun x => -x) uy) a h w) = (decode x y zoom px py ux uy a h w) := by
  change decode (-x) (-y) zoom (-px) (-py) (-ux) (-uy) a h w = _
  rw [decode_eq, decode_eq, knot_neg, knot_neg, matvec_neg, matvec_neg, ink_turned]

-- noether: decode_digit_drawn_backwards stmt-hash=31a66dadf074
theorem decode_digit_drawn_backwards {k m : ℕ} (x : ℝ) (y : ℝ) (zoom : Tensor [(k + 1), m]) (px : Tensor [m]) (py : Tensor [m]) (ux : Tensor [m]) (uy : Tensor [m]) (a : ℝ) (h : ℝ) (w : ℝ) (hyp0 : ((Tensor.rev0 zoom) : Tensor [(k + 1), m]) = ((Tensor.transpose (Tensor.rev0 (Tensor.transpose zoom))) : Tensor [(k + 1), m])) (hdom0 : ((4 : ℝ)) ≠ 0) (hdom1 : ∀ i, (((((Tensor.replicate ((x + (y * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - (Tensor.matvec zoom (((Tensor.replicate (2.1 : ℝ)) * (Tensor.rev px)) + ((Tensor.replicate (0.42 : ℝ)) * (Tensor.rev ux))))) * ((Tensor.replicate ((x + (y * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - (Tensor.matvec zoom (((Tensor.replicate (2.1 : ℝ)) * (Tensor.rev px)) + ((Tensor.replicate (0.42 : ℝ)) * (Tensor.rev ux)))))) + (((Tensor.replicate y) - (Tensor.matvec zoom (((Tensor.replicate (2.1 : ℝ)) * (Tensor.rev py)) + ((Tensor.replicate (0.42 : ℝ)) * (Tensor.rev uy))))) * ((Tensor.replicate y) - (Tensor.matvec zoom (((Tensor.replicate (2.1 : ℝ)) * (Tensor.rev py)) + ((Tensor.replicate (0.42 : ℝ)) * (Tensor.rev uy))))))) : Tensor [(k + 1)]) i ≥ 0) (hdom2 : ∀ i, (((((Tensor.replicate ((x + (y * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - (Tensor.matvec zoom (((Tensor.replicate (2.1 : ℝ)) * px) + ((Tensor.replicate (0.42 : ℝ)) * ux)))) * ((Tensor.replicate ((x + (y * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - (Tensor.matvec zoom (((Tensor.replicate (2.1 : ℝ)) * px) + ((Tensor.replicate (0.42 : ℝ)) * ux))))) + (((Tensor.replicate y) - (Tensor.matvec zoom (((Tensor.replicate (2.1 : ℝ)) * py) + ((Tensor.replicate (0.42 : ℝ)) * uy)))) * ((Tensor.replicate y) - (Tensor.matvec zoom (((Tensor.replicate (2.1 : ℝ)) * py) + ((Tensor.replicate (0.42 : ℝ)) * uy)))))) : Tensor [(k + 1)]) i ≥ 0) :
    (decode x y zoom (Tensor.rev px) (Tensor.rev py) (Tensor.rev ux) (Tensor.rev uy) a h w) = (decode x y zoom px py ux uy a h w) := by
  have hk : ∀ p u : Tensor [m], knot p.rev u.rev = (knot p u).rev := fun _ _ => rfl
  rw [decode_eq, decode_eq, hk, hk, matvec_rev _ _ hyp0, matvec_rev _ _ hyp0, ink_backwards]

end Noether.Generated

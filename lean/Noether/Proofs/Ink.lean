import Noether
import Noether.Generated.Ink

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

-- noether: ink_half_turn stmt-hash=20f0ef807c39
theorem ink_half_turn {k : ℕ} (x : ℝ) (y : ℝ) (qx : Tensor [(k + 1)]) (qy : Tensor [(k + 1)]) (a : ℝ) (h : ℝ) (w : ℝ) (hdom0 : ((4 : ℝ)) ≠ 0) (hdom1 : ∀ i, (((((Tensor.replicate ((((fun x => -x) x) + (((fun x => -x) y) * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - (Tensor.map (fun x => -x) qx)) * ((Tensor.replicate ((((fun x => -x) x) + (((fun x => -x) y) * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - (Tensor.map (fun x => -x) qx))) + (((Tensor.replicate ((fun x => -x) y)) - (Tensor.map (fun x => -x) qy)) * ((Tensor.replicate ((fun x => -x) y)) - (Tensor.map (fun x => -x) qy)))) : Tensor [(k + 1)]) i ≥ 0) (hdom2 : ∀ i, (((((Tensor.replicate ((x + (y * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - qx) * ((Tensor.replicate ((x + (y * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - qx)) + (((Tensor.replicate y) - qy) * ((Tensor.replicate y) - qy))) : Tensor [(k + 1)]) i ≥ 0) :
    (ink ((fun x => -x) x) ((fun x => -x) y) (Tensor.map (fun x => -x) qx) (Tensor.map (fun x => -x) qy) a h w) = (ink x y qx qy a h w) := by
  exact ink_turned x y qx qy a h w

-- noether: ink_mirror stmt-hash=daf152f117b6
theorem ink_mirror {k : ℕ} (x : ℝ) (y : ℝ) (qx : Tensor [(k + 1)]) (qy : Tensor [(k + 1)]) (a : ℝ) (h : ℝ) (w : ℝ) (hdom0 : ((4 : ℝ)) ≠ 0) (hdom1 : ∀ i, (((((Tensor.replicate ((((fun x => -x) x) + (y * (((((((fun x => -x) ((0.17 : ℝ) * a)) - (0.1 : ℝ)) - (0.1 : ℝ)) / (0.17 : ℝ)) * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - (Tensor.map (fun x => -x) qx)) * ((Tensor.replicate ((((fun x => -x) x) + (y * (((((((fun x => -x) ((0.17 : ℝ) * a)) - (0.1 : ℝ)) - (0.1 : ℝ)) / (0.17 : ℝ)) * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - (Tensor.map (fun x => -x) qx))) + (((Tensor.replicate y) - qy) * ((Tensor.replicate y) - qy))) : Tensor [(k + 1)]) i ≥ 0) (hdom2 : ((0.17 : ℝ)) ≠ 0) (hdom3 : ∀ i, (((((Tensor.replicate ((x + (y * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - qx) * ((Tensor.replicate ((x + (y * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - qx)) + (((Tensor.replicate y) - qy) * ((Tensor.replicate y) - qy))) : Tensor [(k + 1)]) i ≥ 0) :
    (ink ((fun x => -x) x) y (Tensor.map (fun x => -x) qx) qy (((((fun x => -x) ((0.17 : ℝ) * a)) - (0.1 : ℝ)) - (0.1 : ℝ)) / (0.17 : ℝ)) h w) = (ink x y qx qy a h w) := by
  rw [ink_eq, ink_eq]
  congr 4
  funext i
  rw [distances_apply, distances_apply]
  simp only [map_apply]
  congr 1
  field_simp
  ring

-- noether: ink_pan stmt-hash=78e5289236f8
theorem ink_pan {k : ℕ} (x : ℝ) (y : ℝ) (qx : Tensor [(k + 1)]) (qy : Tensor [(k + 1)]) (a : ℝ) (h : ℝ) (w : ℝ) (right : ℝ) (down : ℝ) (hdom0 : ((4 : ℝ)) ≠ 0) (hdom1 : ∀ i, (((((Tensor.replicate (((x + right) + ((y + down) * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - (qx + (Tensor.replicate ((right + (down * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))))) * ((Tensor.replicate (((x + right) + ((y + down) * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - (qx + (Tensor.replicate ((right + (down * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ)))))))) + (((Tensor.replicate (y + down)) - (qy + (Tensor.replicate down))) * ((Tensor.replicate (y + down)) - (qy + (Tensor.replicate down))))) : Tensor [(k + 1)]) i ≥ 0) (hdom2 : ∀ i, (((((Tensor.replicate ((x + (y * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - qx) * ((Tensor.replicate ((x + (y * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - qx)) + (((Tensor.replicate y) - qy) * ((Tensor.replicate y) - qy))) : Tensor [(k + 1)]) i ≥ 0) :
    (ink (x + right) (y + down) (qx + (Tensor.replicate ((right + (down * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ)))))) (qy + (Tensor.replicate down)) a h w) = (ink x y qx qy a h w) := by
  rw [ink_eq, ink_eq]
  congr 4
  funext i
  rw [distances_apply, distances_apply]
  simp only [add_apply, replicate_apply]
  congr 1
  ring

-- noether: ink_drawn_backwards stmt-hash=e6018e1da11e
theorem ink_drawn_backwards {k : ℕ} (x : ℝ) (y : ℝ) (qx : Tensor [(k + 1)]) (qy : Tensor [(k + 1)]) (a : ℝ) (h : ℝ) (w : ℝ) (hdom0 : ((4 : ℝ)) ≠ 0) (hdom1 : ∀ i, (((((Tensor.replicate ((x + (y * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - (Tensor.rev qx)) * ((Tensor.replicate ((x + (y * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - (Tensor.rev qx))) + (((Tensor.replicate y) - (Tensor.rev qy)) * ((Tensor.replicate y) - (Tensor.rev qy)))) : Tensor [(k + 1)]) i ≥ 0) (hdom2 : ∀ i, (((((Tensor.replicate ((x + (y * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - qx) * ((Tensor.replicate ((x + (y * ((a * (0.17 : ℝ)) + (0.1 : ℝ)))) * ((1 : ℝ) + (h * (0.08 : ℝ))))) - qx)) + (((Tensor.replicate y) - qy) * ((Tensor.replicate y) - qy))) : Tensor [(k + 1)]) i ≥ 0) :
    (ink x y (Tensor.rev qx) (Tensor.rev qy) a h w) = (ink x y qx qy a h w) := by
  exact ink_backwards x y qx qy a h w

end Noether.Generated

import Noether
import Noether.Generated.Santa

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

/-- One step gives the present to one child who is least happy, and to nobody else. -/
private theorem give_spec {n : ℕ} (c : Tensor [n + 1]) (x : ℝ) :
    ∃ j : Idx [n + 1], c j = c.minimum ∧
      ∀ i, santa_fair_body c x i = c i + if i = j then x else 0 := by
  classical
  obtain ⟨j₀, h₀⟩ := exists_eq_ciInf_of_finite (f := c)
  let w : Tensor [n + 1] := fun i => if c i ≤ c.minimum then (i.1.val : ℝ) else ((n + 1 : ℕ) : ℝ)
  obtain ⟨j, hj⟩ := exists_eq_ciInf_of_finite (f := w)
  have hw₀ : w j₀ = (j₀.1.val : ℝ) := ite_eq_left (le_of_eq h₀)
  have hlt : w j < ((n + 1 : ℕ) : ℝ) := by
    calc w j ≤ w j₀ := by rw [hj]; exact Tensor.minimum_le w j₀
      _ = (j₀.1.val : ℝ) := hw₀
      _ < _ := by exact_mod_cast j₀.1.isLt
  have hcj : c j ≤ c.minimum := by
    by_contra h
    have : w j = ((n + 1 : ℕ) : ℝ) := ite_eq_right h
    linarith
  have hwj : w j = (j.1.val : ℝ) := ite_eq_left hcj
  have hmin : w.minimum = (j.1.val : ℝ) := by rw [← hwj]; exact hj.symm
  refine ⟨j, le_antisymm hcj (Tensor.minimum_le c j), fun i => ?_⟩
  have hbody : santa_fair_body c x i = c i + if (i.1.val : ℝ) = w.minimum then x else 0 := by
    -- the kernel's step written out, whatever its `jnp.where` helpers are called
    have hstep : santa_fair_body c x = c + Tensor.select
        (Tensor.cmp₂ (· = ·) (Tensor.replicate (0 : ℝ) + Tensor.replicate (1 : ℝ) * Tensor.iota)
          (Tensor.replicate (Tensor.minimum (Tensor.select
            (Tensor.cmp₂ (· ≤ ·) c (Tensor.replicate c.minimum))
            (Tensor.replicate (0 : ℝ) + Tensor.replicate (1 : ℝ) * Tensor.iota)
            (Tensor.replicate ((1 : ℝ) * ((n + 1 : ℕ) : ℝ)))))))
        (Tensor.replicate x) (Tensor.replicate 0) := rfl
    have hw : Tensor.select (Tensor.cmp₂ (· ≤ ·) c (Tensor.replicate c.minimum))
        (Tensor.replicate (0 : ℝ) + Tensor.replicate (1 : ℝ) * Tensor.iota)
        (Tensor.replicate ((1 : ℝ) * ((n + 1 : ℕ) : ℝ))) = w := by
      funext k
      simp [w, Tensor.cmp₂]
    rw [hstep, hw]
    simp [Tensor.cmp₂]
  rw [hbody, hmin]
  have : ((i.1.val : ℝ) = (j.1.val : ℝ)) ↔ i = j := by
    rw [Nat.cast_inj, Fin.val_inj]
    exact ⟨fun h => Prod.ext h rfl, fun h => by rw [h]⟩
  simp only [this]

/-- Santa's invariant: if no gap exceeds `V`, giving a present worth at most `V` keeps it so. -/
private theorem gap_step {n : ℕ} {V : ℝ} (c : Tensor [n + 1]) (x : ℝ)
    (h : ∀ i k, c i ≤ c k + V) (hx : 0 ≤ x ∧ x ≤ V) :
    ∀ i k, santa_fair_body c x i ≤ santa_fair_body c x k + V := by
  obtain ⟨j, hj, hb⟩ := give_spec c x
  intro i k
  have hk : c.minimum ≤ c k := Tensor.minimum_le c k
  have hik := h i k
  rw [hb i, hb k]
  split_ifs with h₁ h₂ <;> try subst h₁
  all_goals linarith [hx.1, hx.2]

/-- Every present reaches a child: the total joy is the total of the presents. -/
private theorem total {n : ℕ} (kids : Tensor [n + 1]) : ∀ (L : ℕ) (xs : Fin L → ℝ),
    (Noether.scan (fun c x => santa_fair_body c x) (Tensor.replicate 0 * kids) L xs).sum
      = ∑ k, xs k := by
  intro L
  induction L with
  | zero => intro xs; simp [Noether.scan, Tensor.sum]
  | succ m ih =>
    intro xs
    rw [Noether.scan, Fin.sum_univ_castSucc, ← ih]
    obtain ⟨j, -, hb⟩ := give_spec
      (Noether.scan (fun c x => santa_fair_body c x) (Tensor.replicate 0 * kids) m
        fun i => xs i.castSucc) (xs (Fin.last m))
    simp only [Tensor.sum, hb, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]

private theorem gap {m n : ℕ} (kids : Tensor [n + 1]) (gifts : Tensor [m + 1]) (h0 : ∀ i, gifts i ≥ 0) :
    ∀ i k, (Noether.scan (fun c x => santa_fair_body c x) (Tensor.replicate 0 * kids)
        (m + 1) (fun k => Tensor.elem gifts k)) i ≤
      (Noether.scan (fun c x => santa_fair_body c x) (Tensor.replicate 0 * kids)
        (m + 1) (fun k => Tensor.elem gifts k)) k + gifts.maximum := by
  have hV : 0 ≤ gifts.maximum := (h0 (0, ())).trans (Tensor.le_maximum gifts _)
  exact Noether.scan_invariant_of (P := fun c : Tensor [n + 1] => ∀ i k, c i ≤ c k + gifts.maximum)
    (Q := fun x => 0 ≤ x ∧ x ≤ gifts.maximum) gap_step (fun _ _ => by simpa using hV) _ _
    (fun k => ⟨h0 _, Tensor.le_maximum gifts _⟩)

-- noether: santa_fair stmt-hash=2b3649458cd3
theorem santa_fair {m n : ℕ} (children : Tensor [(n + 1)]) (gifts : Tensor [(m + 1)]) (hyp0 : ∀ i, ((gifts : Tensor [(m + 1)]) i) ≥ (0 : ℝ)) :
    ((Tensor.maximum (Noether.scan (fun c x => santa_fair_body c x) ((Tensor.replicate (0 : ℝ)) * children) (m + 1) (fun k => Tensor.elem gifts k))) - (Tensor.minimum (Noether.scan (fun c x => santa_fair_body c x) ((Tensor.replicate (0 : ℝ)) * children) (m + 1) (fun k => Tensor.elem gifts k)))) ≤ (Tensor.maximum gifts) := by
  have : Nonempty (Idx [n + 1]) := ⟨((0 : Fin (n + 1)), ())⟩
  have hg := gap children gifts hyp0
  obtain ⟨k, hk⟩ := exists_eq_ciInf_of_finite (f := (Noether.scan (fun c x => santa_fair_body c x)
    (Tensor.replicate 0 * children) (m + 1) (fun k => Tensor.elem gifts k)))
  rw [sub_le_iff_le_add']
  refine ciSup_le fun i => (hg i k).trans_eq ?_
  rw [hk]; rfl


-- noether: santa_near_optimal stmt-hash=9a440578f3c1
theorem santa_near_optimal {m n : ℕ} (children : Tensor [(n + 1)]) (gifts : Tensor [(m + 1)]) (share : Tensor [(n + 1), (m + 1)]) (hyp0 : ∀ i, ((gifts : Tensor [(m + 1)]) i) ≥ (0 : ℝ)) (hyp1 : ((Tensor.sum0 share) : Tensor [(m + 1)]) = ((Tensor.replicate (1 : ℝ)) : Tensor [(m + 1)])) :
    (Tensor.minimum (Tensor.matvec share gifts)) ≤ ((Tensor.minimum (Noether.scan (fun c x => santa_near_optimal_body c x) ((Tensor.replicate (0 : ℝ)) * children) (m + 1) (fun k => Tensor.elem gifts k))) + (Tensor.maximum gifts)) := by
  have : Nonempty (Idx [n + 1]) := ⟨((0 : Fin (n + 1)), ())⟩
  change _ ≤ (Noether.scan (fun c x => santa_fair_body c x) (Tensor.replicate 0 * children)
    (m + 1) (fun k => Tensor.elem gifts k)).minimum + _
  have hg := gap children gifts hyp0
  have ht := total children (m + 1) (fun k => Tensor.elem gifts k)
  set joy := Noether.scan (fun c x => santa_fair_body c x) (Tensor.replicate 0 * children)
    (m + 1) (fun k => Tensor.elem gifts k)
  -- the least happy child of any allocation is at most the average ...
  have hany : (Tensor.matvec share gifts).sum = ∑ k, Tensor.elem gifts k := by
    rw [Tensor.sum_vec]
    simp only [Tensor.matvec]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← Finset.sum_mul]
    have h1 : ∑ i : Fin (n + 1), share (i, j, ()) = 1 := by
      simpa using congrFun hyp1 (j, ())
    rw [h1, one_mul]; rfl
  -- ... and Santa's happiest child, who is at least at the average, is one present above his saddest
  by_contra hlt
  push Not at hlt
  obtain ⟨k, hk⟩ := exists_eq_ciInf_of_finite (f := joy)
  have hlt' : joy.sum < (Tensor.matvec share gifts).sum := by
    refine Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun i _ => ?_
    have h1 : joy i ≤ joy.minimum + gifts.maximum := (hg i k).trans_eq (by rw [hk]; rfl)
    exact (h1.trans_lt hlt).trans_le (Tensor.minimum_le _ i)
  rw [hany, ht] at hlt'
  exact lt_irrefl _ hlt'

-- noether: santa_no_gifts_lost stmt-hash=9019d3dba3bf
theorem santa_no_gifts_lost {m n : ℕ} (children : Tensor [(n + 1)]) (gifts : Tensor [(m + 1)]) :
    (Tensor.sum (Noether.scan (fun c x => santa_no_gifts_lost_body c x) ((Tensor.replicate (0 : ℝ)) * children) (m + 1) (fun k => Tensor.elem gifts k))) = (Tensor.sum gifts) := by
  exact (total children (m + 1) _).trans (Tensor.sum_vec gifts).symm

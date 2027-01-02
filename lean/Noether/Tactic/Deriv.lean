import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Noether.Tactic.Attr
import Noether.Tensor
import Noether.Lemmas.Activation

/-!
# `noether_deriv`

Proves `HasDerivAt (fun t => e t) d t` for a rank-0 kernel by the chain rule. It unfolds the
kernel, leaves the derivative a metavariable, builds it one operation at a time with Mathlib's
`HasDerivAt` lemmas, and then shows the built derivative equals the claimed `d` by `field_simp`
and `ring1`.

Each partial operation leaves a side goal at the point: a denominator or a logarithm's argument
nonzero, a power's base nonzero. A `max`, `min` or `if` is differentiable where the point is
strictly on one side of its switch, so the lemmas below take the strict comparison there as a
side goal. `noether_side` closes these from the theorem's hypotheses. At a switch's seam the
tactic fails rather than guess.
-/

namespace Noether

open Filter Topology

variable {f g a b : ℝ → ℝ} {f' g' a' b' x : ℝ}

theorem hasDerivAt_max_of_gt (hf : HasDerivAt f f' x) (hg : HasDerivAt g g' x)
    (h : g x < f x) : HasDerivAt (fun y => max (f y) (g y)) f' x :=
  hf.congr_of_eventuallyEq <|
    (hg.continuousAt.eventually_lt hf.continuousAt h).mono fun _ hy => max_eq_left hy.le

theorem hasDerivAt_max_of_lt (hf : HasDerivAt f f' x) (hg : HasDerivAt g g' x)
    (h : f x < g x) : HasDerivAt (fun y => max (f y) (g y)) g' x :=
  hg.congr_of_eventuallyEq <|
    (hf.continuousAt.eventually_lt hg.continuousAt h).mono fun _ hy => max_eq_right hy.le

theorem hasDerivAt_min_of_lt (hf : HasDerivAt f f' x) (hg : HasDerivAt g g' x)
    (h : f x < g x) : HasDerivAt (fun y => min (f y) (g y)) f' x :=
  hf.congr_of_eventuallyEq <|
    (hf.continuousAt.eventually_lt hg.continuousAt h).mono fun _ hy => min_eq_left hy.le

theorem hasDerivAt_min_of_gt (hf : HasDerivAt f f' x) (hg : HasDerivAt g g' x)
    (h : g x < f x) : HasDerivAt (fun y => min (f y) (g y)) g' x :=
  hg.congr_of_eventuallyEq <|
    (hg.continuousAt.eventually_lt hf.continuousAt h).mono fun _ hy => min_eq_right hy.le

theorem hasDerivAt_ite_lt_pos (hf : HasDerivAt f f' x) (hg : HasDerivAt g g' x)
    (h : f x < g x) (ha : HasDerivAt a a' x) :
    HasDerivAt (fun y => if f y < g y then a y else b y) a' x :=
  ha.congr_of_eventuallyEq <|
    (hf.continuousAt.eventually_lt hg.continuousAt h).mono fun _ hy => if_pos hy

theorem hasDerivAt_ite_lt_neg (hf : HasDerivAt f f' x) (hg : HasDerivAt g g' x)
    (h : g x < f x) (hb : HasDerivAt b b' x) :
    HasDerivAt (fun y => if f y < g y then a y else b y) b' x :=
  hb.congr_of_eventuallyEq <|
    (hg.continuousAt.eventually_lt hf.continuousAt h).mono fun _ hy => if_neg (not_lt.2 hy.le)

theorem hasDerivAt_ite_le_pos (hf : HasDerivAt f f' x) (hg : HasDerivAt g g' x)
    (h : f x < g x) (ha : HasDerivAt a a' x) :
    HasDerivAt (fun y => if f y ≤ g y then a y else b y) a' x :=
  ha.congr_of_eventuallyEq <|
    (hf.continuousAt.eventually_lt hg.continuousAt h).mono fun _ hy => if_pos hy.le

theorem hasDerivAt_ite_le_neg (hf : HasDerivAt f f' x) (hg : HasDerivAt g g' x)
    (h : g x < f x) (hb : HasDerivAt b b' x) :
    HasDerivAt (fun y => if f y ≤ g y then a y else b y) b' x :=
  hb.congr_of_eventuallyEq <|
    (hg.continuousAt.eventually_lt hf.continuousAt h).mono fun _ hy => if_neg (not_le.2 hy)

/-- A side goal at the point, from the theorem's hypotheses. -/
macro "noether_side" : tactic =>
  `(tactic|
    (try beta_reduce
     first
       | assumption
       | (positivity; done)
       | (norm_num; done)
       | (linarith; done)
       | (left; positivity; done)
       | (right; norm_num; done)
       | (simp only [max_eq_left, max_eq_right, min_eq_left, min_eq_right, le_of_lt, *]; done)
       | (nlinarith; done)))

open Lean Elab Tactic Meta in
/-- One chain-rule step on a goal `HasDerivAt (fun y => body) ?d x`, chosen by `body`'s head
symbol. Trying every lemma in turn instead makes Lean unfold `Real.log` or the reals' own
arithmetic looking for a match, which runs out of heartbeats. A `max`, `min` or `if` tries
each side, and its lemma checks the strict comparison up front, so the wrong side fails at
once. Every lemma goes in by `apply` or `refine'`, never `refine`: the derivatives are implicit,
and the operands' goals must be able to fill them, which `refine`'s `?_` holes forbid. -/
elab "noether_deriv_step" : tactic => do
  let ty ← instantiateMVars (← getMainTarget)
  unless ty.isAppOf ``HasDerivAt do throwError "noether_deriv_step: not a HasDerivAt goal"
  let args := ty.getAppArgs
  -- `fun y => c * y` may have been eta-reduced to `HMul.hMul c`: read it as `c * #0`.
  let body := match args[args.size - 3]!.headBeta with
    | .lam _ _ b _ => b
    | f => mkApp f (.bvar 0)
  let run (stx : TSyntax `tactic) : TacticM Unit := evalTactic stx
  if !body.hasLooseBVars then
    run (← `(tactic| exact hasDerivAt_const _ _))
  else if body == .bvar 0 then
    run (← `(tactic| exact hasDerivAt_id' _))
  else
    match body.getAppFn.constName? with
    | some ``HAdd.hAdd => run (← `(tactic| apply HasDerivAt.fun_add))
    | some ``HSub.hSub => run (← `(tactic| apply HasDerivAt.fun_sub))
    | some ``HMul.hMul => run (← `(tactic| apply HasDerivAt.fun_mul))
    | some ``HDiv.hDiv => run (← `(tactic| apply HasDerivAt.fun_div))
    | some ``Neg.neg => run (← `(tactic| apply HasDerivAt.fun_neg))
    | some ``Real.exp => run (← `(tactic| apply HasDerivAt.exp))
    | some ``Real.sin => run (← `(tactic| apply HasDerivAt.sin))
    | some ``Real.cos => run (← `(tactic| apply HasDerivAt.cos))
    | some ``Real.log => run (← `(tactic| apply HasDerivAt.log))
    | some ``Real.sqrt => run (← `(tactic| apply HasDerivAt.sqrt))
    | some ``HPow.hPow =>
      let pargs := body.getAppArgs
      if pargs[1]!.isConstOf ``Nat then
        run (← `(tactic| apply HasDerivAt.fun_pow))
      else if pargs[5]!.hasLooseBVars then
        -- `f ^ g` with `g` varying needs `0 < f` at the point, which the kernel's domain gives
        run (← `(tactic| apply HasDerivAt.rpow))
      else
        run (← `(tactic| apply HasDerivAt.rpow_const))
    | some ``Max.max => run (← `(tactic|
        first
          | refine' Noether.hasDerivAt_max_of_gt _ _ (by noether_side)
          | refine' Noether.hasDerivAt_max_of_lt _ _ (by noether_side)))
    | some ``Min.min => run (← `(tactic|
        first
          | refine' Noether.hasDerivAt_min_of_lt _ _ (by noether_side)
          | refine' Noether.hasDerivAt_min_of_gt _ _ (by noether_side)))
    | some ``ite => run (← `(tactic|
        first
          | refine' Noether.hasDerivAt_ite_lt_pos _ _ (by noether_side) _
          | refine' Noether.hasDerivAt_ite_lt_neg _ _ (by noether_side) _
          | refine' Noether.hasDerivAt_ite_le_pos _ _ (by noether_side) _
          | refine' Noether.hasDerivAt_ite_le_neg _ _ (by noether_side) _))
    | other => throwError "noether_deriv_step: no rule for {other}"

/-- Build a derivative by the chain rule. A side goal stays a goal until the operands are
built, and `noether_side` closes it then; the `exact (0 : ℝ)` guard keeps `noether_side` off
the derivatives' metavariables, which are real numbers, not propositions. -/
macro "noether_deriv_build" : tactic =>
  `(tactic|
    (try beta_reduce
     repeat'
       first
         | noether_deriv_step
         | (fail_if_success exact (0 : ℝ)
            noether_side)))

/-- Show the built derivative is the claimed one. Switches resolve at the point first, and
`x ^ (p - 1)` becomes `x ^ p / x`, so that `field_simp` sees one atom per power. -/
macro "noether_deriv_close" : tactic =>
  `(tactic|
    (try beta_reduce
     try simp (disch := noether_side) only [max_eq_left, max_eq_right, min_eq_left,
       min_eq_right, Real.rpow_sub_one, if_pos, if_neg]
     all_goals first
       | (ring1; done)
       | (field_simp; done)
       | (field_simp; ring1; done)
       | (norm_num; done)
       | (field_simp; ring_nf; done)
       -- `((x - a) / b) ^ 2` in the kernel against `(x - a) ^ 2 / b ^ 2` in the claim
       | (simp only [div_pow, neg_div, neg_neg] at *
          field_simp
          ring_nf; done)
       -- a logistic written as `1 / (1 + exp (-x))` against one built as `exp x / (1 + exp x)`
       | (simp only [Noether.sigmoid, Real.exp_neg]
          field_simp
          ring_nf; done)))

/-- Prove `HasDerivAt (fun t => e t) d t` for a generated rank-0 kernel. -/
macro "noether_deriv" : tactic =>
  `(tactic|
    (intros
     try subst_vars
     try simp only [noether_simp, decide_eq_true_eq, Bool.and_true, Bool.true_and, Bool.or_false,
       Bool.false_or, Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_not]
     try simp (disch := (norm_num [abs_of_nonneg]; done)) only [if_pos, if_neg]
     -- `all_goals`: the normalisation may already have closed a constant function's goal.
     all_goals
       (apply HasDerivAt.congr_deriv
        · noether_deriv_build
        all_goals noether_deriv_close)))

end Noether

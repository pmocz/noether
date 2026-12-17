import Noether.Tactic.Attr
import Noether.Tactic.StepAttr
import Noether.Lemmas.Step
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# `noether_step`

Forward reasoning through a kernel's `let`s, after Aeneas's `step` tactic.

A generated kernel is a chain of `let`s, one primitive each. `noether_step` unfolds the kernel in
the goal, lifts its `let`s into the context, and walks them in order. For each `let x := v` it
applies every `@[noether_step]` spec whose subject matches `v` and whose premises it can
discharge, and records each conclusion as a hypothesis about `x`. Then it forgets `v`, so `x` is
an atom for the rest of the walk. A real-valued `x` also keeps `x = v`, which is what `linarith`
needs for a premise such as `0 ≤ 1 - 2 * k`. When the walk ends, the goal is a fact about the
kernel's result, and an assumption closes it.

Compared with `noether_nonneg`, which unfolds the kernel and decomposes the whole expression
backwards:

* a value used twice is examined once, instead of once per use after `simp` inlines it;
* the specs are a lemma set, so a primitive gains a spec by a lemma tagged `@[noether_step]`,
  not by a new case in a tactic;
* a scalar computed inside the kernel is reasoned about where it is computed, so a premise on a
  broadcast weight is already a hypothesis when the weight is used.

A spec's premise is discharged by assumption, by `Pos.nonneg` for a `Nonneg` premise, by
`positivity` or `linarith` for a comparison (both see the facts and equations recorded so far),
and by one level of specs applied backwards, for a subterm that is not a `let` of its own, such
as `replicate c` in `replicate c * u`. Before the walk, an elementwise hypothesis from `assume=`,
`∀ i, rho i > 0`, is restated as `Pos rho`. The theorems proved for a kernel that this one calls
(the `noether_spec` lemmas) are specs too, so a call to a proved kernel is one step.
-/

open Lean Meta Elab Tactic

namespace Noether.Step

/-- A comparison that `positivity` or `linarith` may close. -/
def isComparison (e : Expr) : Bool :=
  match e.getAppFn.constName? with
  | some n => n == ``LE.le || n == ``LT.lt || n == ``GE.ge || n == ``GT.gt || n == ``Ne
  | none => false

/-- Run `tac` on `g` alone; succeed only if it closes `g`. Errors are failures, never `sorry`. -/
def closes (g : MVarId) (tac : TSyntax `tactic) : TacticM Bool := do
  let s ← saveState
  try
    let gs ← Term.withoutErrToSorry <| Tactic.run g (withoutRecover (evalTactic tac))
    if gs.isEmpty then return true
    s.restore
    return false
  catch _ =>
    s.restore
    return false

/-- The specs that may apply to `v`: those indexed by its shape, then every `noether_spec`
theorem of a kernel this one calls. -/
def candidates (v : Expr) : TacticM (Array Name) := do
  let st := stepExt.getState (← getEnv)
  let found ← st.bySubject.getMatch v
  return found ++ (← labelled `noether_spec)

mutual

/-- Prove a spec's premise from the hypotheses in `g`'s context: by assumption, `Nonneg` from
`Pos`, a comparison by `positivity` or `linarith`, and, `depth` levels deep, by a spec whose
conclusion it is. The last is for a premise about a subterm that is not a `let` of its own, such
as `replicate c` in `replicate c * u`. -/
partial def discharge (g : MVarId) (depth : Nat) : TacticM Bool := do
  let ty ← instantiateMVars (← g.getType)
  if ty.hasExprMVar then return false
  if ← g.assumptionCore then return true
  if isComparison ty then
    if ← closes g (← `(tactic| first | (positivity; done) | (linarith; done))) then return true
  else if ty.isAppOf ``Noether.Tensor.Nonneg then
    let s ← saveState
    try
      let gs ← g.apply (← mkConstWithFreshMVarLevels ``Noether.Tensor.Pos.nonneg)
      if let [g'] := gs then
        if ← g'.assumptionCore then return true
    catch _ => pure ()
    s.restore
  if depth == 0 then return false
  let some subj := subject? ty | return false
  for c in ← candidates subj do
    if let some (_, prf) ← instantiate c subj (some ty) (depth - 1) then
      g.assign prf
      return true
  return false

/-- Instantiate the spec `name` at the subject `v`, and at the conclusion `expected` if one is
given, discharging its premises. Returns the conclusion and its proof, or `none` with the state
unchanged. -/
partial def instantiate (name : Name) (v : Expr) (expected : Option Expr) (depth : Nat) :
    TacticM (Option (Expr × Expr)) := do
  let s ← saveState
  try
    let lem ← mkConstWithFreshMVarLevels name
    let (mvars, binfos, concl) ← forallMetaTelescopeReducing (← inferType lem)
    let some subj := subject? concl | return none
    unless ← withReducible (isDefEq subj v) do
      s.restore
      return none
    if let some e := expected then
      unless ← withReducible (isDefEq concl e) do
        s.restore
        return none
    for m in mvars, bi in binfos do
      let g := m.mvarId!
      if ← g.isAssigned then continue
      let mty ← instantiateMVars (← inferType m)
      if bi.isInstImplicit then
        unless ← isDefEq m (← synthInstance mty) do
          s.restore
          return none
      else if ← isProp mty then
        unless ← discharge g depth do
          s.restore
          return none
      else
        -- a value the subject does not determine
        s.restore
        return none
    let prf ← instantiateMVars (mkAppN lem mvars)
    let concl ← instantiateMVars concl
    if prf.hasExprMVar || concl.hasExprMVar then
      s.restore
      return none
    return some (concl, prf)
  catch _ =>
    s.restore
    return none

end

/-- Apply the spec `name` to the `let` `x := v`. On success, return the spec's conclusion restated
about `x`, and its proof. -/
def trySpec (name : Name) (x v : Expr) : TacticM (Option (Expr × Expr)) := do
  let some (concl, prf) ← instantiate name v none 1 | return none
  let args := concl.getAppArgs
  return some (mkAppN concl.getAppFn (args.set! (args.size - 1) x), prf)

/-- Add `h : t` (proved by `prf`) to the main goal's context. -/
def addFact (h : Name) (t prf : Expr) : TacticM Unit := do
  let g ← getMainGoal
  let (_, g) ← (← g.assert h t prf).intro1P
  replaceMainGoal [g]

end Noether.Step

open Noether.Step in
/-- Step through a kernel's `let`s with the `@[noether_step]` specs, recording what each value
satisfies, and close a goal about the result. See the module docstring. -/
elab "noether_step" : tactic => withMainContext do
  let st := stepExt.getState (← getEnv)
  let tgt ← instantiateMVars (← getMainTarget)
  let some pred := tgt.getAppFn.constName?
    | throwError "noether_step: the goal is not a predicate applied to a kernel"
  unless st.predicates.contains pred do
    throwError "noether_step: no @[noether_step] spec concludes `{pred}`"
  let some subj := subject? tgt | throwError "noether_step: the goal has no subject"
  -- `assume=` states a sign elementwise, `∀ i, rho i > 0`; the specs ask for `Pos rho`
  let hyps ← withMainContext do
    return (← getLCtx).foldl (init := #[]) fun acc d =>
      if d.isImplementationDetail then acc else acc.push d.toExpr
  for h in hyps do
    for lem in [``Noether.Tensor.Pos.of_forall, ``Noether.Tensor.Nonneg.of_forall] do
      withMainContext do
        try
          let prf ← mkAppM lem #[h]
          let t ← inferType prf
          if (← findLocalDeclWithType? t).isNone then addFact `h_sign t prf
        catch _ => pure ()
  -- A subject written out inline, as a field of a kernel that returns a tuple is, has no `let`s
  -- to walk: prove it backwards instead, one spec per operation, as deep as it is.
  let backward : TacticM Unit := withMainContext do
    let g ← getMainGoal
    unless ← discharge g 12 do
      throwError "noether_step: no spec chain proves{indentExpr (← g.getType)}"
    replaceMainGoal []
  let s ← saveState
  let unfolded? ← match subj.getAppFn.constName? with
    | none => pure none
    | some kernel =>
      try
        evalTactic (← `(tactic| delta $(mkIdent kernel):ident))
        let u ← instantiateMVars (← getMainTarget)
        pure (if (subject? u).any (·.isLet) then some u else none)
      catch _ => pure none
  if unfolded?.isNone then
    s.restore
    backward
    return
  let before ← withMainContext do return (← getLCtx).getFVarIds
  evalTactic (← `(tactic| extract_lets))
  -- `clearValue` reintroduces every later local with a new id, so find the next `let` afresh
  -- each time: the processed ones are no longer `let`s.
  let nextLet : TacticM (Option FVarId) := withMainContext do
    for d in ← getLCtx do
      if d.isLet && !before.contains d.fvarId then return some d.fvarId
    return none
  while true do
    let some fv ← nextLet | break
    let (isReal, v, name) ← withMainContext do
      let d ← fv.getDecl
      return (← isDefEq (← whnfR d.type) (mkConst ``Real), d.value, d.userName)
    if isReal then
      withMainContext do
        addFact (name.appendBefore "eq_") (← mkEq (.fvar fv) v) (← mkEqRefl (.fvar fv))
    let mut k := 0
    for c in ← withMainContext (candidates v) do
      if let some (fact, prf) ← withMainContext (trySpec c (.fvar fv) v) then
        -- two specs may prove the same fact (`Nonneg.mul` and `Nonneg.replicate_mul`)
        if (← withMainContext (findLocalDeclWithType? fact)).isNone then
          withMainContext (addFact ((name.appendBefore "h_").appendIndexAfter k) fact prf)
          k := k + 1
    let g ← (← getMainGoal).clearValue fv
    replaceMainGoal [g]
  withMainContext do
    let g ← getMainGoal
    unless ← discharge g 1 do
      throwError "noether_step: no recorded fact proves{indentExpr (← g.getType)}"
    replaceMainGoal []

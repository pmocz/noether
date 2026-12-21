import Noether.Lemmas.Sum
import Noether.Lemmas.Positivity
import Noether.Scan
import Noether.Tactic.Step
import Noether.Lemmas.Energy
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# `noether_auto`

The tier-1 automation.  It normalises with the `noether_simp` set -- which holds
both the `Tensor` reduction lemmas and the equation lemmas of generated
definitions -- and then tries the standard closers.

There are five shapes of goal it knows about:

* **reduction goals** (`Conserves`): keep `roll` outside the sum so `sum_roll`
  fires, then close by `ring1`;
* **equivariance goals**: add the `noether_equiv` set, which pushes `roll`
  inward until both sides meet;
* **pointwise goals** (`Linear`, `Preserves`): `funext` down to real arithmetic
  and let `ring1`/`linarith` finish, treating `t.roll k i` as an atom;
* **sign goals through any primitive**: `noether_step` walks the kernel's `let`s forward
  with the `@[noether_step]` specs, when `noether_pos`'s backward decomposition fails;
* **loop goals**: a `Noether.iterate` in the statement means a time loop, so try
  `iterate_preserves` / `iterate_invariant` and recurse on the one-step goal.
  This is what makes a thousand-step time loop cost the same as one step.

Every alternative ends in `done`, and closers are the `1`-suffixed variants
(`ring1`, not `ring`).  Mathlib's `ring` *succeeds* while leaving the goal open
when it can only `ring_nf` -- inside a `first` block that silently swallows
every later alternative, so the right tactic is never reached.

If none of them work, Noether does **not** fall back to anything weaker.  It
writes a stub into `Noether/Proofs/` and reports the obligation as unproved.
-/

namespace Noether

/-- Normalise a tensor goal without committing to a `roll` direction. -/
macro "noether_norm" : tactic =>
  `(tactic| simp only [noether_simp])

/-- Discharge a premise of a called kernel's theorem: usually one of the caller's assumptions,
or a consequence of them (`c ≤ 1/2` from `c ≤ 1/4`). -/
macro "noether_disch" : tactic =>
  `(tactic| first | assumption | linarith | positivity)

/-- Rewrite with the equations proved for the kernels this one calls (`noether_spec`, also in
`noether_simp`), whose premises `simp`'s own discharger leaves open. -/
macro "noether_spec_simp" : tactic =>
  `(tactic|
    first
      | (simp (disch := noether_disch) [noether_simp]; done)
      | (simp (disch := noether_disch) [noether_simp]; ring1; done)
      | (simp (disch := noether_disch) [noether_simp, noether_equiv]; done)
      | (simp (disch := noether_disch) [noether_simp, noether_equiv]; ring1; done))


open Lean Elab Tactic in
/-- Apply the first `noether_spec` lemma that fits the goal: a property proved for a kernel that
this one calls. Its premises are left as goals. Reducible transparency only: the call must be in
the goal as written, not inside a definition such as `Noether.iterate` that unfolding would expose
one step at a time. -/
elab "noether_apply_spec" : tactic => do
  let names ← labelled `noether_spec
  if names.isEmpty then throwError "no noether_spec lemmas are in scope"
  let alts ← names.mapM fun n => `(tacticSeq| with_reducible apply $(mkIdent n))
  evalTactic (← `(tactic| first $[| $alts]*))

/-- Decompose a non-negativity goal structurally.

`Nonneg (a + b)` splits into `Nonneg a` and `Nonneg b`, a broadcast weight peels
off into a scalar side condition, and a `roll` is discharged outright.  The
scalar leftovers (`0 ≤ 1 - 2*k`) go to `linarith`, which can use the user's
declared assumptions -- something `positivity` cannot do.

The `Nonneg` and `Pos` chains are kept separate on purpose: mixing them means
`apply` attempts a `Pos`/`Nonneg` unification on every step, which is exactly
the defeq blowup `attribute [irreducible]` in `Lemmas/Positivity.lean` guards
against. -/
macro "noether_nonneg" : tactic =>
  `(tactic|
    (try simp only [noether_simp]
     repeat' first
       | assumption
       | noether_apply_spec
       | apply Noether.Tensor.Nonneg.add
       | apply Noether.Tensor.Nonneg.replicate_mul
       | apply Noether.Tensor.Nonneg.const
       | apply Noether.Tensor.Nonneg.mul
       | apply Noether.Tensor.Nonneg.roll
       | apply Noether.Tensor.Nonneg.rpow
       | apply Noether.Tensor.Nonneg.map₂_min
       | apply Noether.Tensor.Nonneg.map₂_max_left
       | apply Noether.Tensor.Nonneg.map₂_max_right
       | linarith))

/-- The strict counterpart of `noether_nonneg`. -/
macro "noether_positive" : tactic =>
  `(tactic|
    (try simp only [noether_simp]
     repeat' first
       | assumption
       | noether_apply_spec
       | apply Noether.Tensor.Pos.add
       | apply Noether.Tensor.Pos.replicate_mul
       | apply Noether.Tensor.Pos.roll
       | apply Noether.Tensor.Pos.rpow
       | apply Noether.Tensor.Pos.const
       | apply Noether.Tensor.Pos.map₂_min
       | apply Noether.Tensor.Pos.map₂_max_left
       | apply Noether.Tensor.Pos.map₂_max_right
       | linarith))

/-- Either pointwise sign property. -/
macro "noether_pos" : tactic =>
  `(tactic| first | (noether_nonneg; done) | (noether_positive; done))

/-- Lift a one-step property through a `Noether.iterate` / `Noether.scan` / `Noether.whileLoop` loop. -/
macro "noether_loop" : tactic =>
  `(tactic|
    (simp only [noether_simp]
     first
       | (apply Noether.iterate_preserves
          intro c
          first | (simp [noether_simp]; done) | (simp [noether_simp]; ring1; done)
                | (noether_spec_simp; done))
       | (apply Noether.whileLoop_preserves
          intro c
          first | (simp [noether_simp]; done) | (simp [noether_simp]; ring1; done)
                | (noether_spec_simp; done))
       | (apply Noether.whileLoop_preserves_fst
          intro c
          first | (simp [noether_simp]; done) | (simp [noether_simp]; ring1; done)
                | (noether_spec_simp; done))
       | (apply Noether.scan_preserves
          intro c x
          first | (simp [noether_simp]; done) | (simp [noether_simp]; ring1; done)
                | (noether_spec_simp; done))
       | (apply Noether.iterate_invariant
          intro c
          first | (simp [noether_simp]; done) | (simp [noether_simp]; ring1; done)
                | (noether_spec_simp; done)
                -- a sign kept by every step, the step one a called kernel proved
                | (intro h; noether_pos; done))
       | (apply Noether.whileLoop_invariant
          intro c
          first | (simp [noether_simp]; done) | (simp [noether_simp]; ring1; done)
                | (noether_spec_simp; done)
                | (intro h; noether_pos; done))))

/-- A clamped ratio's step times the jump it scales, when the jump is the denominator negated. -/
theorem div_mul_sub_swap {a x y : ℝ} (h : x - y ≠ 0) : a / (x - y) * (y - x) = -a := by
  rw [← neg_sub x y, mul_neg, div_mul_cancel₀ _ h]

open Lean Elab Tactic Meta in
/-- For each hypothesis `h : ∀ j, P j` and each local `i` of `j`'s type, add `h i`.

The generated theorems state element-wise assumptions as `∀ i, …`, and the side conditions a
division adds look the same; once a goal is down to one index, `linarith` and `field_simp` can
use them only at that index. Real-valued locals are skipped, since no generated hypothesis
quantifies over a real. -/
elab "noether_specialize" : tactic => withMainContext do
  let lctx ← getLCtx
  let mut points : Array Expr := #[]
  for d in lctx do
    if d.isImplementationDetail then continue
    let ty ← instantiateMVars d.type
    if (← isProp ty) || ty.isConstOf ``Real then continue
    points := points.push d.toExpr
  let mut facts : Array (Expr × Expr) := #[]
  for d in lctx do
    if d.isImplementationDetail then continue
    let ty ← instantiateMVars d.type
    let .forallE _ dom body _ := ty | continue
    unless body.hasLooseBVars && (← isProp ty) do continue
    for p in points do
      if ← isDefEq (← inferType p) dom then
        let pf := mkApp d.toExpr p
        facts := facts.push (pf, ← inferType pf)
  for (pf, t) in facts do
    liftMetaTactic fun g => do
      let g ← g.assert `h_at t pf
      let (_, g) ← g.intro1P
      return [g]

open Lean Elab Tactic Meta in
/-- The arguments `x` of every application `t x` in `e` with `t` a tensor: the points at which
`e` reads a tensor, rolled indices such as `(rollPerm n 1 i.1, i.2)` included. -/
partial def readPoints (e : Expr) (acc : Array Expr) : MetaM (Array Expr) := do
  match e with
  | .app f a =>
    let acc ← readPoints a (← readPoints f acc)
    if a.hasLooseBVars || acc.contains a then return acc
    let isTensor ← (do
        let t ← inferType f
        return t.isAppOf ``Noether.Tensor || (← whnfR t).isAppOf ``Noether.Tensor) <|> pure false
    return if isTensor then acc.push a else acc
  | .mdata _ b => readPoints b acc
  | _ => return acc

open Lean Elab Tactic Meta in
/-- For each hypothesis `h : ∀ j, P j` and each point at which the goal reads a tensor, add `h`
at that point. `noether_specialize` uses the index locals only; a stencil reads its neighbours
at rolled indices, which a bound on every entry must reach too. -/
elab "noether_specialize_reads" : tactic => withMainContext do
  let pts ← readPoints (← instantiateMVars (← getMainTarget)) #[]
  let mut facts : Array (Expr × Expr) := #[]
  for d in ← getLCtx do
    if d.isImplementationDetail then continue
    let ty ← instantiateMVars d.type
    let .forallE _ dom body _ := ty | continue
    unless body.hasLooseBVars && (← isProp ty) do continue
    for p in pts do
      if ← isDefEq (← inferType p) dom then
        let pf := mkApp d.toExpr p
        facts := facts.push (pf, ← inferType pf)
  for (pf, t) in facts do
    liftMetaTactic fun g => do
      let (_, g) ← (← g.assert `h_at t pf).intro1P
      return [g]

open Lean Elab Tactic Meta in
/-- Every application of the constant `c` to one argument free of bound variables, in `e`. -/
partial def unaryArgs (c : Name) (e : Expr) (acc : Array Expr) : Array Expr :=
  let acc :=
    if e.isAppOfArity c 1 && !e.hasLooseBVars && !acc.contains e.appArg! then acc.push e.appArg!
    else acc
  match e with
  | .app f a => unaryArgs c a (unaryArgs c f acc)
  | .mdata _ b => unaryArgs c b acc
  | _ => acc

open Lean Elab Tactic Meta in
/-- The range of each saturating function in the goal: `0 < σ x < 1`, `-1 < tanh x < 1` and
`0 < exp x`, as hypotheses `nlinarith` can use. -/
elab "noether_range_facts" : tactic => withMainContext do
  let tgt ← instantiateMVars (← getMainTarget)
  let table : List (Name × List Name) :=
    [(``Noether.sigmoid, [``Noether.sigmoid_pos, ``Noether.sigmoid_lt_one]),
     (``Real.tanh, [``Noether.neg_one_lt_tanh, ``Noether.tanh_lt_one]),
     (``Real.exp, [``Real.exp_pos])]
  for (c, lems) in table do
    for x in unaryArgs c tgt #[] do
      for lem in lems do
        let pf ← mkAppM lem #[x]
        let t ← inferType pf
        liftMetaTactic fun g => do
          let (_, g) ← (← g.assert `h_range t pf).intro1P
          return [g]

open Lean Elab Tactic Meta in
/-- For each `Σ (u * roll u k)` in the goal, add `Σ (u * roll u k) ≤ Σ (u * u)`, the bound on a
cross term that an energy estimate needs, and `Σ (u * roll u (-k)) = Σ (u * roll u k)`; and
`0 ≤ x⁻¹` for each inverse `positivity` can sign. -/
elab "noether_energy_facts" : tactic => withMainContext do
  let tgt ← instantiateMVars (← getMainTarget)
  let rec go (e : Expr) (acc : Array Expr) : Array Expr :=
    let acc :=
      if e.isAppOfArity ``Noether.Tensor.sum 2 && !e.hasLooseBVars && !acc.contains e then
        acc.push e
      else acc
    match e with
    | .app f a => go a (go f acc)
    | .mdata _ b => go b acc
    | _ => acc
  for sm in go tgt #[] do
    let prod := sm.appArg!
    unless prod.isAppOfArity ``HMul.hMul 6 do continue
    let u := prod.appFn!.appArg!
    let r := prod.appArg!
    unless r.isAppOfArity ``Noether.Tensor.roll 3 do continue
    unless ← isDefEq r.appFn!.appArg! u do continue
    for lem in [``Noether.Tensor.sum_mul_roll_le, ``Noether.Tensor.sum_mul_roll_neg] do
      let pf ← mkAppM lem #[u, r.appArg!]
      let t ← inferType pf
      liftMetaTactic fun g => do
        let (_, g) ← (← g.assert `h_energy t pf).intro1P
        return [g]
  -- the sign of each scalar factor `x⁻¹` that `positivity` can find, for `nlinarith` to scale by
  let rec invs (e : Expr) (acc : Array Expr) : Array Expr :=
    let acc :=
      if e.isAppOfArity ``Inv.inv 3 && !e.hasLooseBVars && !acc.contains e then acc.push e
      else acc
    match e with
    | .app f a => invs a (invs f acc)
    | .mdata _ b => invs b acc
    | _ => acc
  for y in invs tgt #[] do
    let t ← mkAppM ``LE.le #[← mkAppOptM ``OfNat.ofNat #[some (← inferType y), some (mkRawNatLit 0), none], y]
    let g ← mkFreshExprMVar t
    if ← Noether.Step.closes g.mvarId! (← `(tactic| positivity)) then
      liftMetaTactic fun m => do
        let (_, m) ← (← m.assert `h_inv t (← instantiateMVars g)).intro1P
        return [m]

/-- A sum of products of shifted states: an adjoint identity, summation by parts, or an energy
inequality. Each product becomes a sum of `c * Σ (u * roll v k)` (`Lemmas/Energy.lean`); an
identity is then `ring`, and an inequality `nlinarith` with each cross term bounded by the
energy. -/
macro "noether_energy" : tactic =>
  `(tactic|
    (intros
     simp only [noether_simp, Tensor.replicate_mul_eq_smul, Tensor.mul_replicate_eq_smul,
       Tensor.div_replicate_eq_smul, Tensor.map_neg_eq_neg, smul_mul_assoc, mul_smul_comm,
       add_mul, sub_mul, mul_add, mul_sub, neg_mul, mul_neg, neg_neg, Tensor.sum_add,
       Tensor.sum_sub, Tensor.sum_neg, Tensor.sum_smul, Tensor.sum_roll_mul, Tensor.roll_roll,
       Tensor.roll_zero]
     first
       | (ring_nf; done)
       | (noether_energy_facts
          try simp only [neg_neg] at *
          nlinarith)))

/-- A bound, a sign or an order, entry by entry: `lo ≤ f(u) i ≤ hi` from `lo ≤ u j ≤ hi`, or
`f(u) i ≤ f(v) i` from `u j ≤ v j`. Down at one index, each entry the kernel reads gets its
hypothesis, and `nlinarith` multiplies a weight's sign into a neighbour's bound: the step from
`0 ≤ c ≤ 1` to `(1 - c) u i + c u (i - 1) ≥ lo`. -/
macro "noether_box" : tactic =>
  `(tactic|
    (try simp only [Tensor.Pos.iff_forall, Tensor.Nonneg.iff_forall] at *
     repeat' (first | (refine ⟨?_, ?_⟩) | (intro _))
     all_goals
       (try simp only [noether_simp, noether_equiv, Tensor.roll, Tensor.add_apply, Tensor.sub_apply,
          Tensor.mul_apply, Tensor.div_apply, Tensor.neg_apply, Tensor.zero_apply,
          Tensor.smul_apply, Tensor.replicate_apply, Tensor.map_apply, Tensor.map₂_apply]
        noether_specialize_reads
        noether_range_facts
        nlinarith)))

open Lean Elab Tactic Meta in
/-- Every `Real.sqrt x` in the goal or a hypothesis, `x` free of bound variables. -/
partial def sqrtArgs (e : Expr) (acc : Array Expr) : Array Expr :=
  let acc :=
    if e.isAppOfArity ``Real.sqrt 1 && !e.hasLooseBVars && !acc.contains e.appArg! then
      acc.push e.appArg!
    else acc
  match e with
  | .app f a => sqrtArgs a (sqrtArgs f acc)
  | .lam _ t b _ => sqrtArgs b (sqrtArgs t acc)
  | .forallE _ t b _ => sqrtArgs b (sqrtArgs t acc)
  | .letE _ t v b _ => sqrtArgs b (sqrtArgs v (sqrtArgs t acc))
  | .mdata _ b => sqrtArgs b acc
  | .proj _ _ b => sqrtArgs b acc
  | _ => acc

open Lean Elab Tactic Meta in
/-- For each `Real.sqrt x` in sight, add `0 ≤ √x` and, where `0 ≤ x` follows, `√x ^ 2 = x`:
what `nlinarith` needs to reason about a sound speed or a norm. -/
elab "noether_sqrt_facts" : tactic => withMainContext do
  let mut found : Array Expr := sqrtArgs (← instantiateMVars (← getMainTarget)) #[]
  for d in ← getLCtx do
    if d.isImplementationDetail then continue
    found := sqrtArgs (← instantiateMVars d.type) found
  for x in found do
    let stx ← Term.exprToSyntax x
    evalTactic (← `(tactic| have := Real.sqrt_nonneg $stx))
    evalTactic (← `(tactic|
      try have := Real.sq_sqrt (show (0 : ℝ) ≤ $stx by
        first | positivity | assumption | linarith | nlinarith)))

/-- A scalar inequality or identity through divisions, square roots, `min` and `max`.

Unfolds `min`, `max` and `|·|` and splits, then clears the one division left on either side,
its denominator positive by `positivity` or the branch's hypotheses, and closes with
`nlinarith` given each square root's sign and square. -/
macro "noether_ratio" : tactic =>
  `(tactic|
    (intros
     try subst_vars
     try simp only [noether_simp] at *
     try simp only [abs_eq_max_neg, max_def, min_def, mul_one_div, one_div_mul_eq_div,
       mul_div_assoc', ge_iff_le, gt_iff_lt, zpow_neg, zpow_ofNat] at *
     try split_ifs at *
     all_goals
       (try simp only [not_le, not_lt] at *
        noether_sqrt_facts
        first
          | (positivity; done)
          | (nlinarith; done)
          | (rw [div_le_iff₀ (by first | positivity | linarith | nlinarith)]; nlinarith)
          | (rw [le_div_iff₀ (by first | positivity | linarith | nlinarith)]; nlinarith)
          | (rw [div_lt_iff₀ (by first | positivity | linarith | nlinarith)]; nlinarith)
          | (rw [lt_div_iff₀ (by first | positivity | linarith | nlinarith)]; nlinarith)
          | (rw [div_eq_iff (by first | positivity | (apply ne_of_gt; linarith) |
                (apply ne_of_gt; nlinarith))]; nlinarith)
          | (rw [div_le_div_iff₀ (by first | positivity | nlinarith) (by first | positivity | nlinarith)];
             nlinarith)
          | (field_simp; done)
          | (field_simp; ring1)
          -- one fraction against zero: a polynomial in signed atoms, all one sign
          | (field_simp
             first
               | (rw [div_le_iff₀ (by positivity), zero_mul, ← neg_nonneg]; ring_nf; positivity)
               | (rw [le_div_iff₀ (by positivity), zero_mul]; ring_nf; positivity)
               | (rw [← sub_nonneg]; ring_nf; positivity)))))

/-- Case-split a pointwise goal down to linear and nonlinear arithmetic.

What `jnp.where`, `abs`, `min`, `max` and `sign` lower to is piecewise: `select` over a `cmp₂`
mask is an `if`, and `|x|`, `min`, `max` and `Real.sign` unfold to `if`s too. Descending to one
index (`ext i` for a tensor equality), unfolding all of them and splitting every `if` leaves
branches whose hypotheses fix every sign, which `linarith` or `nlinarith` closes. This is what
proves a slope limiter's TVD region. A conjunction splits first, so each half meets the
arithmetic alone. -/
macro "noether_split" : tactic =>
  `(tactic|
    (intros
     try (ext i)
     noether_specialize
     try simp only [noether_simp, Tensor.select_apply, Tensor.cmp₂, Tensor.mul_apply,
       Tensor.add_apply, Tensor.sub_apply, Tensor.div_apply, Tensor.neg_apply, Tensor.map_apply,
       Tensor.map₂_apply, Tensor.replicate_apply, decide_eq_true_eq, Real.sign] at *
     split_ifs at * <;> (repeat' apply And.intro) <;>
       first
         | rfl
         | (linarith; done)
         -- the symmetries: what is left is a reordering, or a sign moved through
         | (ring1; done)
         | (simp only [mul_comm, add_comm, min_comm, max_comm, abs_neg, ← neg_add, neg_mul,
              mul_neg, neg_neg, mul_one, one_mul, mul_zero, zero_mul, neg_zero, div_neg,
              neg_div]; done)
         | (simp only [← neg_add, abs_neg, neg_mul, mul_neg, neg_neg, div_neg, neg_div]; ring1; done)
         | (nlinarith; done)
         -- only then the second stage: `abs`, `min` and `max` as `if`s, split again
         | (simp only [abs_eq_max_neg, max_def, min_def] at *
            split_ifs at * <;>
              (first
                | rfl
                | (linarith; done)
                | (nlinarith; done)
                | (ring_nf; done)
                -- a branch of a clamped ratio: clear each denominator `linarith` shows positive
                | (try push_neg at *
                   repeat
                     (first
                       | rw [le_div_iff₀ (by linarith)] at *
                       | rw [div_le_iff₀ (by linarith)] at *
                       | rw [lt_div_iff₀ (by linarith)] at *
                       | rw [div_lt_iff₀ (by linarith)] at *)
                   try rw [div_mul_cancel₀ _ (by assumption)] at *
                   try rw [Noether.div_mul_sub_swap (by assumption)] at *
                   linarith)))))

open Lean Elab Tactic Meta in
/-- Replace each `√x` whose argument is provably positive by a fresh real `c` with `c ≠ 0`.

`field_simp` normalises inside a square root's argument, so `√(γ P / ρ)` in one place and
`√(P γ / ρ)` in another stop being the same atom and nothing cancels. A variable has no inside. -/
elab "noether_sqrt_atoms" : tactic => withMainContext do
  let mut found : Array Expr := sqrtArgs (← instantiateMVars (← getMainTarget)) #[]
  for d in ← getLCtx do
    if d.isImplementationDetail then continue
    found := sqrtArgs (← instantiateMVars d.type) found
  for x in found do
    let stx ← Term.exprToSyntax x
    let c := mkIdent (← mkFreshUserName `c)
    let h := mkIdent (← mkFreshUserName `hc)
    evalTactic (← `(tactic|
      try (have $h : Real.sqrt $stx ≠ 0 := (Real.sqrt_pos.mpr (show (0 : ℝ) < $stx by
             first | positivity | assumption | linarith)).ne'
           generalize Real.sqrt $stx = $c at *)))

/-- A piecewise rational identity: every branch of a `jnp.where` chain equals the same value once
its denominators are cleared. This is what an approximate Riemann solver's consistency and its
exact contact look like. Constants fold first (`P - P`, `x * 0`, `min a a`); square roots become
nonzero atoms; then `field_simp` runs on the side conditions and the goal together, so a
denominator such as `s - (a - b) / (c - d)` is stated the same way in both. -/
macro "noether_branch_field" : tactic =>
  `(tactic|
    (intros
     simp only [noether_simp] at *
     try simp only [sub_self, zero_add, add_zero, mul_zero, zero_mul, sub_zero, zero_sub,
       zero_div, div_zero, neg_zero, min_self, max_self, add_sub_cancel_left,
       sub_sub_cancel_left] at *
     first
       | (split_ifs <;> (repeat' apply And.intro) <;>
            first | rfl | (field_simp; done) | (field_simp; ring1)
          done)
       | (noether_sqrt_atoms
          try field_simp at *
          split_ifs <;> (repeat' apply And.intro) <;>
            first | rfl | (field_simp; done) | (field_simp; ring1)
          done)))

open Lean Elab Tactic Meta in
/-- Instantiates at the index `i` every hypothesis quantified over `i`'s index set: a side
condition `∀ j, t j ≠ 0` becomes `t i ≠ 0`, which `field_simp` can use there. -/
elab "noether_at_index " x:ident : tactic => withMainContext do
  let xe ← Term.elabTerm x none
  let xt ← inferType xe
  for d in ← getLCtx do
    if d.isImplementationDetail then continue
    let ty ← whnfR (← instantiateMVars d.type)
    let .forallE _ dom _ _ := ty | continue
    unless ← isDefEq dom xt do continue
    let pf := mkApp d.toExpr xe
    let t ← inferType pf
    liftMetaTactic fun g => do
      let (_, g) ← (← g.assert (← mkFreshUserName `hi) t pf).intro1P
      return [g]

/-! ### Piecewise identities at one index, and scaling through them -/

/-- `-a + b` as the negation of `a - b`: a mirrored wave speed `-v + c` is `-(v - c)`, the
negation of the original one, which `min_neg_neg` and `max_neg_neg` can then move outside. -/
theorem neg_add_eq_neg_sub' (a b : ℝ) : -a + b = -(a - b) := by ring

/-- The sign of a product with a positive factor. Mathlib has the sign of `-x` but not of `c * x`;
a homogeneity claim scales every input by `c`. -/
theorem sign_mul_of_pos {c : ℝ} (h : 0 < c) (x : ℝ) : Real.sign (c * x) = Real.sign x := by
  rcases lt_trichotomy x 0 with hx | hx | hx
  · rw [Real.sign_of_neg (mul_neg_of_pos_of_neg h hx), Real.sign_of_neg hx]
  · simp [hx]
  · rw [Real.sign_of_pos (mul_pos h hx), Real.sign_of_pos hx]

/-- The sign of a product with a negative factor. -/
theorem sign_mul_of_neg {c : ℝ} (h : c < 0) (x : ℝ) : Real.sign (c * x) = -Real.sign x := by
  rcases lt_trichotomy x 0 with hx | hx | hx
  · rw [Real.sign_of_pos (mul_pos_of_neg_of_neg h hx), Real.sign_of_neg hx]; norm_num
  · simp [hx]
  · rw [Real.sign_of_neg (mul_neg_of_neg_of_pos h hx), Real.sign_of_pos hx]

open Lean Elab Tactic Meta in
/-- Every `min a b` and `max a b` in `e` free of bound variables. -/
partial def minMaxTerms (e : Expr) (acc : Array Expr) : Array Expr :=
  let acc :=
    if (e.isAppOfArity ``Min.min 4 || e.isAppOfArity ``Max.max 4) && !e.hasLooseBVars
        && !acc.contains e then acc.push e else acc
  match e with
  | .app f a => minMaxTerms a (minMaxTerms f acc)
  | .mdata _ b => minMaxTerms b acc
  | _ => acc

open Lean Elab Tactic Meta in
/-- For each `min a b` in the goal add `min a b ≤ a` and `min a b ≤ b`, and for each `max a b`
add `a ≤ max a b` and `b ≤ max a b`: what `linarith` needs to rule out a pair of branches of a
Riemann solver that cannot both be taken, `S_L ≥ 0` with `S_R ≤ 0` when `S_L < S_R`. -/
elab "noether_minmax_facts" : tactic => withMainContext do
  for t in minMaxTerms (← instantiateMVars (← getMainTarget)) #[] do
    let a := t.appFn!.appArg!
    let b := t.appArg!
    let lems := if t.isAppOfArity ``Min.min 4 then [``min_le_left, ``min_le_right]
      else [``le_max_left, ``le_max_right]
    for lem in lems do
      let pf ← mkAppM lem #[a, b]
      let ty ← inferType pf
      liftMetaTactic fun g => do
        let (_, g) ← (← g.assert `h_mm ty pf).intro1P
        return [g]

/-- A piecewise identity between tensors, at one index: an approximate Riemann solver's
consistency `F(U, U) = f(U)`, or its mirror symmetry, which swaps the branches.

Each equation goes down to one index with the side conditions taken there. Constants fold
(`rL - rL`, `min x x`); a mirrored state's wave speeds are rewritten as negations of the
original's, `min (-a) (-b) = -max a b`, with the arguments of every `min` and `max` in one order,
so the two sides' branch conditions become the same atoms. Then every `if` splits. A branch
closes by `ring` or `field_simp`, or is impossible, which `linarith` sees from `min ≤ each
argument ≤ max`. -/
macro "noether_pointwise_branch" : tactic =>
  `(tactic|
    (intros
     (repeat' apply And.intro) <;>
       (funext i
        noether_at_index i
        try simp only [noether_simp, Tensor.select_apply, Tensor.cmp₂, Tensor.mul_apply,
          Tensor.add_apply, Tensor.sub_apply, Tensor.div_apply, Tensor.neg_apply,
          Tensor.map_apply, Tensor.map₂_apply, Tensor.replicate_apply, decide_eq_true_eq] at *
        try simp only [sub_self, zero_add, add_zero, mul_zero, zero_mul, sub_zero, zero_sub,
          zero_div, div_zero, neg_zero, min_self, max_self] at *
        try simp only [neg_div, ← neg_add', Noether.neg_add_eq_neg_sub', min_neg_neg, max_neg_neg,
          neg_nonneg, neg_nonpos, min_comm, max_comm, ge_iff_le] at *
        noether_minmax_facts
        split_ifs <;>
          first | rfl | ring1 | (exfalso; linarith) | (field_simp; done) | (field_simp; ring1))
     done))

open Lean Elab Tactic Meta in
/-- Split on the sign of the scale `_lambda` of a `Homogeneous` claim, then take it out of every
`|λ x|`, `sign (λ x)`, `min (λ a) (λ b)`, `max`, and every comparison `λ a * (λ b) > 0`, which
becomes `a * b > 0` since `λ * λ > 0`. What is left in each branch of each `jnp.where` is `ring`,
or impossible. This is what proves a slope limiter homogeneous: `minmod(λa, λb) = λ minmod(a, b)`
for every real `λ`. -/
elab "noether_scale" : tactic => withMainContext do
  let some d := (← getLCtx).findFromUserName? `_lambda
    | throwError "noether_scale: no scale `_lambda` in context"
  let x ← Term.exprToSyntax d.toExpr
  evalTactic (← `(tactic|
    (rcases lt_trichotomy $x 0 with h | h | h
     · try simp only [abs_mul, abs_of_neg h, Noether.sign_mul_of_neg h, Real.sign_of_neg h,
         mul_mul_mul_comm $x _ $x, mul_pos_iff_of_pos_left (mul_pos_of_neg_of_neg h h),
         ← mul_min_of_nonneg _ _ (neg_nonneg.mpr h.le),
         ← mul_max_of_nonneg _ _ (neg_nonneg.mpr h.le), gt_iff_lt, ge_iff_le] at *
       split_ifs <;> first | rfl | ring1 | (exfalso; linarith) | (nlinarith; done)
     · subst h
       simp
     · try simp only [abs_mul, abs_of_pos h, Noether.sign_mul_of_pos h, Real.sign_of_pos h,
         mul_mul_mul_comm $x _ $x, mul_pos_iff_of_pos_left (mul_pos h h),
         ← mul_min_of_nonneg _ _ h.le, ← mul_max_of_nonneg _ _ h.le, gt_iff_lt, ge_iff_le] at *
       split_ifs <;> first | rfl | ring1 | (exfalso; linarith) | (nlinarith; done))))

/-- `f(λ a, λ b) = λᵏ f(a, b)` for a piecewise `f`, one index at a time: see `noether_scale`. -/
macro "noether_homogeneous" : tactic =>
  `(tactic|
    (intros
     funext i
     try simp only [noether_simp, Tensor.select_apply, Tensor.cmp₂, Tensor.mul_apply,
       Tensor.add_apply, Tensor.sub_apply, Tensor.div_apply, Tensor.neg_apply, Tensor.map_apply,
       Tensor.map₂_apply, Tensor.replicate_apply, Tensor.smul_apply, decide_eq_true_eq]
     noether_scale
     done))

open Lean Elab Tactic Meta in
/-- For each hypothesis `h : a = b` between tensors indexed like `i`, adds `congrFun h i`: the
equation at that index, where `linarith` can use it. -/
elab "noether_eq_at " x:ident : tactic => withMainContext do
  let xe ← Term.elabTerm x none
  let xt ← inferType xe
  for d in ← getLCtx do
    if d.isImplementationDetail then continue
    let ty ← instantiateMVars d.type
    let some (α, _, _) := ty.eq? | continue
    let .forallE _ dom _ _ ← whnfR α | continue
    unless ← isDefEq dom xt do continue
    let pf ← mkAppM ``congrFun #[d.toExpr, xe]
    let t ← inferType pf
    liftMetaTactic fun g => do
      let (_, g) ← (← g.assert (← mkFreshUserName `h_at) t pf).intro1P
      return [g]

open Lean Elab Tactic Meta in
/-- Fails unless some hypothesis is an equation, so that `noether_eq_hyps` costs nothing on the
goals it cannot help. -/
elab "noether_has_eq_hyp" : tactic => withMainContext do
  for d in ← getLCtx do
    if d.isImplementationDetail then continue
    if (← instantiateMVars d.type).isEq then return
  throwError "no hypothesis is an equation"

/-- An identity that holds because a hypothesis does, linearly: a constraint kept at zero
because the update changes it by nothing, `D (f x) = 0` from `D x = 0`. Goes down to one index,
takes every tensor equation and quantified hypothesis there, and hands the result to
`linarith`, which finds the multiple of each hypothesis to use. Monomials are ordered by
`ring_nf` first when `linarith` alone fails. -/
macro "noether_eq_hyps" : tactic =>
  `(tactic|
    (intros
     noether_has_eq_hyp
     first
       | (ext i
          noether_eq_at i
          noether_at_index i
          simp [noether_simp, noether_equiv] at *
          -- `linarith` matches products only up to syntax: `a / dy / dx` and `a / dx / dy`
          -- are one monomial once `ring_nf` has ordered them
          first | linarith | (ring_nf at *; linarith))
       | (simp [noether_simp] at *
          first | linarith | (ring_nf at *; linarith))))

/-- A pointwise rational identity between tensors: a finite-volume update divided back into
primitive variables. Each equation goes down to one index and the side conditions are taken at
that index. `simp` states a quotient's side condition as a conjunction, so the parts are split
out; then `field_simp` runs on them and the goal together, as in `noether_branch_field`. It
leaves `x ≠ d * 0` where a side condition had a denominator `d`, which is folded back. -/
macro "noether_pointwise_field" : tactic =>
  `(tactic|
    (intros
     (repeat' apply And.intro) <;>
       (funext i
        noether_at_index i
        simp [noether_simp, noether_equiv] at *
        try casesm* _ ∧ _
        try field_simp at *
        try simp only [mul_zero] at *
        first | done | (field_simp; done) | (field_simp; ring1) | ring1)
     done))

/-- An identity between softmax-weighted sums at a fixed length, such as blockwise attention
against the plain one: `exp (a - m) = exp a / exp m` takes every running maximum out as a
factor that cancels, so the maxima need no case split. Each entry of the vector is checked
on its own, with its sums written out term by term. -/
macro "noether_exp_field" : tactic =>
  `(tactic|
    (funext i
     rcases i with ⟨i, ⟨⟩⟩
     fin_cases i <;>
       (simp [noether_simp, Tensor.get, Tensor.slice, Tensor.append, Tensor.dot, Tensor.sum,
          Tensor.select, Tensor.replicate, Tensor.replicateMask, Tensor.map,
          Fintype.sum_prod_type, Fin.sum_univ_succ, Real.exp_sub]
        field_simp
        ring1)
     done))

/-- Scalar identities about sums over fixed-size vectors assembled from slices and
concatenates, such as conservation by a kernel that writes array slices in place. Writes every
sum out term by term and closes the result with `ring`. -/
macro "noether_fixed_sum" : tactic =>
  `(tactic|
    (simp [noether_simp, Tensor.sum, Tensor.get, Tensor.slice, Tensor.append,
       Tensor.replicate, Fintype.sum_prod_type, Fin.sum_univ_succ]
     ring1))

/-- A pointwise identity through operations that only move entries: ghost cells (`pad0`,
`padWrap0`), slices and concatenation (a one-cell shift `u[:1] ++ u[:-1]`), reshapes, and the
casts between sizes written two ways. At one index each unfolds to the entry it reads, under the
same `if` on both sides; split, and what is left is `ring`. -/
macro "noether_remap" : tactic =>
  `(tactic|
    (intros
     (repeat' apply And.intro) <;>
       (funext i
        try simp only [noether_simp, Tensor.add_apply, Tensor.sub_apply, Tensor.mul_apply,
          Tensor.div_apply, Tensor.neg_apply, Tensor.replicate_apply, Tensor.map_apply,
          Tensor.map₂_apply, Tensor.pad0, Tensor.pad1, Tensor.padWrap0,
          Tensor.padWrap1, Tensor.unflatten, Tensor.flatten, Tensor.append0, Tensor.append1,
          Tensor.cast0_apply, Tensor.cast1_apply, Tensor.slice, Tensor.slice0, Tensor.slice1,
          Tensor.append]
        try split_ifs
        all_goals first | rfl | ring1 | (simp; done) | (simp; ring1))
     done))

open Lean Elab Tactic Meta in
/-- Pull every positive real scale factor out of `abs`, `sign`, `min`, `max` and comparisons, in
the goal and every hypothesis. A factor is any real local `s` with a hypothesis `s > 0` or `0 < s`:
the `_lambda` of `Homogeneous(scale="positive")`, or the factors of a unit-scaling symmetry passed
to a `Custom` property as extra arguments assumed positive (`a`, `b`, `c` for density, velocity
and length). `noether_scale` does this for `_lambda` alone. -/
elab "noether_unscale" : tactic => withMainContext do
  let mut args : Array (TSyntax ``Lean.Parser.Tactic.simpLemma) := #[]
  for d in ← getLCtx do
    if d.isImplementationDetail then continue
    let ty ← instantiateMVars d.type
    unless (← isProp ty) do continue
    let some (s, z) := (match ty.getAppFnArgs with
        | (``GT.gt, #[t, _, s, z]) => if t.isConstOf ``Real then some (s, z) else none
        | (``LT.lt, #[t, _, z, s]) => if t.isConstOf ``Real then some (s, z) else none
        | _ => none) | continue
    unless s.isFVar do continue
    unless (← isDefEq z (← mkAppOptM ``OfNat.ofNat #[mkConst ``Real, mkRawNatLit 0, none])) do
      continue
    let h ← Term.exprToSyntax d.toExpr
    args := args ++ #[← `(Lean.Parser.Tactic.simpLemma| abs_of_pos $h),
      ← `(Lean.Parser.Tactic.simpLemma| Real.sign_of_pos $h),
      ← `(Lean.Parser.Tactic.simpLemma| Noether.sign_mul_of_pos $h),
      ← `(Lean.Parser.Tactic.simpLemma| ← mul_max_of_nonneg _ _ (le_of_lt $h)),
      ← `(Lean.Parser.Tactic.simpLemma| ← mul_min_of_nonneg _ _ (le_of_lt $h)),
      ← `(Lean.Parser.Tactic.simpLemma| mul_lt_mul_iff_of_pos_left $h),
      ← `(Lean.Parser.Tactic.simpLemma| mul_le_mul_iff_of_pos_left $h),
      ← `(Lean.Parser.Tactic.simpLemma| mul_pos_iff_of_pos_left $h)]
  if args.isEmpty then throwError "noether_unscale: no positive scale factor in context"
  evalTactic (← `(tactic| simp only [abs_mul, gt_iff_lt, ge_iff_le, $args,*] at *))

/-- A kernel covariant under positive scale factors, one index at a time: the factors pulled out
of `abs`, `min`, `max` and comparisons by `noether_unscale`, then each branch by algebra, or by
clearing denominators the division side conditions say are nonzero (`x / (y + ε(|x| + |y|))`
with `x, y` scaled by `λ > 0`, or a time step `Δx / (|v| + c)` with `Δx` and `v, c` scaled apart). -/
macro "noether_scaled" : tactic =>
  `(tactic|
    (intros
     try funext i
     try simp only [noether_simp, Tensor.select_apply, Tensor.cmp₂, Tensor.mul_apply,
       Tensor.add_apply, Tensor.sub_apply, Tensor.div_apply, Tensor.neg_apply, Tensor.map_apply,
       Tensor.map₂_apply, Tensor.replicate_apply, Tensor.smul_apply, decide_eq_true_eq] at *
     all_goals noether_specialize
     all_goals try noether_unscale
     all_goals ((try split_ifs) <;> first
       | rfl | ring1 | (exfalso; linarith) | (nlinarith; done)
       | (field_simp; done) | (field_simp; ring1))
     done))

/-- Tier-1 proof automation for generated obligations. -/
syntax "noether_auto" : tactic

macro_rules
  | `(tactic| noether_auto) => `(tactic|
    (first
       -- Tried BEFORE `intros`: `Nonneg t` unfolds to `∀ i, 0 ≤ t i`, so a
       -- greedy `intros` would introduce the index and destroy the structure
       -- `noether_pos` decomposes.  Theorem binders are already in context.
       | (noether_pos; done)
       -- forward through the kernel's lets with the primitives' specs (`Lemmas/Step.lean`),
       -- for a sign that `noether_pos`'s fixed decomposition cannot reach
       | (noether_step; done)
       | (intros
          first
       -- reductions and plain algebra
       | (simp [noether_simp]; done)
       | (simp [noether_simp]; ring1; done)
       | (simp [noether_simp]; linarith; done)
       | (simp [noether_simp]; positivity; done)
       -- equivariance: push `roll` through the pointwise algebra
       | (simp [noether_simp, noether_equiv]; done)
       | (simp [noether_simp, noether_equiv]; ring1; done)
       -- pointwise: descend to real arithmetic
       | (funext i; simp [noether_simp, noether_equiv]; done)
       | (funext i; simp [noether_simp, noether_equiv]; ring1; done)
       | (intro i; simp [noether_simp]; done)
       | (intro i; simp [noether_simp]
          first | (linarith; done) | (positivity; done) | (ring1; done))
       -- an equation between inputs among the hypotheses (`prev = x`): substitute it away
       | (noether_has_eq_hyp; subst_vars; simp [noether_simp]; done)
       | (noether_has_eq_hyp; subst_vars; funext i; simp [noether_simp, noether_equiv]; ring1; done)
       -- a sign at one index from signs of the inputs: each `∀ i` hypothesis taken at that index
       -- (`c i > 0`), which `positivity` reads off the context, unlike `linarith` through `/`
       -- (`intros` has already taken the index, so every index in context gets them)
       | (noether_specialize
          try simp only [noether_simp, Tensor.div_apply, Tensor.add_apply, Tensor.sub_apply,
            Tensor.mul_apply, Tensor.neg_apply, Tensor.map_apply, Tensor.map₂_apply,
            Tensor.replicate_apply] at *
          positivity; done)
       -- rational identities: clear the denominators, which the side conditions say are nonzero
       | (try subst_vars
          try simp only [noether_simp] at *
          first | (field_simp; done) | (field_simp; ring1; done))
       -- scalar ratios, roots, min and max
       | (noether_ratio; done)
       -- time loops
       | (noether_loop; done)
       -- piecewise pointwise goals: limiters, clamps, `jnp.where`
       | (noether_split; done)
       -- piecewise rational identities: a Riemann solver's branches
       | (noether_branch_field; done)
       -- the same between tensors, one index at a time: consistency and mirror symmetry
       | (noether_pointwise_branch; done)
       -- a piecewise kernel scaled by `λ` of either sign: a limiter's homogeneity
       | (noether_homogeneous; done)
       -- pointwise rational identities: an update divided back into primitives
       | (noether_pointwise_field; done)
       -- softmax-weighted sums: running maxima cancel as factors
       | (noether_exp_field; done)
       -- sums over fixed-size vectors written slice by slice
       | (noether_fixed_sum; done)
       -- through pads, slices, concatenation and reshapes: entries moved, not changed
       | (noether_remap; done)
       -- through the proved theorems of a called kernel
       | (noether_spec_simp; done)
       -- linearly from an equation among the hypotheses: a constraint kept at zero
       | (noether_eq_hyps; done)
       -- a bound or an order kept entry by entry: a step blending a cell with its neighbours
       | (noether_box; done)
       -- sums of products of shifted states: adjoints and energy estimates
       | (noether_energy; done)
       -- a conjunction, one part at a time
       | (refine ⟨?_, ?_⟩ <;> noether_auto)
       -- covariant under positive scale factors: unit scaling, a relative epsilon
       | (noether_scaled; done)
       -- Last, so that a failure reads as one: Lean reports the error of the last alternative
       -- of a `first`, and the conjunction split's on a goal that is no conjunction is
       -- "Invalid `⟨...⟩` notation", which says nothing about the goal.
       | fail "noether_auto: no strategy closed this goal")))

end Noether

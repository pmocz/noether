import Lean

/-!
# The `noether_step` attribute

A `noether_step` lemma is a primitive's specification: what an operation's result satisfies,
given what its arguments satisfy. `Pos a → Pos b → Pos (a / b)` is one, and so is
`0 ≤ a → 0 ≤ b → 0 ≤ a * b`.

The lemma's **subject** is the last argument of its conclusion: `a / b` in both examples. That is
the term `noether_step` matches against each `let` of a kernel, the way Aeneas's `step` matches
a monadic call against its `@[step]` specs. The lemmas are indexed by their subject in a
discrimination tree, so a `let` meets only the specs of its own operation.

The attribute lives in its own module because Lean cannot use an attribute in the module that
registers it.
-/

open Lean Meta

namespace Noether.Step

/-- The subject of a specification: the last argument of its conclusion. -/
def subject? (concl : Expr) : Option Expr :=
  let args := concl.getAppArgs
  if args.isEmpty then none else some args.back!

/-- A registered spec lemma, with the discrimination-tree keys of its subject. -/
structure Entry where
  name : Name
  keys : Array DiscrTree.Key
  deriving Inhabited

/-- Spec lemmas by subject, and the names of the predicates they conclude. -/
structure State where
  bySubject : DiscrTree Name := {}
  predicates : NameSet := {}
  deriving Inhabited

/-- The head of a spec's conclusion, as recorded in `State.predicates`. -/
def predicateOf (concl : Expr) : Name :=
  concl.getAppFn.constName?.getD .anonymous

initialize stepExt : SimpleScopedEnvExtension (Entry × Name) State ←
  registerSimpleScopedEnvExtension {
    addEntry := fun s (e, p) =>
      { bySubject := s.bySubject.insertCore e.keys e.name
        predicates := s.predicates.insert p }
    initial := {}
  }

initialize registerBuiltinAttribute {
  name := `noether_step
  descr := "a primitive's specification, which `noether_step` applies forward to a kernel's lets"
  add := fun decl _ kind => MetaM.run' do
    let info ← getConstInfo decl
    let (_, _, concl) ← forallMetaTelescopeReducing info.type
    let some subj := subject? concl
      | throwError "noether_step: the conclusion of {decl} has no argument to match a let against"
    if subj.getAppFn.isMVar then
      throwError "noether_step: the subject of {decl} is a variable, so it would match every let"
    let keys ← DiscrTree.mkPath subj
    stepExt.add ({ name := decl, keys }, predicateOf concl) kind
}

end Noether.Step

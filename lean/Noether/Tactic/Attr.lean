import Lean

/-!
# The `noether_simp` attribute

The simp set that `noether_auto` runs.  It holds two kinds of lemma:

* the structural facts about `Tensor` reductions (`sum_add`, `sum_roll`, ...)
  declared in `Noether/Lemmas/`, and
* the equation lemmas of *generated* definitions, which the emitter tags so
  that `simp` unfolds the kernel under test automatically.
-/

register_simp_attr noether_simp

/-!
`noether_equiv` is a *separate* set on purpose.  It pushes `roll` inward through
the pointwise algebra, which is what an equivariance goal needs -- and exactly
what a conservation goal must not do, because `sum_roll` only fires while `roll`
is still on the outside of the sum.  Two normal forms in one simp set would make
each property unprovable in the other's presence.
-/
register_simp_attr noether_equiv

/-!
`noether_spec` labels a kernel's proved theorems where another kernel that calls it can use
them. Inside the caller the callee is opaque, so these lemmas are all a proof knows about it:
`noether_apply_spec` tries each one, and the ones that state an equation are also in
`noether_simp`.
-/
register_label_attr noether_spec

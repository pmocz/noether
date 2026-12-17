import Noether.Scan
import Noether.Tactic.Attr

/-!
# Compositional Graph-Rewrite Equivalence and Property Transfer

Proving a physics property directly on a fused, tiled, sharded, or algebraically rewritten kernel
often fights low-level index arithmetic. Instead, prove the property once on a clean reference
kernel `ref`, prove `∀ x, f x = ref x` (`Equivalent(to=ref)`), and transfer every invariant
automatically via congruence.
-/

namespace Noether

section Transfer

variable {A B : Type}

/-- Compositional congruence: equivalent sub-stages compose to equivalent pipelines. -/
theorem transfer_comp {C : Type} {f₁ f₂ : A → B} {g₁ g₂ : B → C}
    (hf : ∀ x, f₁ x = f₂ x) (hg : ∀ y, g₁ y = g₂ y) :
    ∀ x, g₁ (f₁ x) = g₂ (f₂ x) := fun x => by
  rw [hf x, hg (f₂ x)]

/-- Transfer `Conserves` across pointwise equivalence `f = ref`. -/
theorem transfer_conserves {R : A → B} {f ref : A → A}
    (heq : ∀ x, f x = ref x) (href : ∀ x, R (ref x) = R x) :
    ∀ x, R (f x) = R x := fun x => by
  rw [heq x, href x]

/-- Transfer `Equivariant` across pointwise equivalence `f = ref`. -/
theorem transfer_equivariant {g : A → A} {f ref : A → A}
    (heq : ∀ x, f x = ref x) (href : ∀ x, ref (g x) = g (ref x)) :
    ∀ x, f (g x) = g (f x) := fun x => by
  rw [heq (g x), href x, ← heq x]

/-- Transfer any state invariant (`Preserves`, `InvariantRegion`, `MaximumPrinciple`, etc.). -/
theorem transfer_preserves {P : A → Prop} {f ref : A → A}
    (heq : ∀ x, f x = ref x) (href : ∀ x, P x → P (ref x)) :
    ∀ x, P x → P (f x) := fun x hx => by
  rw [heq x]; exact href x hx

/-- Transfer `FixedPoint` across pointwise equivalence `f = ref`. -/
theorem transfer_fixed_point {f ref : A → A} {x : A}
    (heq : ∀ y, f y = ref y) (href : ref x = x) :
    f x = x := by
  rw [heq x, href]

/-- Transfer `KeepsConstraint` across pointwise equivalence `f = ref`. -/
theorem transfer_constraint {c : A → B} {f ref : A → A}
    (heq : ∀ x, f x = ref x) (href : ∀ x, c (ref x) = c x) :
    ∀ x, c (f x) = c x := fun x => by
  rw [heq x, href x]

/-- Transfer `iterate` (and therefore `lax.scan`) across one-step equivalence `f = ref`. -/
theorem transfer_iterate {f ref : A → A} (heq : ∀ x, f x = ref x) :
    ∀ n x, iterate f n x = iterate ref n x := by
  intro n x
  induction n with
  | zero => rfl
  | succ m ih => rw [iterate_succ, iterate_succ, heq, ih]

end Transfer

end Noether

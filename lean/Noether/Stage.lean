import Noether.Scan
import Noether.Tactic.Attr

/-!
# Parameter-State Separation (`Stage` / `Para`)

Separates read-only parameters `P` (physical constants, timestep `dt`, mesh geometry, neural
weights) from flowing state `S` (conserved fields, radiation intensities, hidden state).

Because `Stage P S` makes the state slot canonical, multi-stage operator-split pipelines
(including 3-stage Strang splitting `A(dt/2) ∘ B(dt) ∘ A(dt/2)` and 5-stage multiphysics
splitting `R(dt/2) ∘ K(dt/2) ∘ D(dt) ∘ K(dt/2) ∘ R(dt/2)`) compose invariants, symmetries,
and time-reversibility algebraically with one-line proofs.
-/

namespace Noether

/-- A parameterised state-transition stage `P → S → S`, separating read-only parameters `P`
from evolving state `S`. -/
structure Stage (P S : Type) where
  step : P → S → S

namespace Stage

variable {P P₁ P₂ S : Type}

/-- Identity stage (no-op on state). -/
def id (P S : Type) : Stage P S := ⟨fun _ s => s⟩

/-- Sequential composition of two stages sharing parameters `P`: run `f`, then `g`. -/
def comp (g f : Stage P S) : Stage P S :=
  ⟨fun p s => g.step p (f.step p s)⟩

/-- Sequential composition of two stages with independent parameters `P₁` and `P₂`. -/
def compProd (g : Stage P₂ S) (f : Stage P₁ S) : Stage (P₁ × P₂) S :=
  ⟨fun p s => g.step p.2 (f.step p.1 s)⟩

/-- Symmetric 3-stage Strang splitting: `A(dt/2) ∘ B(dt) ∘ A(dt/2)`. -/
noncomputable def strang (A B : Stage ℝ S) : Stage ℝ S :=
  ⟨fun dt s => A.step (dt / 2) (B.step dt (A.step (dt / 2) s))⟩

/-- Symmetric 5-stage multiphysics Strang splitting (as in `adirondax`):
`R(dt/2) ∘ K(dt/2) ∘ D(dt) ∘ K(dt/2) ∘ R(dt/2)`. -/
noncomputable def strang5 (R K D : Stage ℝ S) : Stage ℝ S :=
  strang R (strang K D)

/-- A stage conserves `inv : S → α` for every parameter `p`. -/
def Conserves {α : Type} (inv : S → α) (st : Stage P S) : Prop :=
  ∀ p s, inv (st.step p s) = inv s

/-- A stage preserves a state predicate `Q : S → Prop` for every parameter `p`. -/
def Preserves (Q : S → Prop) (st : Stage P S) : Prop :=
  ∀ p s, Q s → Q (st.step p s)

/-- A stage is equivariant under symmetry `sym : S → S` for every parameter `p`. -/
def Equivariant (sym : S → S) (st : Stage P S) : Prop :=
  ∀ p s, st.step p (sym s) = sym (st.step p s)

/-- A time-parameterised stage is time-reversible: stepping by `-dt` undoes stepping by `dt`. -/
def Reversible (st : Stage ℝ S) : Prop :=
  ∀ dt s, st.step (-dt) (st.step dt s) = s

/-! ## Composition laws -/

theorem conserves_comp {α : Type} {inv : S → α} {f g : Stage P S}
    (hf : f.Conserves inv) (hg : g.Conserves inv) : (comp g f).Conserves inv := fun p s => by
  simp only [comp, hg p, hf p]

theorem conserves_compProd {α : Type} {inv : S → α} {f : Stage P₁ S} {g : Stage P₂ S}
    (hf : f.Conserves inv) (hg : g.Conserves inv) : (compProd g f).Conserves inv := fun p s => by
  simp only [compProd, hg p.2, hf p.1]

theorem preserves_comp {Q : S → Prop} {f g : Stage P S}
    (hf : f.Preserves Q) (hg : g.Preserves Q) : (comp g f).Preserves Q := fun p s hs =>
  hg p _ (hf p s hs)

theorem preserves_compProd {Q : S → Prop} {f : Stage P₁ S} {g : Stage P₂ S}
    (hf : f.Preserves Q) (hg : g.Preserves Q) : (compProd g f).Preserves Q := fun p s hs =>
  hg p.2 _ (hf p.1 s hs)

theorem equivariant_comp {sym : S → S} {f g : Stage P S}
    (hf : f.Equivariant sym) (hg : g.Equivariant sym) : (comp g f).Equivariant sym := fun p s => by
  simp only [comp, hf p, hg p]

/-! ## Strang splitting laws -/

theorem conserves_strang {α : Type} {inv : S → α} {A B : Stage ℝ S}
    (hA : A.Conserves inv) (hB : B.Conserves inv) : (strang A B).Conserves inv := fun dt s => by
  show inv (A.step (dt / 2) (B.step dt (A.step (dt / 2) s))) = inv s
  rw [hA, hB, hA]

theorem preserves_strang {Q : S → Prop} {A B : Stage ℝ S}
    (hA : A.Preserves Q) (hB : B.Preserves Q) : (strang A B).Preserves Q := fun _ _ hs =>
  hA _ _ (hB _ _ (hA _ _ hs))

theorem equivariant_strang {sym : S → S} {A B : Stage ℝ S}
    (hA : A.Equivariant sym) (hB : B.Equivariant sym) : (strang A B).Equivariant sym := fun dt s => by
  show A.step (dt / 2) (B.step dt (A.step (dt / 2) (sym s))) =
    sym (A.step (dt / 2) (B.step dt (A.step (dt / 2) s)))
  rw [hA, hB, hA]

theorem reversible_strang {A B : Stage ℝ S}
    (hA : A.Reversible) (hB : B.Reversible) : (strang A B).Reversible := fun dt s => by
  show A.step (-dt / 2) (B.step (-dt) (A.step (-dt / 2) (A.step (dt / 2) (B.step dt (A.step (dt / 2) s))))) = s
  rw [neg_div, hA (dt / 2), hB dt, hA (dt / 2)]

theorem conserves_strang5 {α : Type} {inv : S → α} {R K D : Stage ℝ S}
    (hR : R.Conserves inv) (hK : K.Conserves inv) (hD : D.Conserves inv) :
    (strang5 R K D).Conserves inv :=
  conserves_strang hR (conserves_strang hK hD)

theorem preserves_strang5 {Q : S → Prop} {R K D : Stage ℝ S}
    (hR : R.Preserves Q) (hK : K.Preserves Q) (hD : D.Preserves Q) :
    (strang5 R K D).Preserves Q :=
  preserves_strang hR (preserves_strang hK hD)

theorem reversible_strang5 {R K D : Stage ℝ S}
    (hR : R.Reversible) (hK : K.Reversible) (hD : D.Reversible) :
    (strang5 R K D).Reversible :=
  reversible_strang hR (reversible_strang hK hD)

/-! ## Lifting to `iterate` and `whileLoop` -/

theorem conserves_iterate {α : Type} {inv : S → α} {st : Stage P S}
    (h : st.Conserves inv) (p : P) (s : S) (n : ℕ) :
    inv (iterate (st.step p) n s) = inv s :=
  iterate_preserves (h p) s n

theorem preserves_iterate {Q : S → Prop} {st : Stage P S}
    (h : st.Preserves Q) (p : P) {s : S} (hs : Q s) (n : ℕ) :
    Q (iterate (st.step p) n s) :=
  iterate_invariant (h p) hs n

theorem conserves_whileLoop {α : Type} {inv : S → α} {st : Stage P S}
    (h : st.Conserves inv) (cond : S → Bool) (p : P) (s : S) :
    inv (whileLoop cond (st.step p) s) = inv s :=
  whileLoop_preserves (h p) s

theorem preserves_whileLoop {Q : S → Prop} {st : Stage P S}
    (h : st.Preserves Q) (cond : S → Bool) (p : P) {s : S} (hs : Q s) :
    Q (whileLoop cond (st.step p) s) :=
  whileLoop_invariant (h p) hs

end Stage
end Noether

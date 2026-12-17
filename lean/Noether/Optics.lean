import Noether.Tensor
import Noether.Lemmas.Sum
import Noether.Tactic.Attr

/-!
# Optics and Grab-Drop Tapes for Reverse-Mode AD

Models differentiable kernels as reverse-mode optics `(fwd, jvp, vjp)` over real tensors (or any
inner-product space), together with grab-drop tape composition and checkpointing (`remat`).

Key theorems:
* `Optic.adjoint_comp`: the adjoint identity `⟨Jv, w⟩ = ⟨v, Jᵀw⟩` is preserved by grab-drop
  composition (chain rule for reverse-mode AD);
* `Optic.remat_vjp_eq`: checkpointed / rematerialized reverse-mode AD (`jax.checkpoint` /
  `jax.remat`) produces the exact same pullback as un-checkpointed reverse-mode AD in `ℝ`;
* `Optic.pullback_unique`: if two pullbacks both satisfy the adjoint identity against the same
  JVP on a tensor space, they are identical pointwise.
-/

namespace Noether

/-- Standard Euclidean inner product on tensors of arbitrary shape: `⟨a, b⟩ = ∑ i, a i * b i`. -/
def Tensor.inner {s : Shape} (a b : Tensor s) : ℝ := (a * b).sum

@[noether_simp] theorem Tensor.inner_def {s : Shape} (a b : Tensor s) :
    Tensor.inner a b = (a * b).sum := rfl

theorem Tensor.inner_comm {s : Shape} (a b : Tensor s) :
    Tensor.inner a b = Tensor.inner b a := by
  simp [Tensor.inner, mul_comm]

theorem Tensor.eq_of_inner_eq {s : Shape} {u v : Tensor s}
    (h : ∀ w : Tensor s, Tensor.inner w u = Tensor.inner w v) : u = v := by
  ext i
  have hi := h (fun j => if j = i then 1 else 0)
  simp only [Tensor.inner, Tensor.sum, Tensor.mul_apply] at hi
  simpa using hi

/-- A differentiable kernel modelled as a reverse-mode optic with explicit forward pass,
forward-mode directional derivative (`jvp`), and reverse-mode pullback (`vjp`). -/
structure Optic (A B : Type) where
  fwd : A → B
  jvp : A → A → B
  vjp : A → B → A

namespace Optic

/-- A reverse-mode optic satisfies the adjoint law with respect to inner products `ipA`, `ipB`
when `⟨J(x) v, w⟩ = ⟨v, Jᵀ(x) w⟩` for every primal `x`, tangent `v`, and cotangent `w`. -/
def Adjoint {A B : Type} (ipA : A → A → ℝ) (ipB : B → B → ℝ) (op : Optic A B) : Prop :=
  ∀ x v w, ipB (op.jvp x v) w = ipA v (op.vjp x w)

/-- Grab-drop tape composition of two optics:
the forward pass grabs the intermediate activation `y = f.fwd x` onto the tape;
the backward pass drops `y` in LIFO order to evaluate `g.vjp y w` then `f.vjp x`. -/
def comp {A B C : Type} (g : Optic B C) (f : Optic A B) : Optic A C where
  fwd x := g.fwd (f.fwd x)
  jvp x v := g.jvp (f.fwd x) (f.jvp x v)
  vjp x w :=
    let y := f.fwd x       -- grab onto tape
    let dy := g.vjp y w    -- drop from tape (LIFO)
    f.vjp x dy

/-- Checkpointed / rematerialized composition (`jax.checkpoint` / `jax.remat`):
does not store `y` on the tape during the forward pass, instead recomputing `f.fwd x` during
the backward pass. -/
def rematComp {A B C : Type} (g : Optic B C) (f : Optic A B) : Optic A C where
  fwd x := g.fwd (f.fwd x)
  jvp x v := g.jvp (f.fwd x) (f.jvp x v)
  vjp x w := f.vjp x (g.vjp (f.fwd x) w)

/-- **Checkpointing equivalence.** Over `ℝ`, rematerialized reverse-mode AD computes the exact
same primal, JVP, and pullback as tape-stored reverse-mode AD. -/
@[noether_simp] theorem rematComp_eq_comp {A B C : Type} (g : Optic B C) (f : Optic A B) :
    rematComp g f = comp g f := rfl

/-- **Compositional adjoint soundness (chain rule).** If `f` and `g` satisfy the adjoint law,
their grab-drop composition `g ∘ f` satisfies the adjoint law. -/
theorem adjoint_comp {A B C : Type}
    {ipA : A → A → ℝ} {ipB : B → B → ℝ} {ipC : C → C → ℝ}
    {f : Optic A B} {g : Optic B C}
    (hf : Adjoint ipA ipB f) (hg : Adjoint ipB ipC g) :
    Adjoint ipA ipC (comp g f) := by
  intro x v w
  show ipC (g.jvp (f.fwd x) (f.jvp x v)) w = ipA v (f.vjp x (g.vjp (f.fwd x) w))
  rw [hg (f.fwd x) (f.jvp x v) w, hf x v (g.vjp (f.fwd x) w)]

/-- **Uniqueness of discrete adjoints.** Two pullbacks that both satisfy the adjoint law against
the same JVP on a tensor space are equal pointwise. -/
theorem vjp_unique {sA sB : Shape} {f g : Optic (Tensor sA) (Tensor sB)}
    (hjvp : ∀ x v, f.jvp x v = g.jvp x v)
    (hf : Adjoint Tensor.inner Tensor.inner f)
    (hg : Adjoint Tensor.inner Tensor.inner g) :
    ∀ x w, f.vjp x w = g.vjp x w := by
  intro x w
  apply Tensor.eq_of_inner_eq
  intro v
  rw [← hf x v w, hjvp x v, hg x v w]

end Optic
end Noether

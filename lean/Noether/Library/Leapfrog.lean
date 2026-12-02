import Mathlib.Data.Real.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.LinearAlgebra.Matrix.Symmetric
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# The leapfrog's discrete energy

A staggered leapfrog for a pair of fields, E on whole steps and B on half steps:

    b' = b + dt F e
    M (e' - e) = - dt (P e' + Q e) + dt A b' + dt j

`M` is E's mass, `N` B's (the magnetic energy is `½ bᵀ N b`), `P` the losses taken on the new
field and `Q` those on the old, `j` a source. Centred losses `S` are `P = Q = S/2`; losses taken
wholly on the new field are `P = S`, `Q = 0`. When Ampère's operator is minus Faraday's
transposed against `N`, `A = - Fᵀ N`, the step holds the staggered energy

    H(e, b) = ½ eᵀ M e + ½ bᵀ N (b + dt F e) + (dt/4) eᵀ (P - Q) e

up to exactly the loss and the source's work at the midpoint field `ē = (e + e')/2`:

    H(e', b') = H(e, b) - dt ēᵀ (P + Q) ē + dt ēᵀ j.

With centred losses `H` is `½ eᵀ M e + ½ b⁻ᵀ N b⁺`, the B before the step against the B after
it, and not the energy of the fields at one instant. It bounds E exactly when
`dt² (F x)ᵀ N (F x) < 4 xᵀ M x` for every `x`, the leapfrog's Courant limit.

The step's E equation is only needed against `e' + e`, so rows held by an essential condition
on which both fields vanish (a perfect conductor) need not satisfy it.
-/

open Matrix

namespace Noether.Library.Leapfrog

variable {n m : Type*} [Fintype n] [Fintype m]

/-- The staggered energy of a state `(e, b)`, `b` half a step behind `e`. -/
noncomputable def energy (M P Q : Matrix n n ℝ) (N : Matrix m m ℝ) (F : Matrix m n ℝ)
    (dt : ℝ) (e : n → ℝ) (b : m → ℝ) : ℝ :=
  (1 / 2) * (e ⬝ᵥ M *ᵥ e) + (1 / 2) * (b ⬝ᵥ N *ᵥ (b + dt • F *ᵥ e))
    + dt / 4 * (e ⬝ᵥ (P - Q) *ᵥ e)

/-- A symmetric matrix's form is symmetric in its two vectors. -/
lemma form_comm {k : Type*} [Fintype k] (R : Matrix k k ℝ) (hR : Rᵀ = R) (u v : k → ℝ) :
    u ⬝ᵥ R *ᵥ v = v ⬝ᵥ R *ᵥ u := by
  rw [dotProduct_mulVec, ← mulVec_transpose, hR, dotProduct_comm]

/-- Moving a matrix across the dot product. -/
lemma transpose_across (F : Matrix m n ℝ) (x : n → ℝ) (y : m → ℝ) :
    x ⬝ᵥ Fᵀ *ᵥ y = (F *ᵥ x) ⬝ᵥ y := by
  rw [dotProduct_mulVec, vecMul_transpose]

/-- One step's energy balance: the loss and the source's work at the midpoint field. -/
theorem step (M P Q : Matrix n n ℝ) (N : Matrix m m ℝ) (F : Matrix m n ℝ) (A : Matrix n m ℝ)
    (hM : Mᵀ = M) (hP : Pᵀ = P) (hQ : Qᵀ = Q) (hN : Nᵀ = N) (hA : A = -(Fᵀ * N))
    (dt : ℝ) (e e' j : n → ℝ) (b b' : m → ℝ)
    (hb : b' = b + dt • F *ᵥ e)
    (he : (e' + e) ⬝ᵥ (M *ᵥ (e' - e) + dt • (P *ᵥ e' + Q *ᵥ e) - dt • A *ᵥ b' - dt • j) = 0) :
    energy M P Q N F dt e' b' = energy M P Q N F dt e b
      - dt * (((1 / 2 : ℝ) • (e' + e)) ⬝ᵥ (P + Q) *ᵥ ((1 / 2 : ℝ) • (e' + e)))
      + dt * (((1 / 2 : ℝ) • (e' + e)) ⬝ᵥ j) := by
  subst hA
  have nb := form_comm N hN
  have me := form_comm M hM e e'
  have pe := form_comm P hP e e'
  have qe := form_comm Q hQ e e'
  have tb : ∀ (x : n → ℝ) (y : m → ℝ), x ⬝ᵥ (Fᵀ * N) *ᵥ y = (F *ᵥ x) ⬝ᵥ N *ᵥ y := by
    intro x y; rw [← mulVec_mulVec, transpose_across]
  unfold energy
  rw [hb] at he ⊢
  simp only [mulVec_add, mulVec_sub, mulVec_smul, neg_mulVec, add_mulVec, sub_mulVec,
    dotProduct_add, add_dotProduct, dotProduct_sub, dotProduct_smul, smul_dotProduct,
    dotProduct_neg, smul_eq_mul, tb] at he ⊢
  simp only [me, pe, qe, nb b (F *ᵥ e), nb b (F *ᵥ e'), nb (F *ᵥ e) (F *ᵥ e')] at he ⊢
  linear_combination (1 / 2 : ℝ) * he

/-- Lossless and unforced, the staggered energy is held exactly. -/
theorem conserved (M : Matrix n n ℝ) (N : Matrix m m ℝ) (F : Matrix m n ℝ) (A : Matrix n m ℝ)
    (hM : Mᵀ = M) (hN : Nᵀ = N) (hA : A = -(Fᵀ * N)) (dt : ℝ) (e e' : n → ℝ) (b b' : m → ℝ)
    (hb : b' = b + dt • F *ᵥ e)
    (he : (e' + e) ⬝ᵥ (M *ᵥ (e' - e) - dt • A *ᵥ b') = 0) :
    energy M 0 0 N F dt e' b' = energy M 0 0 N F dt e b := by
  have h := step M 0 0 N F A hM (by simp) (by simp) hN hA dt e e' 0 b b' hb (by simpa using he)
  simpa using h

/-- With losses that only remove energy and no source, the staggered energy never grows. -/
theorem nonincreasing (M P Q : Matrix n n ℝ) (N : Matrix m m ℝ) (F : Matrix m n ℝ)
    (A : Matrix n m ℝ) (hM : Mᵀ = M) (hP : Pᵀ = P) (hQ : Qᵀ = Q) (hN : Nᵀ = N)
    (hA : A = -(Fᵀ * N)) (hloss : ∀ x, 0 ≤ x ⬝ᵥ (P + Q) *ᵥ x) (dt : ℝ) (hdt : 0 ≤ dt)
    (e e' : n → ℝ) (b b' : m → ℝ) (hb : b' = b + dt • F *ᵥ e)
    (he : (e' + e) ⬝ᵥ (M *ᵥ (e' - e) + dt • (P *ᵥ e' + Q *ᵥ e) - dt • A *ᵥ b') = 0) :
    energy M P Q N F dt e' b' ≤ energy M P Q N F dt e b := by
  have h := step M P Q N F A hM hP hQ hN hA dt e e' 0 b b' hb (by simpa using he)
  have := mul_nonneg hdt (hloss ((1 / 2 : ℝ) • (e' + e)))
  simp only [dotProduct_zero, mul_zero, add_zero] at h
  linarith

/-- Under the Courant condition `dt² (F x)ᵀ N (F x) ≤ 4 (1 - δ) xᵀ M x`, with no more loss on
the old field than the new, the staggered energy bounds `δ/2 eᵀ M e`: holding it, or letting it
fall, holds E. -/
theorem positive (M P Q : Matrix n n ℝ) (N : Matrix m m ℝ) (F : Matrix m n ℝ) (hN : Nᵀ = N)
    (hNpos : ∀ y, 0 ≤ y ⬝ᵥ N *ᵥ y) (hlead : ∀ x, 0 ≤ x ⬝ᵥ (P - Q) *ᵥ x) (dt δ : ℝ)
    (hdt : 0 ≤ dt)
    (hcfl : ∀ x, dt ^ 2 * ((F *ᵥ x) ⬝ᵥ N *ᵥ (F *ᵥ x)) ≤ 4 * (1 - δ) * (x ⬝ᵥ M *ᵥ x))
    (e : n → ℝ) (b : m → ℝ) :
    δ / 2 * (e ⬝ᵥ M *ᵥ e) ≤ energy M P Q N F dt e b := by
  have square := hNpos (b + (dt / 2) • F *ᵥ e)
  have nb := form_comm N hN b (F *ᵥ e)
  have c := hcfl e
  have s := mul_nonneg hdt (hlead e)
  unfold energy
  simp only [mulVec_add, mulVec_smul, dotProduct_add, add_dotProduct, dotProduct_smul,
    smul_dotProduct, smul_eq_mul] at square ⊢
  nlinarith

/-- The Courant condition is sharp: where `dt² (F x)ᵀ N (F x) > 4 xᵀ M x`, the state
`(x, -(dt/2) F x)` of a centred scheme has negative staggered energy, so no bound on it holds
E. -/
theorem sharp (M S : Matrix n n ℝ) (N : Matrix m m ℝ) (F : Matrix m n ℝ) (dt : ℝ) (x : n → ℝ)
    (hx : 4 * (x ⬝ᵥ M *ᵥ x) < dt ^ 2 * ((F *ᵥ x) ⬝ᵥ N *ᵥ (F *ᵥ x))) :
    energy M S S N F dt x (-(dt / 2) • F *ᵥ x) < 0 := by
  unfold energy
  simp only [sub_self, zero_mulVec, dotProduct_zero, mul_zero, add_zero, mulVec_add,
    mulVec_smul, dotProduct_add, dotProduct_smul, smul_dotProduct, smul_eq_mul, neg_mul]
  ring_nf
  ring_nf at hx
  nlinarith

end Noether.Library.Leapfrog

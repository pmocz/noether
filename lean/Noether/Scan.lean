import Noether.Lemmas.Sum

/-!
# Scans and time loops

`lax.scan` is modelled as a left fold.  The point of this file is
`iterate_invariant` / `scan_invariant`: an invariant proved for **one** step
lifts to the whole loop by induction.

This is what makes the library useful for PDE code.  Proving that a
finite-volume update conserves mass is one `simp` call; proving that a
thousand-step time loop conserves mass is then `exact iterate_invariant
step_conserves rfl` -- no extra work, and no dependence on the step count.
-/

namespace Noether

variable {C X : Type}

/-- `iterate f n c` applies `f` to `c` exactly `n` times.  This is what a
carry-only `lax.scan` (a time loop with no per-step inputs) lowers to. -/
def iterate (f : C → C) : ℕ → C → C
  | 0, c => c
  | (n + 1), c => f (iterate f n c)

@[simp] theorem iterate_zero (f : C → C) (c : C) : iterate f 0 c = c := rfl

/-- Not `@[simp]`: `simp` matches a literal step count against `n + 1`, so it would unroll a
thousand-step loop one step at a time instead of leaving it to `iterate_preserves`. -/
theorem iterate_succ (f : C → C) (n : ℕ) (c : C) :
    iterate f (n + 1) c = f (iterate f n c) := rfl

/-- **Loop invariance.**  If `P` survives one step, it survives `n` steps. -/
theorem iterate_invariant {P : C → Prop} {f : C → C} (hstep : ∀ c, P c → P (f c))
    {init : C} (h₀ : P init) : ∀ n, P (iterate f n init) := by
  intro n
  induction n with
  | zero => exact h₀
  | succ m ih => exact hstep _ ih

/-- A quantity preserved by one step is preserved by the loop. -/
theorem iterate_preserves {α : Type} {g : C → α} {f : C → C}
    (hstep : ∀ c, g (f c) = g c) (init : C) : ∀ n, g (iterate f n init) = g init := by
  intro n
  induction n with
  | zero => rfl
  | succ m ih => rw [iterate_succ, hstep, ih]

/-- A scan with per-step inputs `xs : Fin L → X`. -/
def scan (f : C → X → C) (init : C) : (L : ℕ) → (Fin L → X) → C
  | 0, _ => init
  | (m + 1), xs => f (scan f init m fun i => xs i.castSucc) (xs (Fin.last m))

@[simp] theorem scan_zero (f : C → X → C) (init : C) (xs : Fin 0 → X) :
    scan f init 0 xs = init := rfl

theorem scan_invariant {P : C → Prop} {f : C → X → C} (hstep : ∀ c x, P c → P (f c x))
    {init : C} (h₀ : P init) : ∀ (L : ℕ) (xs : Fin L → X), P (scan f init L xs) := by
  intro L
  induction L with
  | zero => intro _; exact h₀
  | succ m ih => intro xs; exact hstep _ _ (ih _)

/-- **Loop invariance with per-step inputs.**  If `P` survives a step whose input satisfies
`Q`, and every input does, `P` survives the loop.  This is what "the average never leaves a box
the parameters stay in" needs: the step is safe only because the parameter fed to it is. -/
theorem scan_invariant_of {P : C → Prop} {Q : X → Prop} {f : C → X → C}
    (hstep : ∀ c x, P c → Q x → P (f c x)) {init : C} (h₀ : P init) :
    ∀ (L : ℕ) (xs : Fin L → X), (∀ k, Q (xs k)) → P (scan f init L xs) := by
  intro L
  induction L with
  | zero => intro _ _; exact h₀
  | succ m ih =>
    intro xs hxs
    exact hstep _ _ (ih _ fun k => hxs k.castSucc) (hxs (Fin.last m))

theorem scan_preserves {α : Type} {g : C → α} {f : C → X → C}
    (hstep : ∀ c x, g (f c x) = g c) (init : C) :
    ∀ (L : ℕ) (xs : Fin L → X), g (scan f init L xs) = g init := by
  intro L
  induction L with
  | zero => intro _; rfl
  | succ m ih => intro xs; rw [scan, hstep, ih]

/-! ## Adaptive while loops (`lax.while_loop`)

We do not prove termination: `whileSteps cond body init` is an opaque step count `ℕ`, and
`whileLoop cond body init` is `iterate body (whileSteps cond body init) init`. Every one-step
invariant and conservation law therefore lifts to the whole loop by induction, with no
termination proof and no extra axioms. -/

/-- Opaque step count of a `lax.while_loop`. -/
opaque whileSteps (cond : C → Bool) (body : C → C) (init : C) : ℕ

/-- `lax.while_loop` modelled as `iterate` for an opaque number of steps. -/
def whileLoop (cond : C → Bool) (body : C → C) (init : C) : C :=
  iterate body (whileSteps cond body init) init

/-- **While-loop invariance.**  If `P` survives one step, it survives the whole `while_loop`. -/
theorem whileLoop_invariant {P : C → Prop} {cond : C → Bool} {body : C → C}
    (hstep : ∀ c, P c → P (body c)) {init : C} (h₀ : P init) :
    P (whileLoop cond body init) :=
  iterate_invariant hstep h₀ (whileSteps cond body init)

/-- A quantity preserved by one step is preserved by the whole `while_loop`. -/
theorem whileLoop_preserves {α : Type} {g : C → α} {cond : C → Bool} {body : C → C}
    (hstep : ∀ c, g (body c) = g c) (init : C) :
    g (whileLoop cond body init) = g init :=
  iterate_preserves hstep init (whileSteps cond body init)

/-- First-component specialization of `whileLoop_preserves`, for a carry `(state, t)`. -/
theorem whileLoop_preserves_fst {C₁ C₂ α : Type} {g : C₁ → α}
    {cond : C₁ × C₂ → Bool} {body : C₁ × C₂ → C₁ × C₂}
    (hstep : ∀ c, g (body c).1 = g c.1) (init₁ : C₁) (init₂ : C₂) :
    g (whileLoop cond body (init₁, init₂)).1 = g init₁ :=
  whileLoop_preserves (g := fun c => g c.1) hstep (init₁, init₂)

/-! ## Opaque implicit solves (`lax.custom_root`)

`customRoot solver params init` is an opaque value of the same type as `init`, deterministic in
the solver, its parameters and the initial guess. `solver` is a hash of the solver's program: two
solves are the same value only when they run the same one. A theorem proved about a kernel containing `customRoot` holds for
**every** possible solver output — including an unconverged iterative solve (such as
early-stopped GMRES or CG). -/

/-- Opaque root returned by `lax.custom_root`. -/
opaque customRoot {α β : Type} (_solver : ℕ) (_params : β) (init : α) : α := init

end Noether

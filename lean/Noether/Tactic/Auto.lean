import Noether.Lemmas.Sum
import Noether.Lemmas.Positivity
import Noether.Scan
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# `noether_auto`

The tier-1 automation.  It normalises with the `noether_simp` set -- which holds
both the `Tensor` reduction lemmas and the equation lemmas of generated
definitions -- and then tries the standard closers.

There are four shapes of goal it knows about:

* **reduction goals** (`Conserves`): keep `roll` outside the sum so `sum_roll`
  fires, then close by `ring1`;
* **equivariance goals**: add the `noether_equiv` set, which pushes `roll`
  inward until both sides meet;
* **pointwise goals** (`Linear`, `Preserves`): `funext` down to real arithmetic
  and let `ring1`/`linarith` finish, treating `t.roll k i` as an atom;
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

/-- Lift a one-step property through a `Noether.iterate` / `Noether.scan` loop. -/
macro "noether_loop" : tactic =>
  `(tactic|
    (simp only [noether_simp]
     first
       | (apply Noether.iterate_preserves
          intro c
          first | (simp [noether_simp]; done) | (simp [noether_simp]; ring1; done))
       | (apply Noether.scan_preserves
          intro c x
          first | (simp [noether_simp]; done) | (simp [noether_simp]; ring1; done))
       | (apply Noether.iterate_invariant
          intro c
          first | (simp [noether_simp]; done) | (simp [noether_simp]; ring1; done))))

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
    (simp only [noether_simp]
     repeat' first
       | assumption
       | apply Noether.Tensor.Nonneg.add
       | apply Noether.Tensor.Nonneg.replicate_mul
       | apply Noether.Tensor.Nonneg.const
       | apply Noether.Tensor.Nonneg.mul
       | apply Noether.Tensor.Nonneg.roll
       | linarith))

/-- The strict counterpart of `noether_nonneg`. -/
macro "noether_positive" : tactic =>
  `(tactic|
    (simp only [noether_simp]
     repeat' first
       | assumption
       | apply Noether.Tensor.Pos.add
       | apply Noether.Tensor.Pos.replicate_mul
       | apply Noether.Tensor.Pos.roll
       | linarith))

/-- Either pointwise sign property. -/
macro "noether_pos" : tactic =>
  `(tactic| first | (noether_nonneg; done) | (noether_positive; done))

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
              (first | rfl | (linarith; done) | (nlinarith; done) | (ring_nf; done)))))

/-- Tier-1 proof automation for generated obligations. -/
macro "noether_auto" : tactic =>
  `(tactic|
    (first
       -- Tried BEFORE `intros`: `Nonneg t` unfolds to `∀ i, 0 ≤ t i`, so a
       -- greedy `intros` would introduce the index and destroy the structure
       -- `noether_pos` decomposes.  Theorem binders are already in context.
       | (noether_pos; done)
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
       -- time loops
       | (noether_loop; done)
       -- piecewise pointwise goals: limiters, clamps, `jnp.where`
       | (noether_split; done))))

end Noether

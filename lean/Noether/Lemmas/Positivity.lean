import Noether.Lemmas.Sum

/-!
# Pointwise sign properties

`Nonneg t` is just `∀ i, 0 ≤ t i`, but naming it turns a positivity proof into a
*structural* one: the lemmas below say how non-negativity composes through the
operations a kernel is built from, so `noether_pos` can decompose the goal by
repeated `apply` and hand the leftover scalar side conditions (`0 ≤ 1 - 2*k`)
to `linarith`.

Proving it as a raw `∀ i, ...` instead would require instantiating the
hypothesis at every index term in the goal, which no standard tactic does.
-/

namespace Noether.Tensor

variable {s : Shape} {n : ℕ}

/-- Every entry is non-negative. -/
def Nonneg (t : Tensor s) : Prop := ∀ i, 0 ≤ t i

/-- Every entry is strictly positive. -/
def Pos (t : Tensor s) : Prop := ∀ i, 0 < t i

theorem Nonneg.of_forall {t : Tensor s} (h : ∀ i, 0 ≤ t i) : Nonneg t := h
theorem Nonneg.apply {t : Tensor s} (h : Nonneg t) (i : Idx s) : 0 ≤ t i := h i
theorem Pos.apply {t : Tensor s} (h : Pos t) (i : Idx s) : 0 < t i := h i
theorem Pos.nonneg {t : Tensor s} (h : Pos t) : Nonneg t := fun i => (h i).le

/-! ## Composition -/

theorem Nonneg.add {a b : Tensor s} (ha : Nonneg a) (hb : Nonneg b) :
    Nonneg (a + b) := fun i => add_nonneg (ha i) (hb i)

theorem Nonneg.mul {a b : Tensor s} (ha : Nonneg a) (hb : Nonneg b) :
    Nonneg (a * b) := fun i => mul_nonneg (ha i) (hb i)

-- `replicate` is written `_root_.Noether.Tensor.replicate` throughout this
-- section: declaring `Nonneg.replicate` opens a `Nonneg` namespace in which the
-- bare name would resolve to the lemma being defined rather than to the tensor
-- constructor.
theorem Nonneg.const {c : ℝ} (hc : 0 ≤ c) :
    Nonneg (_root_.Noether.Tensor.replicate c : Tensor s) :=
  fun _ => hc

/-- The workhorse: a broadcast scalar weight times a non-negative tensor.  This
is the shape every convex-combination stencil takes after lowering. -/
theorem Nonneg.replicate_mul {c : ℝ} {t : Tensor s} (hc : 0 ≤ c) (ht : Nonneg t) :
    Nonneg ((_root_.Noether.Tensor.replicate c : Tensor s) * t) :=
  fun i => mul_nonneg hc (ht i)

theorem Nonneg.smul {c : ℝ} {t : Tensor s} (hc : 0 ≤ c) (ht : Nonneg t) :
    Nonneg (c • t) := fun i => mul_nonneg hc (ht i)

/-- A cyclic shift only permutes entries, so it preserves any pointwise sign. -/
theorem Nonneg.roll {t : Tensor [n]} (ht : Nonneg t) (k : ℤ) : Nonneg (t.roll k) :=
  fun _ => ht _

theorem Pos.add {a b : Tensor s} (ha : Pos a) (hb : Pos b) : Pos (a + b) :=
  fun i => add_pos (ha i) (hb i)

theorem Pos.replicate_mul {c : ℝ} {t : Tensor s} (hc : 0 < c) (ht : Pos t) :
    Pos ((_root_.Noether.Tensor.replicate c : Tensor s) * t) :=
  fun i => mul_pos hc (ht i)

theorem Pos.roll {t : Tensor [n]} (ht : Pos t) (k : ℤ) : Pos (t.roll k) :=
  fun _ => ht _

/-- `pow` over a positive base, the domain its side condition asks for, keeps it positive. -/
theorem Pos.rpow {a b : Tensor s} (ha : Pos a) : Pos (map₂ (fun x y => x ^ y) a b) :=
  fun i => Real.rpow_pos_of_pos (ha i) _

theorem Nonneg.rpow {a b : Tensor s} (ha : Nonneg a) : Nonneg (map₂ (fun x y => x ^ y) a b) :=
  fun i => Real.rpow_nonneg (ha i) _

/-! `min` and `max`, as clamps and limiters use them: `jnp.clip(u, 0, 1)` lowers to
`map₂ min (replicate 1) (map₂ max (replicate 0) u)`. -/

theorem Nonneg.map₂_min {a b : Tensor s} (ha : Nonneg a) (hb : Nonneg b) :
    Nonneg (map₂ min a b) := fun i => le_min (ha i) (hb i)

theorem Nonneg.map₂_max_left {a b : Tensor s} (ha : Nonneg a) : Nonneg (map₂ max a b) :=
  fun i => le_max_of_le_left (ha i)

theorem Nonneg.map₂_max_right {a b : Tensor s} (hb : Nonneg b) : Nonneg (map₂ max a b) :=
  fun i => le_max_of_le_right (hb i)

theorem Pos.map₂_min {a b : Tensor s} (ha : Pos a) (hb : Pos b) : Pos (map₂ min a b) :=
  fun i => lt_min (ha i) (hb i)

theorem Pos.map₂_max_left {a b : Tensor s} (ha : Pos a) : Pos (map₂ max a b) :=
  fun i => lt_max_of_lt_left (ha i)

theorem Pos.map₂_max_right {a b : Tensor s} (hb : Pos b) : Pos (map₂ max a b) :=
  fun i => lt_max_of_lt_right (hb i)

theorem Pos.const {c : ℝ} (hc : 0 < c) : Pos (_root_.Noether.Tensor.replicate c : Tensor s) :=
  fun _ => hc


/-! ## Consequences -/

theorem Nonneg.sum_nonneg {t : Tensor s} (h : Nonneg t) : 0 ≤ t.sum :=
  Finset.sum_nonneg fun i _ => h i

/-! ## Opacity

`Nonneg` and `Pos` are opaque to unification from here on.

Without this, `apply Nonneg.add` against a `Pos` goal (or vice versa) makes
`isDefEq` unfold both predicates down to `Real.le` / `Real.lt`, which are
quotient constructions -- the search then runs for millions of heartbeats before
failing.  Making them irreducible turns that into an instant head mismatch,
while `apply` still unifies on the `Nonneg`/`Pos` head syntactically. -/

attribute [irreducible] Nonneg Pos

end Noether.Tensor

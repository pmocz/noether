# Noether — Design Document

**Prove mathematical properties of JAX code, via Lean 4 + Mathlib.**

Status: design. Nothing implemented yet.

---

## 1. What this is

You write a numerical kernel in JAX. You believe it has a mathematical property —
your finite-volume update is conservative, your limiter preserves positivity, your
smoother is linear, your integrator is time-reversible. Today you check that with a
test at one grid size and one random seed.

Noether turns the belief into a theorem:

```python
import jax.numpy as jnp
import noether as nth
from noether import numpy as nnp, Real


@nth.prove(nth.Conserves(nth.sum, of="u"))
def fv_step(u: Real["n"], lam: Real[()]) -> Real["n"]:
    F = 0.5 * u**2
    return u - lam * (F - nnp.roll(F, 1))
```

```
$ noether check
fv_step
  ✓ conserves ∑u        (for all n, for all u : Fin n → ℝ, for all lam : ℝ)   auto, 1.4s
1 proved, 0 admitted, 0 failed.
```

The checkmark means Lean verified, for **every** array length and **every** input,
that `∑ fv_step(u, lam) = ∑ u`. Not sampled. Proved.

The name: Noether's theorem ties symmetries to conservation laws. That is
literally the shape of the flagship proof here — translation equivariance of the
flux (`roll` commutes with the update) is what makes the sum telescope. The
property library is organized along the same axis: symmetries in, invariants out.

### Non-goals

- Not a floating-point verifier. See §2.
- Not an autoformalizer. Noether translates code mechanically; it does not
  invent statements or search for proofs beyond a fixed tactic set.
- Not a general JAX compiler. Unsupported primitives are a hard error, never a
  silent approximation.

---

## 2. Trust model — read this first

**Noether proves theorems about the real-arithmetic idealization of your code.**
Every `f32`/`f64` becomes an `ℝ`. This is a deliberate modeling choice, and it is
the single most important thing a user must understand. Concretely, Noether's
theorems are silent about:

| Assumption | What it hides |
|---|---|
| Floats ≡ ℝ | Rounding, overflow, underflow, catastrophic cancellation |
| `+` is associative | Real reduction order, `jnp.sum` tree-reduction, GPU nondeterminism |
| No NaN/Inf | `0/0`, `inf - inf`, propagation through `select` |
| ℝ division | Lean defines `x/0 = 0`; JAX gives `inf`. See §9.3 |

A conservation proof in Noether says the *algorithm* conserves. Real
`float32` execution will drift by O(eps·n) regardless. That is still a strongly
useful statement — it separates "my scheme is wrong" from "my scheme is
fine and this is roundoff," which is exactly the bug class that eats days.

### 2.1 Float semantics (`Rounded`)

`Rounded(prop)` opts one claim out of the ℝ idealization. The emitter writes a second
definition of the kernel, `k_fl fmt`, the same let-chain with every `+ - * /` and `sqrt` wrapped
in `fl fmt` (`fmt.rnd` for a scalar) and every nonzero literal rounded. Moves, picks and
negations (`roll`, `rev`, `select`, `max`, `neg`, ...) stay exact: they return one of their
operands, or its negation, and those are floats. An operation with no correctly rounded model
(`exp`, `log`, `tanh`, reductions, loops) is a hard error.

The theorem is stated for an abstract `Noether.Float.Format`: a rounding map that is monotone,
odd and idempotent, with relative error `u` and absolute error `eta`, exact relative error on a
sum of floats. `NoetherFloat.ofFloatLib` proves those fields from FloatLib's IEEE binary model
(`Model.roundAt`), so every generated theorem holds at binary32, binary64, binary16 and bfloat16.
Keeping FloatLib out of the core library keeps every generated module buildable without it. The
model leaves out overflow (no upper exponent bound), fused multiply-add contraction, and
flush-to-zero. `Format.exact`, whose rounding is the identity, is a format too, and `k_fl exact`
is the real kernel: a float claim proved for every format includes the real one.

A theorem is about the program run one operation at a time, each rounded once: what NumPy and
eager JAX compute. XLA's optimized CPU code is not always that program. Its LLVM backend fuses
some `a * b + c` into one fused multiply-add, and decides per copy of an expression in a fused
loop, so cells of one array can round differently. On a Rusanov Euler step (jax 0.12.1, arm64)
the jitted step broke mirror symmetry in 380 of 500 random states, while NumPy and eager JAX
kept it in all of them; `--xla_backend_optimization_level=0` happened to restore it. No XLA flag
turns the contraction off.

What the three kinds of claim become:

- **Conservation** becomes a drift bound. Python walks the let-chain backwards from the result
  carrying each value's weight in the sum: `+` passes the weight to both operands, `-` negates
  it for the second, a `roll` passes it through, `replicate c *` multiplies it by `c`. A rounding
  reached with a nonzero weight is a site. What is left must be weight 1 on the conserved
  input, which is the real identity. The bound is the sum over sites of `|weight|` times the
  site's error: `u · asum(arg)` for an add or subtract of floats (`Format.err_add`), plus
  `card · eta` for a product or quotient. The flux in `u - (F - roll F)` gets weight 0, so its
  rounding drops out. The proof is generated with the bound: one `err_fl_*` fact per site, the
  exact identity by `simp` and `ring`, and a chain of `abs_wsum_step`.
- **Pointwise orders** keep their statement. At each index the proof follows each rounding with
  `Format.le_rnd`/`Format.rnd_le` against the floats around it: 0, the floats the operation
  reads, and the claim's own scalars. It splits on the sign of every value a later product
  reads. A bound that does not survive rounding makes the proof fail, and
  `NoetherFloat.lean` proves binary32 counterexamples for the examples' failing claims.
- **Mirror symmetry of several fields** (`Equivariant(under=g, in_=(...))`, `g` reflecting each
  field and maybe negating it) is stated about the float definition itself,
  `k_fl fmt (g x) = g (k_fl fmt x)`, with no hypotheses: division and square root are total in
  Lean. The proof goes binding by binding. Python finds, for each value the mirrored run
  computes, the original run's value at the same binding that it mirrors:
  `Noether.Float.mir keeps d t`, `t` shifted by `d`, reflected, and negated unless `keeps`. A
  shift moves `d` by `-2k`. A two-sided operation such as a face flux meets its cells in the
  other order, and is matched with its arguments swapped where it commutes. A subtract swaps
  with its sign flipped, as `fl (b - a) = -fl (a - b)`. One lemma of `Noether/Float/Mirror.lean`
  per binding proves each step, with `mir.shift` restating an argument against the original's
  own shift. When nothing matches, the scheme is lopsided at that binding, and the proof ends in
  `fail` naming it, so Lean reports the failure.
- **Equivariance** keeps its equation. The proof unfolds both sides, pushes the symmetry through
  `fl` and the shifts (`rev_fl`, `rev_roll`), and normalizes every rounded argument with
  `ring_nf`. Two roundings of the same real are the same float, so it succeeds exactly when the
  program rounds the same reals in the same nesting on the mirrored data.

Beyond the ℝ idealization there is a second trusted layer: **the primitive
model**. Noether asserts, without proof, that `Noether.Ops.mul` means what
`lax.mul_p` means. §12 describes the differential testing that keeps that layer
honest, but it remains trusted code, not verified code.

Every run emits a **trust ledger** (`noether status`) listing: admitted
theorems, `sorry`s, side conditions discharged by assumption, and primitives
whose model is untested. Nothing is hidden behind a green checkmark.

---

## 3. User-facing API

### 3.1 Two layers

**Layer 1 — named properties.** Covers the common cases, reads like intent:

```python
@nth.prove(
    nth.Conserves(nth.sum, of="u"),
    nth.Equivariant(under=nnp.roll, in_="u"),
    nth.Positive(given=nth.Positive("u")),
    assume=[lambda u, lam: lam > 0],
)
def fv_step(u: Real["n"], lam: Real[()]) -> Real["n"]: ...
```

**Layer 2 — explicit theorem.** For anything the library doesn't name:

```python
@nth.theorem
def flux_bounded(u: Real["n"], lam: Real[()]):
    nth.assume(lam > 0)
    out = fv_step(u, lam)
    return nth.forall_idx(lambda i: nth.le(out[i], nth.max(u)))
```

The body is traced. Value-level expressions (`fv_step(u, lam)`, `nth.max(u)`)
go through JAX and become IR. Only the propositional skeleton —
`nth.eq/le/lt/and_/implies/forall_idx/exists_idx` — is Noether's own AST. That
factoring matters: users write ordinary JAX for the math and touch a
five-symbol DSL only for the logic.

### 3.2 Shape polymorphism

`Real["n"]` triggers `jax.export.symbolic_shape("n")`, so the emitted theorem is
`∀ (n : ℕ), ...`. `Real[128]` proves it only at 128 and says so in the report.
Verified working on JAX 0.6.0. Shape *arithmetic* (`Real["2*n+1"]`) is supported
by the symbolic-dim algebra and lowers to Lean naturals.

### 3.3 The property library

Each entry is a combinator that expands to a Layer-2 spec, so the library is
just a lookup table — users can add their own.

| Property | Statement |
|---|---|
| `Conserves(R, of=x)` | `R(f(x)) = R(x)` — sum, mass, momentum, energy |
| `Equivariant(under=g, in_=x)` | `f(g x) = g (f x)` — translation, reflection, permutation |
| `Invariant(under=g, in_=x)` | `f(g x) = f(x)` — a statistic that cannot see a shift |
| `Linear(in_=x)` | `f(a·x + b·y) = a·f(x) + b·f(y)` |
| `Homogeneous(degree=k)` | `f(λx) = λᵏ f(x)` |
| `Preserves("nonneg" \| "positive")` | sign preservation |
| `MaximumPrinciple` | `min x ≤ (f x)ᵢ ≤ max x` — TVD-adjacent |
| `Idempotent` | `f∘f = f` |
| `RoundTrip(inverse=g)` | `g∘f = id` |
| `Reversible(negate= \| flip=)` | a step run backwards returns to its start |
| `ConsistentFlux(physical=f)` | `F(u, u) = f(u)` |
| `FixedPoint(when=...)` | `f(x) = x` in a steady state |
| `KeepsConstraint(c)` | `c∘f = c`, or `c x = 0 → c (f x) = 0` |
| `Annihilates(after=g)` | `f∘g = 0` |
| `PartitionOfUnity` / `Distribution` | `Σ f(x) = 1`, and entries `≥ 0` |
| `Bounded(lo, hi, given=)` | every entry of `f x` in `[lo, hi]` when `x` is in its box |
| `InvariantRegion(region)` | `x ∈ R → f x ∈ R` |
| `Monotone(in_=x)` | `x ≤ y → f x ≤ f y` pointwise |
| `SelfAdjoint` / `Dissipative` | `⟨f u, v⟩ = ⟨u, f v⟩` / `⟨u, f u⟩ ≤ 0` |
| `SummationByParts(adjoint=g)` | `⟨f u, v⟩ = -⟨u, g v⟩` |
| `CorrectDerivative(of=g, wrt=x)` | `HasDerivAt g (f x) x` |
| `ThermoConsistent`, `Accurate` | an EoS's Maxwell relations; a stencil's order |

Planned: `Commutes(g)` (`f∘g = g∘f`), `Symmetric` (`f(x)ᵀ = f(x)`), `Exact(on=polynomials(k))`
(reproduces degree ≤ k exactly). A one-step invariant `P(x) → P(f x)` of a scan carry is a
`Custom`, `Preserves` or `InvariantRegion`.

The structural identities (`Invariant` to `Distribution`) take a kernel that returns a tuple
and compare field by field, calling it inline, since Lean has no tuple-valued definition to
call. Their proofs are algebra on the kernel's definition. Two tactics were added for them:
`softmax_sum_one`, a `noether_simp` lemma for normalised exponentials on a non-empty shape, and
`noether_eq_hyps`, which takes a tensor equation among the hypotheses down to one index and
lets `linarith` combine it with the goal.

The analysis properties (`Bounded` to `CorrectDerivative`) brought two more. `noether_box`
proves a bound, a sign or an order entry by entry: it goes down to one index, instantiates each
`∀ j` hypothesis at every point the goal reads, rolled neighbours included, adds the range of
each `sigmoid`, `tanh` and `exp`, and lets `nlinarith` multiply a weight's sign into a
neighbour's bound. Interval arithmetic would not do: it loses that `u - c (u - roll u)` is a
convex combination. `noether_energy` proves the sum-of-products identities and inequalities. It
rewrites each product to `c * Σ (u * roll v k)`, moving every shift to the right factor with
`Σ (roll a k) b = Σ a (roll b (-k))`, which is summation by parts on a periodic grid. An identity
is then `ring`; an inequality is `nlinarith`, given `Σ u (roll u k) ≤ Σ u²` for each cross
term. Both work on one-dimensional periodic grids: `roll0` and `roll1` have no
summation-by-parts lemma yet.

`noether_step` also proves a subject written out inline, as a field of a tuple-returning
kernel is: with no `let`s to walk forward, it applies the specs backwards, one per operation.

`Conserves` and `Preserves` alone cover most of what a PDE person wants.

---

## 4. Pipeline

```
  decorated Python fn
        │  jax.make_jaxpr, symbolic shapes
        ▼
     jaxpr  ──────────► [re-idiomatization pass]        §6
        │                recover roll / diff / mean
        ▼
   Noether IR          typed, shape-checked, pure       §5
        │  simplify: DCE, let-inline, const-fold
        ├──────────────► numpy reference interpreter ──► differential test vs JAX  §12
        ▼
  Lean 4 terms + theorem statements                     §8
        │  write Generated/*.lean
        ▼
     lake build  ──► parse diagnostics ──► report + cache   §10
```

---

## 5. The Noether IR

Why not emit Lean straight from the jaxpr? Because jaxpr is a flat let-chain of
~200 device-oriented primitives with no stable surface, and because the
transformations that make proofs *possible* (§6) need a representation you can
pattern-match on. The IR is the contract between a churning frontend and a
stable backend.

```python
# noether/ir/core.py
Shape = tuple[Dim, ...]  # Dim = int | SymDim
Dtype = Real | Int | Bool

Expr = Var | Lit | Prim | Let | Lam | Scan | Cond | Tuple | Proj


@dataclass(frozen=True)
class Prim:
    op: str  # canonical name, not a jax primitive name
    args: tuple[Expr, ...]
    params: Mapping[str, Any]  # static: axis, limits, ...
    ty: Type  # shape + dtype, always populated
```

Properties held by construction:
- **Total.** Every op is defined on all inputs; partiality becomes a side
  condition (§9.3), never a trap representation.
- **Shape-checked.** Every node carries its type; a `check()` pass validates the
  whole tree. Emission never has to guess a shape.
- **Closed under the ops in the registry**, which is explicit and small. An
  unregistered primitive raises `UnsupportedPrimitive` naming the op, the source
  line, and the nearest supported alternative.

`pjit`/`closed_call` sub-jaxprs become **separate Lean definitions**, not
inlined. This is a proof-engineering decision: it keeps generated Lean readable
and lets a lemma about a helper be reused by every caller.

---

## 6. Preserving idiom — the central problem

Tracing `u - lam*(F - jnp.roll(F,1))` at symbolic length `n` gives:

```
e:f32[n] = pjit[name=_roll_static jaxpr={
    f:f32[- mod(- 1, n) + n] = slice[start_indices=(mod(- 1, n),) ...] d
    g:f32[mod(- 1, n)]       = slice[start_indices=(0,) ...] d
    e:f32[n]                 = concatenate[dimension=0] f g }]
```

Lowering that literally yields a Lean statement about a concatenation of two
slices whose lengths are `mod(-1,n)` and `n - mod(-1,n)`. It is *true*, and it is
hopeless: the telescoping argument is buried under symbolic modular index
arithmetic, and `noether_auto` will never find it. **Faithful lowering is not
sufficient; the IR must recover the idiom the author wrote.** Two mechanisms:

### 6.1 `noether.numpy` — structure-preserving shims (primary)

`nnp.roll`, `nnp.diff`, `nnp.mean`, `nnp.softmax` are real `jax.core.Primitive`s
whose impl/abstract-eval/JVP/transpose/batching rules defer to the `jnp`
version. Code still runs, jits, and differentiates identically — but the jaxpr
contains a single `noether_roll[shift=1, axis=0]` node, which lowers to
`Tensor.roll` and hits `sum_roll` directly.

Cost to the user: one import swap on the ops that matter. Benefit: proofs go
through. This is the recommended path and what the examples use.

### 6.2 Peephole re-idiomatization (fallback)

For unmodified `jnp` code, a pattern-matching pass over the IR recognizes known
lowerings — the slice/slice/concatenate above, `sum(x)/n → mean`,
`x[1:] - x[:-1] → diff` — and lifts them back to atomic ops. Best-effort, and
the report says exactly what was lifted:

```
fv_step: lifted 1 idiom (slice;slice;concatenate → roll @ line 12)
         hint: `from noether import numpy as nnp` makes this exact
```

Both paths converge on the same IR, so §8 onward is unaffected.

---

## 7. The Lean model of arrays

Shape-indexed total functions. Nothing partial, nothing computable-but-awkward.

```lean
def Idx : List ℕ → Type
  | []      => Unit
  | n :: s  => Fin n × Idx s

instance : (s : List ℕ) → Fintype (Idx s)   -- by structural recursion

def Tensor (s : List ℕ) : Type := Idx s → ℝ

def Tensor.sum (t : Tensor s) : ℝ := ∑ i : Idx s, t i
def Tensor.map₂ (f : ℝ → ℝ → ℝ) (a b : Tensor s) : Tensor s := fun i => f (a i) (b i)
```

Why this and not `Matrix`, `List ℝ`, or `Vector`:

- Everything is a function, so `funext` + `simp` is the whole rewriting story.
- `Idx s` is a `Fintype`, so `Finset.sum` and every Mathlib lemma about it apply
  with no glue.
- Shapes are `List ℕ`, so rank-polymorphism is free and shape mismatches are
  type errors — but Python already computed every shape, so those errors are
  emitter bugs, not user-facing.
- No dependent-length `List` misery, no `Option` from indexing.

Cost: `Tensor` is noncomputable-ish for `#eval`. §12.2 addresses that with a
parallel `Float` model used only for testing.

### 7.1 The lemma that does the work

```lean
def Tensor.roll (t : Tensor [n]) (k : ℤ) : Tensor [n] := fun i => t (rollIdx n k i)

theorem Tensor.sum_roll (t : Tensor [n]) (k : ℤ) : (t.roll k).sum = t.sum
```

`rollIdx n k` is a bijection `Fin n ≃ Fin n` (cyclic shift, via `ZMod n`), so
this is `Equiv.sum_comp`. One line. And it is the entire mathematical content of
"the fluxes telescope on a periodic grid."

Support lemmas, all `@[simp]` in the `noether_simp` set:

```lean
Tensor.sum_add, sum_sub, sum_smul, sum_zero, sum_neg
Tensor.roll_add, roll_roll, roll_zero
Tensor.sum_roll                       -- the star
Tensor.concat_sum, slice_sum          -- for the un-idiomatized path
```

### 7.2 Scan

`lax.scan` lowers cleanly (verified: `num_consts` / `num_carry` / `length` are
right there in the jaxpr):

```lean
def scan (f : C → X → C) (init : C) (xs : Fin L → X) : C := ...  -- left fold

theorem scan_invariant {P : C → Prop} (hstep : ∀ c x, P c → P (f c x)) (h₀ : P init) :
    P (scan f init xs)
```

That meta-lemma is why `Invariant` is in the property library: a conservation
proof for one step lifts to a proof for a thousand timesteps by
`exact scan_invariant step_conserves h₀`. Time-loop conservation is then *free*
once the step is proved — which is the whole value proposition for PDE users.

---

## 8. Emission

```lean
-- lean/Noether/Generated/FvStep.lean   -- GENERATED, do not edit
-- noether-ir-hash: 3f9a1c...
import Noether

namespace Noether.Generated
variable {n : ℕ}

def fv_step (u : Tensor [n]) (lam : ℝ) : Tensor [n] :=
  let F := u.map (fun x => 0.5 * x ^ 2)
  u - lam • (F - F.roll 1)

theorem fv_step_conserves (u : Tensor [n]) (lam : ℝ) :
    (fv_step u lam).sum = u.sum := by
  noether_auto
```

Design points:

- **`let` per IR binding**, preserving names from the Python source where legal.
  Generated Lean should be reviewable by the person who wrote the Python; that
  is the difference between a tool people trust and a tool people tolerate.
- **A source map** (`.noether/srcmap.json`) links every Lean line to a
  `file:line` in Python, so a failed proof points at the loop that broke it.
- **Statement hash in a comment**, for staleness detection (§9.2).
- **One module per decorated function**, so a change recompiles one file.

---

## 9. Proofs

### 9.1 Three tiers

1. **`noether_auto`** — a macro: `simp [noether_simp]` to normalize sums,
   rolls and elementwise ops, then `ring`/`linarith`/`positivity`/`omega`. This
   should close all of `Conserves`, `Linear`, `Equivariant`, and easy
   `Positive`. Target: the FV example proves with zero user Lean.
2. **Sidecar manual proof** — when auto fails, Noether writes a stub to
   `lean/Proofs/FvStep.lean` (once, never overwritten) and the user proves it in
   Lean. Generated statements and human proofs live in **different files**; a
   regeneration must never be able to destroy a proof someone spent an afternoon
   on.
3. **`admit=True`** — records an explicit axiom. Legal, loud, and listed in the
   trust ledger forever.

### 9.1.1 Primitive specifications

`noether_auto`'s sign decomposition (`noether_nonneg`) is a fixed list of lemmas tried
backwards on the inlined kernel. Adding a primitive meant adding a case to the tactic, and a
value used twice was decomposed once per use.

`noether_step` is the forward alternative, after Aeneas's `step`. A lemma tagged
`@[noether_step]` specifies one primitive: its conclusion ends in the primitive applied to
variables (the *subject*), and its premises are facts about those variables.

```lean
@[noether_step] theorem Pos.div {a b : Tensor s} (ha : Pos a) (hb : Pos b) : Pos (a / b)
```

The tactic unfolds the kernel in the goal, lifts its `let`s into the context and walks them in
order. Each `let x := v` meets the specs whose subject matches `v`, found through a
discrimination tree. Every spec whose premises discharge adds its conclusion, restated about
`x`, as a hypothesis. Then `x` loses its value and is an atom from there on. A real-valued `x`
also keeps `x = v`, so `linarith` can prove a premise such as `0 ≤ 1 - 2 * k`. A premise is
discharged by assumption, `Nonneg` from `Pos`, `positivity` or `linarith` for a comparison, and
one level of backward spec application for a subterm that is not a `let` of its own
(`replicate c` inside `replicate c * u`). The theorems proved for a called kernel
(`noether_spec`) count as specs, so a call is one step.

The specs are proved lemmas, so they add nothing to the trust ledger. `noether_auto` tries
`noether_step` after `noether_pos` and before anything that introduces the goal's binders.

### 9.2 Staleness

The stub carries `-- noether-stmt-hash: abc123`. Change the Python, and the hash
moves; Noether reports `STALE: fv_step_bounded — statement changed, proof may no
longer apply` and writes the new statement as a comment next to the old proof.
Silent staleness would be the worst possible failure mode for this tool, since
it turns a green check into a lie.

### 9.3 Side conditions

`Real` division in Lean is total with `x/0 = 0`, which does not model JAX. For
`div`, `sqrt`, `log`, `pow`, Noether's default (`guard="hypothesis"`) hoists a
hypothesis onto the theorem:

```lean
theorem foo (u : Tensor [n]) (h : ∀ i, u i ≠ 0) : ...
```

A partial operation inside a `lax.scan` body gets a hypothesis too. If its
argument depends only on loop constants, the hypothesis is hoisted as above.
If it depends on the carry or on a row of `xs`, it is stated for every step,
with the loop's state before step `k` written in:

```lean
(hdom0 : ∀ k0 : Fin 4, ∀ i, (Noether.iterate step (k0 : ℕ) u) i ≠ 0)
```

Alternatives: `guard="junk"` (adopt Lean's convention, weaker theorem, no
hypothesis) or `guard="prove"` (emit as a separate obligation). Whichever is
used, the choice appears in the ledger — a theorem with an unnoticed
`≠ 0` hypothesis is a classic way to fool yourself.

---

## 10. Driver, cache, integration

- **Driver** — `lake build` on the generated package; parse JSON diagnostics;
  map positions back through the source map. Detects `sorry` via
  `#print axioms` per theorem, so a stray `sorry` in a dependency cannot
  masquerade as a proof.
- **Cache** — content-addressed on `(ir_hash, stmt_hash, tactic_version,
  mathlib_rev, noether_version)` in `.noether/cache.json`. Unchanged functions
  never re-invoke Lean; this is what makes the pytest integration tolerable.
- **pytest** — `noether.pytest_plugin` collects every `@prove`d function as a
  test case, one per property. `pytest -m noether` in CI.
- **CLI** — `noether check` (prove), `noether emit` (write Lean, no build),
  `noether status` (trust ledger), `noether explain <fn>` (show the emitted
  Lean + source map), `noether init` (scaffold the Lean package).
- **Bootstrapping** — Lean is a heavy dependency. `noether init` installs
  `elan`, pins `lean-toolchain`, and runs `lake exe cache get` for Mathlib
  binaries. Without the cache, first build is ~an hour; with it, minutes. If
  Lean is absent, `noether emit` still works and `noether check` fails with
  install instructions rather than a traceback.

---

## 11. Repo layout

```
noether/
├── pyproject.toml            # jax>=0.6, numpy; lean via elan (not a py dep)
├── README.md  DESIGN.md
├── noether/
│   ├── api.py                # @prove, @theorem, @spec
│   ├── typing.py             # Real["n"], symbolic dims
│   ├── numpy.py              # structure-preserving primitives (§6.1)
│   ├── spec/
│   │   ├── prop.py           # Prop AST: eq, le, forall_idx, implies
│   │   ├── properties.py     # Conserves, Linear, Invariant, ...
│   │   └── trace.py          # spec → (IR, Prop)
│   ├── ir/
│   │   ├── core.py  shapes.py  check.py
│   │   ├── from_jaxpr.py     # lowering + registry
│   │   ├── idiom.py          # re-idiomatization (§6.2)
│   │   ├── simplify.py
│   │   └── interp.py         # numpy reference interpreter (§12.1)
│   ├── lean/
│   │   ├── ast.py  emit.py  theorem.py
│   │   ├── project.py  driver.py  cache.py  srcmap.py
│   ├── report.py  cli.py  pytest_plugin.py
├── lean/                     # lake package, hand-written
│   ├── lakefile.toml  lean-toolchain
│   └── Noether/
│       ├── Index.lean  Tensor.lean  Ops.lean  Scan.lean
│       ├── Lemmas/Sum.lean  Roll.lean  Linear.lean  Positivity.lean
│       ├── Tactic/Auto.lean  Simp.lean
│       ├── Float.lean        # computable model, testing only (§12.2)
│       ├── Generated/        # emitted; gitignored or committed, user's call
│       └── Proofs/           # human proofs; NEVER overwritten
├── examples/
│   ├── finite_volume/        # flagship: advection + Burgers, conservative
│   ├── heat_smoother/        # linearity, positivity, maximum principle
│   └── scan_timeloop/        # invariant lifted through 1000 steps
└── tests/
```

---

## 12. Validating the translation

The proofs are only as good as the lowering. Two independent checks:

### 12.1 IR vs JAX (catches `from_jaxpr` bugs)
`noether/ir/interp.py` evaluates the IR in NumPy. Hypothesis-driven fuzzing
asserts `interp(ir, x) ≈ jax_fn(x)` over random inputs and shapes for every
example and test. Cheap, runs in normal CI, catches the realistic bug class.

### 12.2 Lean vs NumPy (catches `emit` bugs)
`Noether/Float.lean` gives a computable `Float`-valued mirror of each op, with a
`#eval` harness comparing against recorded NumPy outputs. Only validates the
emitter's op semantics, not the ℝ model — but that's exactly the layer §12.1
can't reach. Stretch goal; until it lands, the emitter is reviewed code, and the
ledger says so.

### 12.3 Negative tests
For every property, a deliberately-broken variant (non-conservative flux,
asymmetric stencil) that Lean **must** fail to prove. A verifier that proves
everything proves nothing; these tests are how we know `noether_auto` isn't
vacuous.

---

## 13. Milestones

**M0 — end-to-end skeleton.** Elementwise + `sum` + `roll`; `Conserves`; Lean
package with `Tensor`, `sum_roll`, `noether_auto`; the FV example proves with no
hand-written Lean. *Acceptance: `noether check examples/finite_volume` is green,
and the negative variant is red.*

**M1 — usable.** Property library, `@theorem` Layer 2, proof cache, sidecar
proofs + staleness, pytest plugin, source maps, trust ledger.

**M2 — real kernels.** `scan` + `scan_invariant`; symbolic shapes throughout;
matmul, slicing, concatenate, pad, transpose, reshape; the re-idiomatization
pass. *Acceptance: a 1000-step time loop conserves, proved by induction.*

**M3 — breadth.** `cond`/`select`, restricted `gather`, 2-D stencils,
`MaximumPrinciple`, `Float` differential testing.

**M4 — extensibility.** Public API for user-defined primitives (Python lowering
+ Lean definition + lemma) and user-defined properties. Docs, tutorial.

---

## 14. Risks

| Risk | Mitigation |
|---|---|
| **Idiom loss makes proofs infeasible** (§6) — the primary technical risk | `noether.numpy` shims as the recommended path; peephole pass as fallback; both validated by the M0 acceptance test |
| jaxpr surface is huge and unstable | Explicit registry, hard errors, IR as a firewall; pin JAX minor version |
| `noether_auto` too weak → everyone writes Lean → nobody uses it | Tier-1 coverage is an explicit M0/M1 acceptance criterion, measured on real examples |
| Mathlib churn breaks generated proofs | Pin `lean-toolchain` + Mathlib rev; upgrades are deliberate, cache keyed on rev |
| Lean install friction | `noether init` + `lake exe cache get`; `emit` works without Lean |
| Users over-read the ℝ result as a float guarantee | §2 in README, ledger in every report, `ℝ` visible in output |

## 15. Open questions

1. **Is `noether.numpy` acceptable to users, or must §6.2 carry the load?**
   Decide from M0 experience. Affects adoption more than anything else here.
2. **Commit `Generated/`?** Committing makes proofs reviewable in PRs and CI
   fast; not committing avoids churn. Default: commit, with a lint that it's
   in sync.
3. **`while_loop`** needs a termination argument. Require a user-supplied fuel
   bound, or defer past M3?
4. **Integer/index reasoning.** `Fin` arithmetic and `omega` will be the second
   automation cliff after sums. May need its own tactic.
5. **Does `Exact(on=polynomials(k))` reach order-of-accuracy proofs?** That
   would be a genuinely novel capability, and also a research project.

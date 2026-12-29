# Noether — Design Document

**Prove mathematical properties of JAX code, via Lean 4 + Mathlib.**

Status: implemented; a working prototype (`pip install noether-jax`). This document gives the
reasoning behind the design and says where the code stops short of it. `README.md` is the user
guide.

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


@nth.prove(nth.Conserves(nth.sum, of="u"), shapes={"u": "n", "lam": ()})
def fv_step(u, lam):
    F = 0.5 * u**2
    return u - lam * (F - jnp.roll(F, 1))
```

```
$ noether check
fv_step
  ✓ conserves sum(u)  (∀ n)
```

The checkmark means Lean verified, for **every** array length and **every** input,
that `∑ fv_step(u, lam) = ∑ u`. Not sampled. Proved.

The name: Noether's theorem ties symmetries to conservation laws. That is
literally the shape of the flagship proof here — translation equivariance of the
flux (`roll` commutes with the update) is what makes the sum telescope. The
property library is organized along the same axis: symmetries in, invariants out.

### Non-goals

- Not a full floating-point verifier. Theorems are about ℝ unless a claim opts into the
  rounding model (§2.1), which leaves out overflow, NaN and compiler contraction.
- Not an autoformalizer. Noether translates code mechanically; it does not
  invent statements or search for proofs beyond a fixed tactic set.
- Not a general JAX compiler. Unsupported primitives are a hard error, never a
  silent approximation.

---

## 2. Trust model — read this first

**Noether proves theorems about the real-arithmetic idealization of your code.**
Every `f32`/`f64` becomes an `ℝ`. This is a deliberate modeling choice, and it is
the single most important thing a user must understand. Concretely, Noether's
theorems over ℝ are silent about:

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
- **Equivariance** of a single field keeps its equation. The proof unfolds both sides, pushes the
  symmetry through `fl` and the shifts (`rev_fl`, `rev_roll`), and normalizes every rounded
  argument with `ring_nf`. Two roundings of the same real are the same float, so it succeeds exactly when the
  program rounds the same reals in the same nesting on the mirrored data.

### 2.2 Error bounds (`ErrorBound`)

`ErrorBound()` bounds the gap between the two semantics entry by entry:
`|k_fl(x)[i] - k(x)[i]| ≤ k_fl_err(x)[i]`, for every format and every input. `k_fl_err` is a
running error bound emitted beside the kernel: the float computation again, each inexact value
followed by a radius. The proof is one lemma of `Noether/Float/Error.lean` per binding, so it
needs no search and grows with the kernel. A denominator the two runs may disagree on must stay
further from zero than its radius; that becomes the hypothesis `k_fl_safe`. It covers a single
step built from arithmetic, `sqrt`, selection and operations that move entries. Loops, and
functions with no correctly rounded model applied to an inexact value, are hard errors.
`noether.error_bound(kernel, fmt=...)` evaluates the bound at actual inputs.

### 2.3 The primitive model and the ledger

Beyond the ℝ idealization there is a second trusted layer: **the primitive
model**. Noether asserts, without proof, that the Lean term it writes for `mul`
means what `lax.mul_p` means. §12 describes the differential testing that keeps that layer
honest, but it remains trusted code, not verified code.

`noether status` and `noether check --ledger` print a **trust ledger**: admitted theorems,
unproved obligations, declared failures, domain conditions assumed as hypotheses, results proved
only at fixed shapes, theorems that may be vacuous, axioms beyond Lean's standard three, and
(`status` only) operations whose NumPy or Lean model has no differential test.

The axioms come from Lean (`noether/lean/axioms.py`): the module that is checked ends with a
command that logs `collectAxioms` for each theorem, and the proof cache keeps the answer. So a
lemma's `native_decide`, or an `axiom` in a hand-written proof file, shows up under every theorem
that uses it, and a theorem with a `sorry` behind it fails.

---

## 3. User-facing API

### 3.1 Two layers

**Layer 1: named properties.** Covers the common cases and reads like intent:

```python
@nth.prove(
    nth.Conserves(nth.sum, of="u"),
    nth.Equivariant(under=nth.shift(1), in_="u"),
    assume=[lambda lam: nth.gt(lam, 0.0)],
    shapes={"u": "n", "lam": ()},
)
def fv_step(u, lam): ...
```

`prove(fn, ..., shapes=...)` does the same to a function that already exists, leaving it
untouched. Shapes may also be given as `Real["n"]` annotations.

**Layer 2: `Custom`.** For anything the library doesn't name:

```python
def flux_bounded(fv_step, u, lam):
    out = fv_step(u, lam)
    return nth.forall_idx(out, lambda i: nth.le(nth.at(out, i), jnp.max(u)))


nth.Custom(build=flux_bounded, name="flux_bounded")  # passed to prove() like any property
```

`build` receives the kernel and its arguments and returns a proposition, or
`(hypotheses, conclusion)`. The body is traced. Value-level expressions (`fv_step(u, lam)`,
`jnp.max(u)`) go through JAX and become IR. Only the propositional skeleton is Noether's own
AST: the comparisons `eq/ne/le/lt/ge/gt`, the connectives `and_/or_/not_/implies`,
`forall_idx`, and `has_deriv` for a derivative. Users write ordinary JAX for the math and use
the small DSL only for the logic. There is no existential quantifier.

`@nth.theorem(fv_step, "flux_bounded")` on the same function is the decorator form. It adds the
claim to a kernel already under `prove`, with that kernel's shapes and assumptions, or registers
the kernel itself when given `shapes=`.

`numpy=True` accepts a kernel written with NumPy (`noether/numpy_code.py`), and a parameter may
be any JAX PyTree, `equinox.Module` included. `noether.unrolled` replays fixed-shape array code
as a program over scalars, for patches the tensor lemmas do not reach.

### 3.2 Shape polymorphism

`"n"` in `shapes=`, or `Real["n"]`, becomes a JAX symbolic dimension, so the emitted theorem is
`∀ (n : ℕ), ...`. `128` proves it only at 128 and the report says so. Shape *arithmetic*
(`"n+1"`) is parsed by `noether/ir/shapes.py` and lowers to Lean naturals, over `+ - * ^`.
`jnp.roll` is recovered only along an axis whose size is a plain variable or an integer, not
one of size `2*n+1`.

### 3.3 The property library

Each entry is a `Property` subclass that expands a kernel into one or more obligations. Users
can subclass it, or use `Custom`.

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
| `AdjointCorrect(wrt=x, against=g)` | `⟨J v, w⟩ = ⟨v, Jᵀ w⟩`, for a hand-written `custom_vjp` |
| `RematEquivalent(to=g, wrt=x)` | `f = g`, and their pullbacks agree |
| `Equivalent(to=g)` | `f(x) = g(x)`; `Noether/Transfer.lean` carries `g`'s theorems over |
| `Rounded(prop)`, `ErrorBound()` | claims about the float semantics, §2.1 and §2.2 |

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
     jaxpr
        │  lowering, which recovers roll / mean          §6
        ▼
   Noether IR          typed, pure                       §5
        ├──────────────► numpy reference interpreter ──► differential test vs JAX  §12
        ▼
  Lean 4 terms + theorem statements                     §8
        │  write Generated/*.lean
        ▼
 lake env lean --json ──► parse diagnostics ──► report + cache   §10
```

---

## 5. The Noether IR

Why not emit Lean straight from the jaxpr? Because jaxpr is a flat let-chain of
~200 device-oriented primitives with no stable surface, and because the
transformations that make proofs *possible* (§6) need a representation you can
pattern-match on. The IR is the contract between a churning frontend and a
stable backend.

```python
# noether/ir/core.py, abridged
Shape = tuple[Dim, ...]  # Dim = int | DimExpr
Expr = Var | Lit | Const | Prim | Tup | Proj | Call | Scan | While | Root


@dataclass(frozen=True)
class Type:
    dtype: str  # "real" | "int" | "bool" | "tuple"
    shape: Shape
    elts: tuple[Type, ...]  # component types, for a tuple


@dataclass(frozen=True)
class Prim:
    op: str  # canonical name, not a jax primitive name
    args: tuple[Expr, ...]
    params: Mapping[str, Any]  # static: axis, limits, ...
    ty: Type


@dataclass(frozen=True)
class Func:  # a named let-chain; one Lean definition
    name: str
    params: tuple[Var, ...]
    body: tuple[Binding, ...]
    result: Expr
```

Its properties:
- **Total.** Every op is defined on all inputs; partiality becomes a side
  condition (§9.3), never a trap representation.
- **Typed.** Every node carries its type, computed by its operation's shape rule as it is
  built, so emission never has to guess a shape. There is no separate checking pass.
- **Closed under the ops in the registry** (`noether/ir/registry.py`), which is explicit and
  small. Each row puts an op's shape rule, NumPy implementation and Lean rendering side by
  side. An unregistered primitive raises `UnsupportedPrimitive`, with a hint where there is one.

Integer scalars are modelled as reals, which is exact for `+ - *`; integer division and bitwise
operations are refused. `lax.cond` has no lowering; `jnp.where` does.

A sub-jaxpr with one result becomes a **separate Lean definition**, not inlined. This is a
proof-engineering decision: it keeps generated Lean readable and lets a lemma about a helper be
reused by every caller. A call with several results is inlined.

Definitions are merged by name, so within a kernel's module a name stands for one definition, by
content. JAX gives `jnp.gradient(u, axis=0)` and `jnp.gradient(u, axis=1)` one name, and two
loops in a kernel both have a `<kernel>_body`; the second becomes `gradient_alt2`. Sharing the
name would show Lean the wrong program, and let it prove false claims.

A call to another `@prove`d kernel goes further. The caller imports that kernel's proved
theorems and sees its definition as irreducible, so the proof can use only what the callee was
proved to satisfy. A callee with a partial operation inside is unfolded instead, because its
theorems carry domain hypotheses the caller cannot state.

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
slices whose lengths are `n - mod(-1,n)` and `mod(-1,n)`. It is *true*, and it is
hopeless: the telescoping argument is buried under symbolic modular index
arithmetic, and `noether_auto` will never find it. **Faithful lowering is not
sufficient; the IR must recover the idiom the author wrote.** Two mechanisms:

### 6.1 Structural recovery (the default)

For unmodified `jnp` code, the lowering recognises what JAX leaves behind and rebuilds the
operation the author wrote. `noether/ir/idiom.py` matches the slice/slice/concatenate above and
returns the shift, and `sum(x) / n` becomes `mean x`, which avoids an `n ≠ 0` side condition.
The roll matcher checks the whole structure, not the name JAX gives the sub-jaxpr, and §12.1
tests the recovered IR against JAX. A wrong match would change the program's meaning, so anything
that does not match exactly is left alone. This is what lets Noether check existing code without
editing it, and most examples rely on it.

Each recovery is recorded in `Func.idioms`, and the report prints it as a note under the kernel.

### 6.2 `noether.numpy`: structure-preserving shims (optional)

`nnp.roll`, `nnp.diff`, `nnp.mean` and `nnp.pad` are real JAX primitives whose evaluation,
differentiation and batching rules defer to the `jnp` version. Code still runs, jits and
differentiates identically, but the jaxpr contains a single `noether_roll[shift=1, axis=0]`
node, which lowers to `Tensor.roll` and hits `sum_roll` directly. They are needed where JAX
cannot trace at a symbolic size at all: `jnp.pad(mode="wrap")` is one.

Both paths converge on the same IR, so §8 onward is unaffected.

---

## 7. The Lean model of arrays

Shape-indexed total functions. Nothing partial, nothing computable-but-awkward.

```lean
def Idx : List ℕ → Type
  | []      => Unit
  | n :: s  => Fin n × Idx s

instance : (s : List ℕ) → Fintype (Idx s)   -- by structural recursion

abbrev Tensor (s : List ℕ) : Type := Idx s → ℝ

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

Cost: `Tensor` cannot be evaluated, since `ℝ` is noncomputable. §12.2 tests the definitions by
proving equations about literal inputs instead.

### 7.1 The lemma that does the work

```lean
theorem sum_roll (t : Tensor [n]) (k : ℤ) : (t.roll k).sum = t.sum := by
  rw [roll_eq_comp, sum, sum]; exact Equiv.sum_comp _ t
```

`rollPerm n k` is the cyclic shift as a permutation of `Fin n` (via `ZMod n`), and `roll` is
composition with it, so this is `Equiv.sum_comp`. And it is the entire mathematical content of
"the fluxes telescope on a periodic grid." `roll0` to `roll3` shift one of the first four axes of
a higher-rank tensor, each with its own `sum_roll` lemma.

The lemmas live in two `simp` sets, because the two uses pull in opposite directions:

- `noether_simp` normalises reductions (`sum_add`, `sum_sub`, `sum_smul`, `sum_roll`,
  `sum_append`, the telescoping `sum_slice_diff`) and holds the generated definitions. It keeps
  `roll` outside, so `sum_roll` can fire.
- `noether_equiv` pushes `roll` inward through pointwise algebra (`roll_add`, `roll_mul`,
  `roll_map`, `roll_roll`), for equivariance.

### 7.2 Loops

`lax.scan` is a left fold. With no per-step input it is `iterate f n init`:

```lean
theorem iterate_invariant {P : C → Prop} (hstep : ∀ c, P c → P (f c)) (h₀ : P init) :
    ∀ n, P (iterate f n init)
```

`scan` has the same lemma for a step that reads a row of `xs`. A conservation proof for one step
therefore lifts to a thousand timesteps at no extra cost, which is the whole value proposition for
PDE users. A scan returns its carry only (no stacked outputs) and runs forward.

`lax.while_loop` is `iterate` for an *opaque* number of steps. Noether proves nothing about
termination, and needs nothing: an invariant of the body holds after however many steps it takes.
`lax.custom_root` is an opaque value, so a theorem about an implicit step holds for whatever the
solver returns, converged or not. The Lean term carries a hash of the solver's jaxpr, so two solves
are the same value only when they run the same program on the same arguments. A solver that calls
back into Python has no such hash and is refused.

---

## 8. Emission

```lean
-- lean/Noether/Generated/FvStep.lean, abridged
@[noether_simp] noncomputable def fv_step {n : ℕ} (u : Tensor [n]) (lam : ℝ) : Tensor [n] :=
  let t0 : Tensor [n] := (Tensor.map (fun x => x ^ (2 : ℕ)) u)
  ...

/-- `conserves sum(u)`
    Source: examples/finite_volume/advection.py
-/
theorem fv_step_conserves_u {n : ℕ} (u : Tensor [n]) (lam : ℝ) :
    (Tensor.sum (fv_step u lam)) = (Tensor.sum u) := by
  noether_auto
```

Design points:

- **`let` per IR binding.** Functions and parameters keep their Python names; intermediate
  values are numbered `t0`, `t1`, ... Generated Lean should be reviewable by the person who
  wrote the Python.
- **Source in the docstring.** Each theorem names its Python file, relative to the repository so
  that every checkout generates the same text. There is no line-level source map; a failure is
  explained by the residual goal instead (§9.1).
- **One module per decorated function**, so a change rechecks one file. Two kernels with the
  same name in different files get module names qualified by their path.

---

## 9. Proofs

### 9.1 Three tiers

1. **`noether_auto`**: a `first` block of strategies, each ending in `done`. Signs come first,
   then the two `simp` sets closed by `ring1`, `linarith` or `positivity`, then strategies for a
   shape of goal: ratios and roots, loops, piecewise branches, bounds, energy estimates, positive
   scale factors. `Tactic/Auto.lean` documents each. Two claims have their own tactic:
   `noether_deriv` for `has_deriv`, `noether_stencil` for `Accurate`. Float proofs are generated
   with the theorem (§2.1, §2.2).
2. **Hand proof.** When automation fails, Noether reports the goal left after normalisation,
   which usually shows the bug, and appends a stub to `lean/Noether/Proofs/<Module>.lean`.
   Generated statements and human proofs live in **different files**; a regeneration must never
   be able to destroy a proof someone spent an afternoon on.
3. **`admit=["name"]`** accepts a theorem without proof. It is reported as admitted, never as
   proved, and listed in the ledger. No Lean axiom is emitted, so no other proof can use it.

`expect_fail=["name"]` declares the opposite: an obligation that must not prove (§12.3).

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

The stub carries `-- noether: fv_step_bounded stmt-hash=abc123`. Change what the Python claims,
and the hash moves; Noether reports the proof as stale, with both hashes, until someone re-checks
it and updates the comment. A matching hash is not trusted either: the proof's tactic block is
compiled under the statement generated now, and an error or a `sorry` fails it.
Silent staleness would be the worst possible failure mode for this tool, since
it turns a green check into a lie.

### 9.3 Side conditions

`Real` division in Lean is total with `x/0 = 0`, which does not model JAX. For
`div`, `rem`, `sqrt`, `log` and `pow`, Noether hoists a hypothesis onto the theorem:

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

Each condition is listed in the ledger: a theorem with an unnoticed `≠ 0` hypothesis is a classic
way to fool yourself. There is no option to adopt Lean's convention silently, or to emit the
condition as an obligation of its own.

`Equivalent(to=ref, total=True)` adopts it openly. One hypothesis per division, with every call
written out, made the statement for a fused 2-D Euler step 5 MB long, and one for eight steps
could not be written at all. With `total=True` both sides stay calls to their definitions and no
condition is stated. An equality that holds without the hypotheses is the stronger theorem in Lean,
but it says nothing about JAX's result where a divisor is zero, and no longer names the places. The
report and the ledger (`TOTAL`) say so for each such theorem.

Hypotheses that contradict each other make a theorem true of nothing. `noether/witness.py`
searches for an input that satisfies all of them, and a proof with none found is reported as `?`,
possibly vacuous. `witness=` supplies one when the search misses it. A witness is checked in
floating point, so it is evidence, not a proof.

---

## 10. Driver, cache, integration

- **Driver**: builds the support library with `lake build Noether`, then runs
  `lake env lean --json` on each module and assigns each diagnostic to the theorem whose lines it
  falls in. Lean reports `sorry` as a warning; the driver counts it as a failure.
- **Cache**: content-addressed in `.noether/cache.json`, keyed on the statement, the definitions
  it uses, a hash of Noether's Lean library, the toolchain and the Mathlib revision. The key is
  the generated Lean, not the Python, so an edit that lowers to the same IR is not re-proved.
  Hand proofs are not cached; they are re-checked on every run.
- **pytest**: `noether.pytest_plugin` turns every property in a `test_noether*.py` file into a
  test case. `pytest -m noether` runs them. Without Lean they skip, never pass.
- **CLI**: `noether check` (prove), `emit` (write Lean, no build), `status` (results and
  ledger), `validate` (§12), `ops` (the registry), `init` (create or update the Lean project).
- **CI**: `emit --check` fails when a generated statement differs from the committed one, and
  `check --github` annotates failures. `.github/workflows/noether.yml` is the setup to copy; it
  re-proves everything without the cache once a week.
- **Bootstrapping**: Lean is a heavy dependency, and `elan` is the user's to install.
  `noether init` copies the packaged Lean project, runs `lake exe cache get` for Mathlib
  binaries, and builds. Run again after an upgrade, it updates the library files and leaves
  `Generated/` and `Proofs/` alone. If Lean is absent, `noether emit` still works and
  `noether check` still writes the statements, but reports them as skipped and exits 1.

---

## 11. Repo layout

```
noether/                      the Python library
  api.py                      @prove, the kernel registry
  typing.py  tracing.py       Real["n"], PyTree specs, tracing a kernel to IR
  numpy.py                    structure-preserving primitives (§6.2)
  numpy_code.py  unroll.py    the NumPy front end; fixed-shape code as scalars
  spec/
    prop.py  trace.py         propositions; (kernel, property) → obligation
    properties.py  structure.py  analysis.py  optics.py    the property library
  ir/
    core.py  shapes.py  registry.py
    from_jaxpr.py  idiom.py   lowering, and idiom recovery (§6.1)
    guards.py  inline.py      side conditions (§9.3); let-inlining
    interp.py                 NumPy reference interpreter (§12.1)
  lean/
    emit.py  theorem.py       definitions; statements and modules
    floats.py  error_bound.py float claims and their proofs (§2.1, §2.2)
    project.py  driver.py  cache.py
  check.py  report.py  witness.py
  validate.py  lean_eval.py   differential tests (§12)
  roundoff.py                 noether.error_bound
  cli.py  pytest_plugin.py
lean/                         the Lake package, shipped in the wheel as noether/_lean
  NoetherFloat.lean           IEEE formats from FloatLib
  Noether/
    Index  Tensor  Axis  Scan the array and loop model
    Eval                      evaluating definitions on literals (§12.2)
    Optics  Stage  Transfer   adjoints, splitting, carrying theorems across equivalences
    Lemmas/  Tactic/          simp sets and specs; noether_auto, noether_step, noether_deriv
    Float/                    the rounding model
    Library/                  theorems about schemes in general
    Generated/                emitted statements; committed
    Proofs/                   hand proofs; never overwritten
examples/                     kernels with their claims, and controls that must fail
tests/                        regression tests
```

---

## 12. Validating the translation

The proofs are only as good as the lowering. `noether validate` runs two
independent checks:

### 12.1 IR vs JAX (catches `from_jaxpr` bugs)
`noether/ir/interp.py` evaluates the IR in NumPy, and `noether/validate.py` compares it with the
JAX function on random inputs at several sizes. Sizes 1 and 2 are included because that is where
an off-by-one in a shift shows up.

### 12.2 Lean vs NumPy (catches errors in the Lean definitions)
§12.1 never runs the Lean definitions the theorems are about. `noether/lean_eval.py` closes that
step: for every operation a kernel uses, it applies the Lean rendering to literal tensors of
small rationals and asks Lean to prove the result equals the NumPy model's. An equation that
reduces to `False` means the definition is wrong. Operations with no exact rational evaluation
(`exp`, `sqrt`, ...) are listed as untested.

Both are tests, not proofs: the lowering and the primitive model remain trusted code. CI does not
run `noether validate` yet; the unit tests cover parts of both.

### 12.3 Negative tests
Deliberately broken variants (a non-conservative flux, an asymmetric stencil, a wrong sign) sit
beside the real claims in the examples, marked `expect_fail`. Lean **must** fail to prove them,
and the run fails if one ever proves. A verifier that proves everything proves nothing; these
are how we know `noether_auto` isn't vacuous.

---

## 13. Status

Done (`README.md` lists which properties have a worked example):

- the pipeline end to end, with symbolic shapes, idiom recovery, 2-D stencils and `where`
- `scan`, `while_loop` and `custom_root`
- the property library, `Custom`, hand proofs with staleness, the cache, the pytest plugin, the
  ledger and CI support
- differential tests of both the lowering and the Lean definitions
- float theorems and error bounds
- proofs that use a called kernel's proved theorems
- NumPy, PyTree and Equinox front ends

Not done:

- `lax.cond`, reverse scans, stacked scan outputs, integer arrays, and partial `max`/`min`/`prod`
  reductions: all hard errors
- overflow, NaN, fused multiply-add and reductions in the float model
- a documented public API for user-defined primitives; `noether.ir.registry.register` exists, but
  a new JAX primitive also needs a lowering handler and a Lean definition
- `noether validate` in CI

---

## 14. Risks

| Risk | Mitigation |
|---|---|
| **Idiom loss makes proofs infeasible** (§6) — the primary technical risk | Structural recovery of `roll` and `mean`, with `noether.numpy` shims where it cannot reach; both meet the same lemmas |
| jaxpr surface is huge and unstable | Explicit registry, hard errors, IR as a firewall; `uv.lock` pins the JAX version CI runs |
| `noether_auto` too weak → everyone writes Lean → nobody uses it | Coverage is measured on the examples: most prove with no hand-written Lean (README, Status) |
| Mathlib churn breaks generated proofs | Pin `lean-toolchain` + Mathlib rev; upgrades are deliberate, cache keyed on rev |
| Lean install friction | `noether init` + `lake exe cache get`; `emit` works without Lean |
| Users over-read the ℝ result as a float guarantee | The table at the top of the README, the ledger, and `Rounded`/`ErrorBound` for claims about floats |

## 15. Open questions

Settled since the first draft: unmodified `jnp` code carries the load, not the shims (§6);
`Generated/` is committed, with `emit --check` as the lint; `while_loop` needs no termination
argument, because its step count is opaque (§7.2); and order-of-accuracy proofs work, through
Taylor's theorem (`Accurate`) rather than exactness on polynomials.

Still open:

1. **Integer and index reasoning.** `Fin` arithmetic is still the weak spot after sums, and
   integer arrays have no model. It may need its own tactic.
2. **Overflow and NaN.** The float model has no upper exponent bound. A theorem that a kernel
   stays finite for inputs in a given range would close the largest remaining gap in §2.
3. **How far `noether_step` should go.** Its specs are mostly signs. Bounds, equalities and case
   splits might replace some of `noether_auto`'s goal-specific strategies.
4. **Summation by parts beyond one dimension.** `noether_energy` works on 1-D periodic grids only.

<p align="center">
  <a href="https://github.com/pmocz/noether">
    <img src="noether.svg" alt="noether" width="400"/>
  </a>
</p>

# noether

[![Repo Status](https://www.repostatus.org/badges/latest/active.svg)](https://www.repostatus.org/#active)
[![PyPI](https://img.shields.io/pypi/v/noether-jax)](https://pypi.org/project/noether-jax/)
[![CI](https://github.com/pmocz/noether/actions/workflows/noether.yml/badge.svg?branch=main)](https://github.com/pmocz/noether/actions/workflows/noether.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

**Prove mathematical properties of JAX code, through Lean 4 and Mathlib.**

This is a prototype of the idea, by Philip Mocz (2026) and Claude Code.

You write a numerical kernel in JAX. You believe it has a mathematical property —
your finite-volume update is conservative, your smoother preserves positivity,
your operator is linear. Today you check that with a test at one grid size and
one random seed.

Noether turns the belief into a theorem. Install it with `pip install noether-jax`, plus a
Lean toolchain (see [Install](#install)).

```python
import jax.numpy as jnp

import noether
from noether import Conserves, Equivariant, Linear


@noether.prove(
    Conserves(noether.sum, of="u"),
    Equivariant(under=noether.shift(1), in_="u"),
    Linear(in_="u"),
    shapes={"u": "n", "c": ()},
)
def advect(u, c):
    flux = c * u
    return u - (flux - jnp.roll(flux, 1))
```

```
$ noether check examples/finite_volume/advection.py
advect
  ✓ conserves sum(u)              (∀ n)  9.3s
  ✓ equivariant under shift+1(u)  (∀ n)  9.3s
  ✓ linear in u                   (∀ n)  9.3s
```

`(∀ n)` is the point. Lean verified that `sum(advect(u, c)) = sum(u)` for
**every** array length and **every** input — not sampled, proved. And the kernel
is ordinary JAX: no Noether types in the signature, nothing inside the function
that would look out of place in a solver written years ago.

The name: Noether's theorem ties symmetries to conservation laws, which is
literally the shape of the flagship proof here. Translation equivariance of the
flux is what makes the sum telescope, and the property library is organised
along the same axis — symmetries in, invariants out.

---

## What a checkmark means, and what it does not

**Noether proves theorems about the real-arithmetic idealisation of your code.**
Every `f32`/`f64` becomes an `ℝ`. This is a deliberate modelling choice and the
single most important thing to understand before trusting a green tick.

| Assumption | What it hides |
|---|---|
| Floats ≡ ℝ | Rounding, overflow, underflow, cancellation |
| `+` is associative | Reduction order, `jnp.sum` tree-reduction, GPU nondeterminism |
| No NaN/Inf | `0/0`, `inf - inf`, propagation through `select` |
| ℝ division | Lean defines `x/0 = 0`; JAX gives `inf` — so division emits a hypothesis |
| ℝ power | Mathlib's `x ^ y` is finite for `x ≤ 0`; JAX gives NaN or `inf` — so `pow` emits a positive-base hypothesis (`x ** 2` and other integer powers need none) |

A conservation proof says the *algorithm* conserves. Real `float32` execution
still drifts by O(ε·n). That is a useful statement anyway: it cleanly separates
"my scheme is wrong" from "my scheme is fine and this is roundoff", which is the
bug class that eats days.

`Rounded(prop)` lifts the first row of that table for the claim it wraps. The theorem is about
the kernel's **float semantics**: every `+`, `-`, `*`, `/` and `sqrt` rounded to the nearest
float, ties to even, in any binary format (`Noether.Float.Format`; the `NoetherFloat` library
builds binary32, binary64, binary16 and bfloat16 from
[FloatLib](https://github.com/lean-dojo/FloatLib)'s IEEE model). Rounding changes what kind of
statement comes out:

| Claim | In floats |
|---|---|
| `Conserves(sum)` | a drift bound, `\|sum f(x) - sum x\| ≤ f_fl_roundoff(x)`, computed from the kernel. A flux rounding both neighbours read cancels and costs nothing |
| `Preserves`, `Bounded`, pointwise orders | the same statement. Rounding is monotone, so an order between floats can survive exactly: upwind positivity does, its lower box bound does not |
| `Equivariant` | the same equation. It holds when the program rounds the same reals on the mirrored data: `(a + b) - 2u` is mirror-symmetric, `(a - 2u) + b` is not |
| `Equivariant(under=g, in_=(...))`, a mirror of several fields | `k_fl fmt (g x) = g (k_fl fmt x)` for every input, exactly. A Rusanov step for the Euler equations, momentum negated by the mirror, is mirror-symmetric bit for bit; the same flux summed in another order is not, and Lean names the binding where it breaks |

The float theorems assume the inputs are floats and that nothing overflows; they do not model
flush-to-zero or reductions. They are about the program run one operation at a time, each rounded
once, as NumPy and eager JAX run it. A jitted kernel need not be that program: XLA's optimized
CPU code fuses some multiply-adds into one rounding, and not the same way in every cell, so a
jitted Euler step breaks the mirror symmetry the op-by-op one keeps. See `examples/float/`.

`ErrorBound()` bounds the whole gap between the two semantics, entry by entry. For every format
and every input,

```
|k_fl(x)[i] - k(x)[i]| ≤ k_fl_err(x)[i]
```

where `k_fl_err` is a running error bound Noether computes from the kernel: the float
computation again, each inexact value followed by a radius. A rounding adds `u |y| + η` at its
exact result `y`; the errors already in the operands are carried through each operation, added
by `+` and `-`, scaled by the other operand by `*`, divided by what is left of the denominator
by `/`. The proof is one lemma of `Noether/Float/Error.lean` per binding, so it needs no
`noether_auto` search and scales with the kernel: the three-field Rusanov Euler step in
`examples/float/euler_mirror.py` is 95 lemmas and two seconds. No input need be a float and no
assumption is needed, except that a denominator the two runs may disagree on stays further from
zero than its radius, which the theorem then takes as a hypothesis (`k_fl_safe`). A condition
on computed values (`where(dl * dr > 0, ...)`) may go the other way in the exact run; where the
computed comparison has room to spare it cannot, and elsewhere the radius pays for the gap
between the branches.

`noether.error_bound(kernel, fmt="float32")(*args)` evaluates the bound at actual inputs and
returns the float result with its radius. On the examples the actual float32 error reaches
25% to 98% of the radius, and the radius is about `2u` relative on the Euler step: a running
bound is small exactly when the computation is well conditioned. An exact theorem then carries
over: `Near.drift` turns a conservation law of `k` into a drift bound for `k_fl`, and
`Near.ge_sub` a lower bound into one less the radius.

There is a second trusted layer: the **primitive model**. Noether asserts,
without proof, that its `mul` means what `lax.mul_p` means. `noether validate`
tests it in two steps. It runs the lowered IR against JAX on random inputs *and
random sizes*. Then, for every operation a kernel uses, it asks Lean to prove
that the operation's Lean definition, applied to literal tensors of small
rationals, gives what JAX gives. An equation that reduces to `False` means the
theorems are about a different program. Operations with no exact rational
evaluation (`exp`, `sqrt`, ...) are listed as untested.

A theorem is only as strong as its hypotheses. If they contradict each other,
Lean proves the theorem and it says nothing. So `noether check` looks for an
input that satisfies every hypothesis, the `assume` clauses and the domain
conditions alike, and reports a proof it can't find one for as `?`, possibly
vacuous, not `✓`. Supply a witness with `prove(..., witness={...})` when the
search misses one.

`noether status` prints the full ledger — admitted theorems, domain hypotheses,
unproved obligations, fixed-shape-only results, possibly vacuous theorems, and any
axiom a proof uses beyond Lean's standard three. Lean itself lists the axioms. The one
source of others here is `native_decide`, in the bounds on the neural PDE solvers in
`examples/pinn`: it trusts Lean's compiler as well as its kernel.
Nothing hides behind the tick.

---

## Install

Noether needs Python ≥ 3.10, JAX ≥ 0.6, and a Lean toolchain.

```bash
pip install noether-jax                                  # or `pip install -e .` in a clone
curl https://elan.lean-lang.org/elan-init.sh -sSf | sh   # if you don't have Lean
noether init                                             # fetches Mathlib, builds support library
```

The PyPI package is `noether-jax`, because `noether` was taken; you still `import noether`.

`noether init` copies Noether's Lean project into `lean/` in your project, where the generated
statements and your hand proofs will live. The wheel carries that project as `noether/_lean`.

After upgrading noether, run `noether init` again. It updates the copy of Noether's library in
`lean/` and rebuilds it, and leaves `Generated/`, `Proofs/` and any file of your own alone.
Commit the result. Until then `noether check` warns that the library is out of date.

`noether init` runs `lake exe cache get`, so Mathlib arrives as prebuilt
binaries — minutes rather than the hour a source build takes. Without Lean,
`noether emit` still works and `noether check` fails with install instructions
instead of a traceback.

---

## Usage

```bash
noether check PATH      # prove the declared properties
noether check --ledger  # ...and print the trust ledger
noether emit --show     # write the Lean without building it
noether emit --check    # exit 1 if a generated statement differs from the committed one
noether status          # results plus the full ledger
noether validate        # differentially test the IR lowering against JAX
noether ops             # list translatable operations
```

Proof obligations also run under pytest — `pytest -m noether` — so they live in
CI beside the numerical tests. A declared failure reports as `xfail`.

### NumPy code

`prove(..., numpy=True)` proves a kernel written with `numpy` instead of `jax.numpy`, in-place
slice updates included. Noether traces it on arrays that hold JAX values, refuses what NumPy and
JAX would compute differently (writes through `reshape` views, out-of-bounds indices, branches on
array values), and checks on random inputs that the traced kernel matches NumPy before proving
anything. See `examples/numpy/upwind.py`.

### PyTrees and Equinox modules

A parameter may be any JAX PyTree: a dict of fields, a tuple, a `NamedTuple`, a
registered dataclass or an `equinox.Module`. Give its spec the same structure, with a `Real[...]` at each array leaf; static
leaves such as an activation function stay as they are. The theorem quantifies over every leaf.
A property names a field by its path:

```python
FIELDS = {"mass": ("nx", "ny"), "energy": ("nx", "ny")}


@noether.prove(
    Conserves(noether.sum, of="U.mass"),
    Conserves(noether.sum, of="U.energy"),
    shapes={"U": FIELDS, "fx": FIELDS, "fy": FIELDS, "dt": ()},
)
def fv_dict_step(U, fx, fy, dt):
    return {
        k: U[k]
        - dt * (fx[k] - jnp.roll(fx[k], 1, axis=0))
        - dt * (fy[k] - jnp.roll(fy[k], 1, axis=1))
        for k in ("mass", "energy")
    }
```

That is `examples/multiphysics/radhydro.py`.

An `equinox.Module` goes in the same way. `eqx.tree_at` puts the specs in a template module, so
`shapes={"layer": linear, "x": "n"}`, with `linear` an `eqx.nn.Linear` whose weight is
`Real["m", "n"]`, proves `layer(x)` linear for every width and every weight. See
`examples/equinox/modules.py`.

### Loops and implicit solves

`lax.scan` becomes `Noether.iterate`, whose induction lifts a one-step invariant to any number of
steps; the carry may hold several arrays. `lax.while_loop` runs `iterate` for an opaque number of
steps. Noether proves nothing about termination, so a theorem about a loop holds after however
many steps it takes, and an invariant of the body is all it needs: an adaptive loop to `t_target`
conserves `sum(E)` because each step does.

`lax.custom_root` is opaque: the theorem is about any value the solver returns, converged or not.
An implicit step that takes the gas's energy change as the radiation's residual conserves total
energy whatever the solver returns. See `examples/multiphysics/radhydro.py`.

### Gradients, checkpoints and rewrites

`AdjointCorrect` checks a hand-written backward pass. With `against=` the plain kernel, the
forward derivative comes from it and the reverse one from the decorated kernel, so a
`@jax.custom_vjp` rule with a stray factor of 1/2 fails. `RematEquivalent(to=plain)` proves a
`jax.checkpoint` kernel equal to the plain one, primal and pullback both.

`Equivalent(to=ref)` proves a fused, tiled or hand-optimised kernel equal to a clean reference.
Prove the physics once on the reference; `Noether.transfer_conserves`, `transfer_equivariant` and
`transfer_preserves` carry each theorem to every kernel proved equivalent to it.
For a kernel the size of a whole solver, decorate its helpers with `noether.definition`, which keeps
each one a Lean definition even if it returns several arrays, and pass `total=True`, which states no
hypothesis per division; the ledger lists the theorems stated that way. `examples/fused_euler/` proves
a fused 2-D Euler step, and blocks of eight steps, equal to the original solver.

`Stage(fn, state="u", params=("dt", ...))` separates a step's flowing state from its read-only
parameters. `strang(A, B)` builds `A(dt/2) ∘ B(dt) ∘ A(dt/2)`, and `strang5(R, K, D)` the
five-stage multiphysics split. See `examples/leanncd/showcase.py`.

### In CI

Results are cached in `.noether/cache.json`, keyed on the generated statement, the
definitions it uses, a hash of Noether's own Lean library, the toolchain and the Mathlib
revision. The key is the Lean a kernel lowers to, not its Python source, so an edit that
lowers to the same IR (a comment, a rename, a refactor) is not re-proved, and a change in a
helper the kernel calls, or in how JAX lowers it, is. Tracing is cheap: a fully cached run of
`examples/` takes about a second.

`.github/workflows/noether.yml` is the setup to copy. It caches the Lean toolchain, Mathlib and
`.noether/` between runs, and then:

- `noether emit --check` fails when a generated statement differs from the committed one.
  Commit `lean/Noether/Generated/`, so a change to what a kernel proves shows in the pull
  request's diff. The modules record each kernel's source relative to the repository, so
  they read the same in every checkout.
- `noether check --github` annotates each kernel whose obligation does not hold and writes
  the results and the trust ledger to the job summary. It exits 1 on anything failed, stale,
  admitted, possibly vacuous or unexpectedly proved.

`expect_fail` marks obligations that must not prove, by theorem or property name:

```python
@prove(Conserves(sum, of="u"), expect_fail=["conserves sum(u)"])
def one_sided(u, c): ...
```

A declared failure passes the run and is cached like a pass, so it costs Lean nothing until
something it depends on changes. If it ever proves, the run fails: a negative control that
starts passing means `noether_auto` has become unsound.

A cache entry says only whether a theorem proved, so whoever can write the cache decides what
counts as proved. GitHub scopes a pull request's cache entries to that pull request, which
keeps them off `main`, and the workflow re-proves everything with `--no-cache` once a week.

### Properties

| Property | Statement |
|---|---|
| `Conserves(R, of=x)` | `R(f(x)) = R(x)` — mass, momentum, energy |
| `Equivariant(under=g, in_=x)` | `f(g x) = g (f x)` — translation, reflection |
| `Linear(in_=x)` | `f(a·x + b·y) = a·f(x) + b·f(y)` |
| `Preserves("nonneg" \| "positive", of=x)` | sign preservation |
| `MaximumPrinciple(of=x)` | `min x ≤ f(x)ᵢ ≤ max x` |
| `Idempotent(of=x)` | `f(f(x)) = f(x)` — limiters, clamps |
| `ThermoConsistent(energy=, pressure=, capacity=, sound_speed_sq=)` | an EoS's `c = ∂e/∂T`, `ρ² ∂(e/ρ)/∂ρ = p - T ∂p/∂T` and `c_s² = ∂p/∂ρ + T (∂p/∂T)² / (ρ c)` |
| `Accurate(derivative=, order=, at=, step=)` | a finite-difference stencil is within `C·M·hᵖ` of the derivative, for every smooth function |
| `Invariant(under=g, in_=x)` | `f(g x) = f(x)` — a variance under a shift, softmax under adding a constant |
| `Homogeneous(degree=k, in_=...)` | `f(λ x) = λᵏ f(x)` — the Euler flux is degree 1 in the conserved state |
| `RoundTrip(inverse=g, of=x)` | `g(f(x)) = x` — primitive and conserved variables convert both ways |
| `Reversible(of=..., negate="dt" \| flip=g)` | a step run backwards, by `-dt` or by flipping momenta, returns to its start |
| `ConsistentFlux(physical=f, left=..., right=...)` | `F(u, u) = f(u)` — a numerical flux with equal states is the physical one |
| `FixedPoint(of=x, when=[...])` | `f(x) = x` in a steady state: a lake at rest, a hydrostatic column |
| `KeepsConstraint(constraint=c, of=...)` | `c(f(x)) = c(x)`, or `c(x) = 0 → c(f(x)) = 0` — constrained transport keeps `div B` |
| `Annihilates(after=g, into=..., from_=...)` | `f(g(a)) = 0` for every `a` — a divergence of a curl |
| `PartitionOfUnity()` | `sum(f(x)) = 1` — interpolation weights |
| `Distribution()` | every entry `≥ 0` and `sum(f(x)) = 1` — softmax, Boltzmann weights |
| `Bounded(lo=, hi=, given={x: (lo, hi)})` | every output entry in `[lo, hi]` when the inputs are in theirs — upwind under CFL, a clip, a sigmoid gate |
| `InvariantRegion(region=, of=...)` | `x ∈ R → f(x) ∈ R` — density and energy stay positive |
| `Monotone(in_=x)` | `x ≤ y → f(x) ≤ f(y)` entry by entry — the upwind step; a centred one is not |
| `SelfAdjoint(of=u)` | `Σ f(u) v = Σ u f(v)` — the centred second difference |
| `Dissipative(of=u)` | `Σ u f(u) ≤ 0` — a diffusion operator never adds energy `Σ u²` |
| `SummationByParts(of=u, adjoint=g)` | `Σ f(u) v = -Σ u g(v)` — forward and backward differences |
| `CorrectDerivative(of=g, wrt=x)` | the kernel is `dg/dx` — a hand-coded flux Jacobian or stiffness |
| `AdjointCorrect(wrt=x, against=g)` | `⟨J v, w⟩ = ⟨v, Jᵀ w⟩` — the kernel's reverse-mode rule, a hand-written `custom_vjp` included, is the adjoint of `g`'s forward derivative |
| `RematEquivalent(to=g, wrt=x)` | `f = g`, and their pullbacks agree — a `jax.checkpoint` kernel computes what the plain one does, gradients included |
| `Equivalent(to=g)` | `f(x) = g(x)` — a fused or rewritten kernel is its reference, so the reference's theorems carry over |
| `Custom(build=...)`, or `@noether.theorem(kernel, name)` | anything the above cannot say |
| `Rounded(prop)` | `prop` for the program as it runs in floats: a drift bound for `Conserves`, the same statement for orders and `Equivariant`, including a mirror of several fields |
| `ErrorBound()` | every entry of the float result is within a computed radius of the exact result, for every format and input |

The structural properties accept a kernel that returns several fields as a tuple, as a Riemann
solver or a two-variable integrator does, and compare field by field. A function they take
(`inverse=`, `physical=`, `constraint=`, `after=`) receives the kernel's output first and any
further parameter by name from the kernel's, so `inverse=lambda en, gamma: ...` gets the
kernel's `gamma`. State `FixedPoint`'s `when` solved for one variable (`p_r = p_l - g dx rho`),
so the proof can substitute it.

`shapes={"u": "n"}` makes the theorem quantify over every size. `shapes={"u": 128}`
proves it only at 128 — a much weaker statement, and the report says so rather
than blurring the two.

Inside `Custom`, `noether.has_deriv(value, "t", d)` states that `value`, as a function of the
rank-0 parameter `t`, has derivative `d` there: Lean's `HasDerivAt (fun t => value) d t`, the
other parameters held fixed. `noether_deriv` proves it by the chain rule, one operation at a
time (sines, cosines and powers with a varying exponent included), taking each division's,
logarithm's and power's side condition and each `max`, `min` or
`where` switch's strict side from the hypotheses. `d` may itself come from `jax.jvp`, which
makes a Maxwell relation statable: see `examples/thermo/ideal_gas.py`. `noether.exact(5, 3)` is
the exact rational 5/3 in a proposition, which no float literal is.

`Accurate` states a stencil's order of accuracy. The kernel takes rank-0 samples and the step,
and `at` gives each sample's offset in steps:

```python
@noether.prove(
    Accurate(derivative=2, order=2, at={"um": -1, "u": 0, "up": 1}),
    shapes={"um": (), "u": (), "up": (), "h": ()},
)
def second_difference(um, u, up, h):
    return (um - 2 * u + up) / h**2
```

The theorem is about every function, not a grid. Simplified, it reads

```lean
theorem second_difference_order2 (h : ℝ) (f : ℝ → ℝ) (x M : ℝ) (hf : ContDiff ℝ 4 f)
    (hM : ∀ y, |iteratedDeriv 4 f y| ≤ M) (hh : 0 < h) :
    |second_difference (f (x - h)) (f x) (f (x + h)) h - iteratedDeriv 2 f x| ≤ 1/12 * M * h ^ 2
```

with the constant written out. `Noether.Library.Accuracy` proves the bound from Taylor's
theorem once, for every stencil. A kernel's proof then only checks two things by arithmetic:
that the kernel is the weighted sum its weights say, and that the weights cancel each Taylor
term below the claimed order. When a claim fails, the report names the first term left over:
claimed at fourth order, the stencil above leaves `(1/12) h^2 f^(4)(x)`. See
`examples/accuracy/stencils.py`.

`@noether.unrolled` under `@noether.prove` makes fixed-shape array code provable: a patch of
cells built with `stack`, 2-D slices, reshapes, static indexing (`x[1]`, `.at[1].add`) and
reductions. It traces the kernel once and replays it with every element a separate scalar, so
Noether sees a program over scalars alone. Declare the inputs as scalars (`()`); a 3x3 stencil
becomes nine of them. See `examples/stencil/patch.py`. The theorem is about that patch, not
about every grid size.

`noether_auto` also closes scalar goals through divisions, square roots, `min` and `max`
(`noether_ratio`): it splits the piecewise operations, clears one denominator whose sign
`positivity` or the branch's hypotheses fix, and hands `nlinarith` each root's sign and square.
That is what a flux limiter's `lambda(R) <= 1/3` or `R lambda(R) <= 1` needs.

Signs through any primitive go forward, in the style of Aeneas's `step`. A lemma tagged
`@[noether_step]` specifies one primitive: `Pos a → Pos b → Pos (a / b)`, `Pos (map exp t)`,
`0 ≤ x → 0 ≤ y → 0 ≤ x * y`. `noether_step` walks a kernel's `let`s in order, applies every spec
whose premises it can discharge, and records the conclusions as facts about each intermediate.
That proves a decay source's exact update, a harmonic-mean face diffusivity and a sound speed
positive (`examples/positivity/sources.py`), none of which the fixed sign decomposition reaches.
A new primitive needs one lemma in `lean/Noether/Lemmas/Step.lean`, and you can tag lemmas of
your own the same way.

`lean/Noether/Library/` holds theorems about numerical schemes in general, stated on Mathlib's
matrices rather than generated from a kernel. They reach code Noether cannot trace, such as a
finite-element solver: the theorem says what the scheme does given properties of its operators,
and the code's tests check those properties on the operators it assembles. `Leapfrog.lean`
proves that a staggered leapfrog with losses split between the new field and the old holds
`½ eᵀMe + ½ b⁻ᵀN b⁺ + (dt/4) eᵀ(P − Q)e` up to exactly the midpoint loss and a source's work,
that this bounds E under the Courant condition, and that the condition is sharp.

`Crown.lean` and `NeuralLimiterShape.lean` certify a trained network: a 1→8→1 ReLU flux limiter
for flux-limited radiation diffusion, with its weights written out exactly. Splitting its input
at the ReLU knots proves it positive. From there they prove the diffusion coefficient positive,
the limiter at most 1/3, the flux below `c E`, the limiter non-increasing and its flux factor
non-decreasing in `R`, and the Eddington factor at most 1. They also prove the network misses
the diffusion limit: `λ(0)` falls short of 1/3 by a factor `1 + 167/524288`. See
`examples/multiphysics/NEURAL_FLD.md`.

`assume=[lambda k: noether.ge(k, 0.0)]` declares hypotheses. They appear on the
generated theorem *and* in the ledger, because a proof that silently leans on a
forgotten assumption is the classic way to fool yourself.

An order on an array holds at every index: `assume=[lambda rho: noether.gt(rho, 0.0)]` becomes
`∀ i, rho i > 0`.

---

## How it works

```
decorated JAX function
   │  jax.make_jaxpr, symbolic shapes
   ▼
 jaxpr ──► idiom recovery          rebuild what JAX lowered away
   │
   ▼
Noether IR                          typed, total, shape-checked
   │      ├──► NumPy interpreter ──► differential test vs JAX
   ▼
Lean 4 + Mathlib                    definitions + theorem statements
   │  lake build
   ▼
report + proof cache
```

Two details do most of the work.

**Idiom recovery.** Faithful lowering is not sufficient. `jnp.roll(x, 1)` at a
symbolic length becomes `slice; slice; concatenate` with `mod(-1, n)` in the
*shape*; translated literally, the telescoping structure that makes conservation
provable is buried under modular index arithmetic and the theorem comes out true
but unprovable. Noether matches that lowering structurally and rebuilds the
shift, then reports that it did. (`noether.numpy` offers shape-preserving
`roll`/`diff`/`mean` primitives that skip the step entirely — optional, not
required.)

**The tensor model.** `Tensor s = Idx s → ℝ`, a plain function type, so the
pointwise algebra comes from Mathlib's `Pi` instances and `Finset.sum` lemmas
apply with no bridging layer. `roll` is *defined* as composition with a
permutation, which makes the telescoping lemma one line:

```lean
theorem sum_roll (t : Tensor [n]) (k : ℤ) : (t.roll k).sum = t.sum := by
  rw [roll_eq_comp, sum, sum]; exact Equiv.sum_comp _ t
```

That single fact is the entire mathematical content of "the fluxes telescope on
a periodic grid".

**Time loops come free.** `lax.scan` lowers to `Noether.iterate`, whose induction
principle lifts a one-step invariant to the whole loop. Proving a 1000-step
simulation conserves costs the same as proving one step — the induction does not
care how many there are. `lax.while_loop` gets the same induction over an opaque step count.

**A kernel that calls a proved kernel is proved from that kernel's theorems.** If
`two_steps` calls `upwind`, and `upwind` has its own `@prove`, then `two_steps`'s
proofs see `upwind` only through what `upwind` was proved to satisfy. Noether
writes `upwind`'s proved theorems to `lean/Noether/Generated/Spec/Upwind.lean`
(rebuilt as needed, ignored by git), makes `upwind` irreducible there, and
imports that module into `two_steps`'s. The caller's proof stays as small as the
caller's own code, and changing `upwind`'s body without changing what it proves
leaves the callers' cached proofs valid. A property the helper never claims is
not available to its callers: prove it on the helper first.
`examples/finite_volume/compose.py` shows both cases, including a 1000-step loop
over a proved step.

`examples/santa/santa.py` proves an approximation algorithm the same way. The Santa Claus
Problem, handing out presents so the least happy child is as happy as possible, is NP-hard; a
`lax.scan` that gives each present to the least happy child so far ends within one present of
the optimum, for every number of children and presents, when all children value a present alike.

This applies to calls through the name `@prove` (or `prove(fn, ...)`) returns,
made at the shapes the helper declares. A helper with a partial operation
(division, square root, `log`) is still unfolded into its callers, because its
theorems carry domain hypotheses about its insides that a caller cannot state.

**When automation fails**, Noether writes a stub into `lean/Noether/Proofs/`
(never overwritten) and reports the residual goal, which usually shows the bug
outright:

```
✗ conserves sum(u)
    ⊢ u.sum - lam * (0.5 * (map (fun x => x ^ 2) u).sum
                   + 0.5 * (map (fun x => x ^ 2) u).sum) = u.sum
```

That `+` should be a `-`. Generated statements and hand-written proofs live in
separate directories, and a statement-hash comment marks a proof STALE if the
Python changes underneath it — a silently stale proof would be the worst
possible failure mode.

---

## Status

Working and verified end to end: the example suite proves **133 properties** across 108
kernels (121 by Noether's own proofs, 12 by hand proofs in `Noether/Proofs/`), and the 42 deliberately
broken claims **fail**, as they must: two in
`examples/finite_volume/broken.py`, `ideal_gas_wrong_sign`, `quartic_fields`'s energy
equation and sound speed, which hold only at gamma = 4/3, stencils claimed one order too high
in `examples/accuracy/`, a leapfrog that conserves the true energy in
`examples/hamiltonian/`, a Lax-Friedrichs flux that holds a contact in `examples/riemann/`, and
a moving contact whose energy flux drops the kinetic energy in `examples/finite_volume/contact.py`,
a NumPy upwind step with an outflow boundary in `examples/numpy/`, and forward Euler on a
decay source, claimed positive for every step size, in `examples/positivity/`, and a control
beside each structural identity in `examples/structure/` and each property in
`examples/analysis/`, an Euler step summed in another order, which is not mirror-symmetric in
floats, in `examples/float/`, a `custom_vjp` with a wrong backward pass in `examples/leanncd/`,
and a radiation step that heats the gas with the wrong sign and a neural limiter claimed
to keep its Eddington factor at least 1/3 in `examples/multiphysics/`. A verifier that
proves everything proves nothing, so the negative controls are part of the
contract.

Exercised by the examples: `Conserves`, `Equivariant`, `Linear`, `Preserves`.
`Custom` with `has_deriv`, and `ThermoConsistent`, are exercised by `examples/thermo/`. The
structural identities, from `Invariant` to `Distribution`, are exercised by
`examples/structure/`, each with a claim that must fail beside it, and the analysis properties,
from `Bounded` to `CorrectDerivative`, by `examples/analysis/`. `Accurate` is exercised by
`examples/accuracy/`, `Rounded` by `examples/float/` and `examples/multiphysics/`, `ErrorBound`
by `examples/float/`, and
`AdjointCorrect`, `RematEquivalent`, `Equivalent` and `strang` by `examples/leanncd/`.
Implemented but not yet covered
by a worked example: `MaximumPrinciple`, `Idempotent`.

Known limits — all of them hard errors with a hint, never silent
approximations:

- a reduction is to a scalar, or a sum over some axes; a partial `max`, `min` or product is
  rejected
- `jnp.roll` lowers on the first four axes (`Tensor.roll0` to `Tensor.roll3`); a stencil along
  a fifth axis needs a fixed patch under `noether.unrolled`
- integer *arrays* have no Lean model (integer scalars are modelled as reals)
- closed-over constant arrays must be passed as arguments instead
- a `scan` returns its carry only (no stacked per-step outputs), and runs forward

`tests/` holds regression tests (`pytest tests`): `pow`'s domain, grid rolls, composition,
the NumPy front end, Equinox modules, float theorems and error bounds, the LeanNCD and
multiphysics features,
source locations, and the cache, `expect_fail`, drift check and CI output. The negative
controls in `broken.py` carry `expect_fail`, so `noether check examples` fails if one ever
proves. The rest of the suite is the main outstanding work.

---

## Layout

```
noether/            the Python library
  ir/               IR, jaxpr lowering, primitive registry, idiom recovery
  spec/             property library and the propositional layer
  lean/             emitter, project layout, build driver, proof cache
lean/               Lean 4 package (Tensor model, lemmas, noether_auto)
  Noether/Float/      the rounding model the float theorems are stated over
  NoetherFloat.lean   IEEE formats from FloatLib, and binary32 counterexamples
  Noether/Library/    theorems about schemes in general: accuracy, leapfrog, a certified
                      neural flux limiter
  Noether/Generated/  emitted statements — committed, reviewable in diffs
  Noether/Proofs/     hand-written proofs — never regenerated
examples/           finite volume (1D, a periodic 2D grid with constrained transport, and a
                    moving contact that keeps velocity and pressure exactly),
                    time loop, heat smoother, negative controls,
                    santa/ (a fairness guarantee for the Santa Claus Problem),
                    mnist/ (what a 154-byte digit classifier can and cannot see),
                    curve398/ (the symmetries of a 398-byte diffusion model of digits),
                    strassen/ (2x2 block matrices multiplied with 7 multiplications),
                    alphaevolve/ (4x4 complex matrices multiplied with 48 multiplications),
                    riemann/ (HLLC's consistency and exact contact),
                    accuracy/ (stencils' orders), hamiltonian/ (the leapfrog's exact
                    shadow energy), flax/ (real flax.nnx modules: EMA, GRU/LSTM, LayerNorm, metrics,
                    softmax, attention, LoRA, GroupNorm), numpy/ (kernels written with NumPy),
                    positivity/ (signs through exponentials, quotients and square roots),
                    structure/ (invariance, homogeneity, round trips, reversibility, consistent
                    fluxes, steady states, kept constraints, partitions of unity),
                    analysis/ (bounds, invariant regions, monotone steps, self-adjoint,
                    dissipative and summation-by-parts operators, hand-coded derivatives),
                    float/ (drift bounds, exact positivity, mirror symmetry of an Euler step,
                    forward error bounds),
                    equinox/ (equinox.Module models as arguments), leanncd/ (adjoints, checkpoints,
                    rewrites, Strang splitting), multiphysics/ (implicit radiation-hydrodynamics
                    with an unconverged solver, and a certified neural flux limiter),
                    barnes_hut/ (exact gravity keeps a galaxy at rest; the tree shortcut does not),
                    fused_euler/ (a 2-D Euler step 13 times faster, and proved the same solver),
                    turbulence/ (a neural subgrid closure that is stable for all weights)
```

`DESIGN.md` covers the reasoning behind these choices in detail, including the
trust model and the open questions.

---

## Requirements

Python ≥ 3.10 · JAX ≥ 0.6 · NumPy ≥ 1.24 · Lean `leanprover/lean4:v4.37.0` with
matching Mathlib (pinned in `lean/lean-toolchain` and `lean/lake-manifest.json`;
the proof cache keys on both, so upgrading either re-verifies everything).
FloatLib is pinned beside Mathlib; only the `NoetherFloat` library, which instantiates the float
theorems at the IEEE formats, imports it.

# Proof-Carrying Neural Multiphysics: Certified Neural Flux-Limited Diffusion in `adirondax` + `noether`

> **One-sentence summary:** We trained a compact 1→8→1 ReLU neural flux limiter $\lambda_\theta(R)$ in JAX (**28× more accurate** than the standard rational Levermore–Pomraning approximation across $R \in [0, \infty)$), integrated it directly into `adirondax`'s implicit multigroup FLD radiation-hydrodynamics solver (`flux_limiter="neural"`), and **machine-checked in Lean 4 (zero `sorry`s)** its strict positivity, diffusion ceiling, speed-of-light causality, exact total energy conservation for *unconverged* implicit solves (`∀ ng nx ny`), adaptive `while_loop` conservation (`∀ n`), and IEEE-754 `float32` energy-drift bound.

---

## 1. Motivation: Solving AI-for-Science's Trust Wall

Neural closures, learned flux limiters, and neural PDE surrogates can dramatically improve accuracy or speed in multiphysics simulators — but production physics codes rarely trust them because an unconstrained neural network can silently:
1. Violate conservation of mass, momentum, or energy,
2. Produce negative diffusion coefficients / densities / temperatures (crashing with `NaN`),
3. Violate physical causality (propagating radiation faster than the speed of light $c$), or
4. Drift unacceptably over thousands of adaptive `float32` timesteps.

Physics-Informed Neural Networks (PINNs) only *penalize* these violations softly in the training loss. Here we instead construct **Proof-Carrying Neural Physics**: every physical law is a **machine-checked Lean 4 theorem** over the exact trained weights and the full discrete PDE solver.

---

## 2. The Certified Neural Flux Limiter

In Flux-Limited Diffusion (FLD), radiation energy density $E_f(x, y)$ evolves by $\partial_t E = \nabla \cdot (D \nabla E) + c\sigma_p(4\pi\epsilon(T) - E)$ with $D = c\lambda(R)/\sigma$ and $R = |\nabla E| / (\sigma E)$. The exact Chapman–Enskog / Levermore–Pomraning (1981) flux limiter is transcendental:
$$\lambda_{\mathrm{exact}}(R) = \frac{1}{R}\left(\coth R - \frac{1}{R}\right)$$

We parameterize our neural diffusion coefficient directly in $(\sigma, g)$ (with $g = |\nabla E|/E$, avoiding division by $\sigma = 0$ in free streaming) using the compactification $z = \frac{R}{1 + R} = \frac{g}{\sigma + g} \in [0, 1)$:
$$D_\theta(\sigma, g, c) = \frac{c}{\sqrt{9\sigma^2 + g^2}\,\bigl(1 + h_\theta(z)\bigr)}$$
where $h_\theta : [0, 1] \to \mathbb{R}$ is a **trained 1→8→1 ReLU MLP** (25 weights, **zero output clamps**). Every trained weight is quantized to an exact dyadic rational ($k / 1024$), making the weights **bit-identical** across IEEE-754 `float32`, `float64`, JAX, `adirondax/radiation/neural_limiter.py`, and Lean 4 `ℝ`.

| Limiter | Formula | Max Error vs. Exact $\frac{1}{R}(\coth R - \frac{1}{R})$ | Lean 4 Certified |
|---|---|---|---|
| Rational LP Padé | $(2+R)/(6+3R+R^2)$ | `1.87 × 10⁻²` | Analytic |
| Larsen ($n = 2$) | $(9 + R^2)^{-1/2}$ | `1.24 × 10⁻²` | Analytic |
| **Certified Neural (`"neural"`)** | **1→8→1 ReLU MLP ($k/1024$)** | **`6.58 × 10⁻⁴` (28× better)** | **CROWN in Lean 4** |

![Flux Limiter Accuracy Comparison](figures/limiter_accuracy.png)

---

## 3. Lean 4 CROWN Certificate on the Exact Trained Weights

**CROWN** (*Convex Relaxation of Neural Networks*) is a linear bound-propagation algorithm for formally certifying neural network outputs over continuous input domains. For each ReLU neuron $\mathrm{ReLU}(wx + b)$ on an interval $[a, b]$:
* If upper pre-activation $u \le 0$: $\mathrm{ReLU}(y) = 0$ (exact);
* If lower pre-activation $l \ge 0$: $\mathrm{ReLU}(y) = y$ (exact);
* If $l < 0 < u$: $0 \le \mathrm{ReLU}(y) \le \frac{u}{u - l}(y - l)$ (tight triangle relaxation).

In [`lean/Noether/Library/Crown.lean`](../../lean/Noether/Library/Crown.lean), we formalize CROWN's soundness lemmas and partition the compactified domain $z \in [0, 1]$ at the 8 exact ReLU knots $-b_i / w_i$, yielding 9 affine cells. Lean 4 proves with **zero `sorry`s** that:
$$\forall z \in [0, 1], \qquad h_\theta(z) > 0 \qquad (\min_{z \in [0,1]} h_\theta(z) = 3.19 \times 10^{-4})$$

![CROWN Positivity Certificate](figures/crown_certificate.png)

Because $z = \frac{g}{\sigma + g} \in [0, 1)$ covers the **entire semi-infinite ray** $R \in [0, \infty)$, this single CROWN certificate implies three universal physical laws for all $\sigma > 0, g \ge 0, c > 0$:
1. **Strict positivity** (`neuralDiff_pos`): $D_\theta(\sigma, g, c) > 0$
2. **Diffusion ceiling** (`neuralLimiter_le_third`): $\lambda_\theta(R) = \sigma D_\theta / c \le \frac{1}{3}$
3. **Strict speed-of-light causality** (`neuralFlux_causal` & `neuralFlux_causal_rounded`):
   $$D_\theta(\sigma, g, c)\,g < c \implies |F| = D_\theta|\nabla E| < cE$$
   and in every IEEE-754 round-to-nearest format (`binary16`, `bfloat16`, `binary32`, `binary64`), $\mathrm{rnd}(D_\theta g) \le c$.

### 3.1 Shape: monotone and realizable, from the trained weights

The three laws above hold for *any* correction with $h \ge 0$: the Larsen prefactor does the work. A flux limiter must also have the right *shape*, and that does depend on the weights. [`lean/Noether/Library/NeuralLimiterShape.lean`](../../lean/Noether/Library/NeuralLimiterShape.lean) proves, for all $0 \le R_1 \le R_2$ and all $R \ge 0$:

| Theorem | Statement | Why it matters |
|---|---|---|
| `neuralLam_antitone` | $\lambda_\theta(R_2) \le \lambda_\theta(R_1)$ | steeper gradients never diffuse faster |
| `neuralFluxFactor_monotone` | $R_1\lambda_\theta(R_1) \le R_2\lambda_\theta(R_2)$ | the flux $\lvert F\rvert / cE = R\lambda$ never drops as the gradient steepens |
| `neuralEddington_le_one` | $\chi = \lambda_\theta + (R\lambda_\theta)^2 \le 1$ | upper realizability. The Larsen limiter alone overshoots 1 beyond $R = \sqrt{72}$; the network's last cell pulls it back to at most $0.988$ |
| `neuralEddington_lt_third_at_zero` | $\chi(0) < 1/3$ | **lower realizability fails.** $\lambda_\theta(0) = 1/(3(1 + 167/524288))$, so the network misses the diffusion limit $\lambda(0) = 1/3$ by $3.2 \times 10^{-4}$, and $\chi < 1/3$ for $R \lesssim 0.042$ |

The proofs work in $z = R/(1+R)$, where the network is affine on each of its nine cells. On each cell the quantity is a product of two positive factors that move the same way: $(9 + R^2)\,U^2$ for $\lambda$, and $P(z)\,(U/z)^2$ or $(P/z^2)\,U^2$ for $R\lambda$, with $U = 1 + h_\theta$. The cells are then glued together. Realizability beyond $R = 8$ comes down to one degree-5 polynomial per cell, whose coefficients in $R - R_0$ are all positive. The kernel `neural_flux_limiter` in `neural_fld.py` states all four properties against the Python code. `noether` proves the first three by citing these theorems and lists $\chi \ge 1/3$ as an expected failure.

---

## 4. End-to-End Multiphysics & IEEE-754 Verification in `noether`

The full proof suite lives in [`examples/multiphysics/neural_fld.py`](neural_fld.py) and checks cleanly with `noether check examples/multiphysics/neural_fld.py --no-cache`:

| Kernel | Property | Quantifiers | Method | Result |
|---|---|---|---|---|
| `neural_fld_diffusion_coeff` | `0 < D_θ(σ, g, c)` (positivity) | `∀ σ > 0, g ≥ 0, c > 0` | Lean 4 CROWN | `✓` |
| `neural_fld_diffusion_coeff` | `λ_θ(R) ≤ 1/3` (diffusion ceiling) | `∀ σ > 0, g ≥ 0, c > 0` | Lean 4 CROWN | `✓` |
| `neural_fld_diffusion_coeff` | `D_θ · g < c` (`\|F\| < cE`, causality) | `∀ σ > 0, g ≥ 0, c > 0` | Lean 4 CROWN | `✓` |
| `neural_flux_limiter` | `λ_θ(S) ≤ λ_θ(R)` for `R ≤ S` (never rises) | `∀ 0 ≤ R ≤ S` | Lean 4 cells | `✓` |
| `neural_flux_limiter` | `R λ_θ(R) ≤ S λ_θ(S)` for `R ≤ S` (flux factor never falls) | `∀ 0 ≤ R ≤ S` | Lean 4 cells | `✓` |
| `neural_flux_limiter` | `λ_θ + (R λ_θ)² ≤ 1` (Eddington factor, upper realizability) | `∀ R ≥ 0` | Lean 4 cells + polynomial | `✓` |
| `neural_flux_limiter` | `λ_θ + (R λ_θ)² ≥ 1/3` (lower realizability) | `∀ R ≥ 0` | refuted at `R = 0` | `x` (expected) |
| `neural_fld_implicit_step` | Exact `(gas + radiation)` energy conservation **even for unconverged `lax.custom_root`** | `∀ ng nx ny` | `noether_auto` | `✓` |
| `broken_neural_fld_step` | Negative control (flipped sign in gas heating) | `∀ ng nx ny` | `expect_fail` | `x` (expected) |
| `neural_fld_adaptive_loop` | Exact conservation across adaptive `lax.while_loop` | `∀ n` | `noether_auto` (`whileLoop_preserves_fst`) | `✓` |
| `neural_fld_float_step` | Certified IEEE-754 `float32` energy-drift bound (`Rounded`) | `∀ n, ∀ Format` | `noether` + `FloatLib` | `✓` |

---

## 5. Live 2D Multigroup `adirondax` Simulation

Running `adirondax.radiation.fld2d.radiation_fld2d_step(..., flux_limiter="neural")` on a 2D two-group radiating hot pulse ($32 \times 32$ mesh, 30 implicit GMRES steps) confirms smooth radiation diffusion, gas heating, positivity, and total `(gas + radiation)` energy conservation at IEEE-754 `float32` roundoff (`~10⁻⁷`):

![Live Adirondax 2D Multigroup Neural FLD Simulation](figures/adirondax_sim.png)

---

## 6. Reproducing Everything

```bash
# 1. Verify all 9 Lean 4 theorems + 2 expected failures (zero sorrys)
noether check examples/multiphysics/neural_fld.py --no-cache

# 2. Differentially validate IR & Lean definitions against JAX
noether validate examples/multiphysics/neural_fld.py

# 3. Regenerate all figures
python examples/multiphysics/make_figures.py
```

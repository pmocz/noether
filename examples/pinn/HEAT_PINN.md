# Certified Physics-Informed Neural Network (PINN) in Lean

This directory demonstrates end-to-end formal verification of a **trained Physics-Informed Neural Network (PINN)** using **Noether + Lean 4 + Mathlib** — turning a soft-loss neural PDE surrogate into a **proof-carrying solver** with machine-checked physical guarantees across the *entire continuous spacetime domain* (not just at collocation points).

---

## 1. The PDE & Trained `ReLU³` PINN Architecture

We solve the 1D heat equation on $(x, t) \in [0, 1] \times [0, \frac{1}{2}]$ with thermal diffusivity $\alpha = \frac{1}{10}$:

$$\partial_t u(x, t) = \frac{1}{10}\,\partial_{xx} u(x, t), \qquad u(x, 0) = u_0(x), \qquad u(0, t) = u(1, t) = 0$$

where the initial profile is the corner-compatible quartic polynomial:

$$u_0(x) = \frac{16}{5}\bigl(x - 2x^3 + x^4\bigr)$$

which satisfies $u_0(0) = u_0(1) = 0$, $u_0''(0) = u_0''(1) = 0$ (compatibility at the corners $(0,0)$ and $(1,0)$ so a classical $C^{2,1}$ solution exists up to the boundary), peak $u_0(\frac{1}{2}) = 1$, and exact reflection symmetry $u_0(1 - x) = u_0(x)$.

### Why `ReLU³`?
Standard `ReLU` networks have zero second derivative almost everywhere and distributional jumps at kinks, so they cannot be $C^2$ classical solutions to second-order PDEs. Instead, we train a $2 \to 6 \to 1$ **`ReLU³` PINN** ($\sigma(z) = \max(z, 0)^3$):

$$u_\theta(x, t) = u_0(x) + t\,x(1 - x)\,N_\theta\!\left((2x - 1)^2,\, t\right), \qquad N_\theta(s, t) = b_2 + \sum_{i=1}^{6} w_{2,i}\,\max(w_{x,i} s + w_{t,i} t + b_{1,i},\; 0)^3$$

- **Exact $C^2$ smoothness everywhere on $\mathbb{R}$:** $\sigma'(z) = 3\max(z, 0)^2$ and $\sigma''(z) = 6\max(z, 0)$ are continuous everywhere and monotonically non-decreasing (giving **exact** interval propagation through every activation!).
- **Genuinely nonlinear:** 4 of the 6 hidden neurons switch active/inactive across $[0, 1] \times [0, \frac{1}{2}]$.
- **Exact dyadic weights:** Trained in JAX against the continuous PDE residual and quantized to exact dyadic rationals $k / 1024$ so Python (`float32`), JAX, and Lean (`ℝ`) evaluate the **exact same weights**.

![Trained ReLU³ PINN solution, time slices, and Lean-certified L∞ error bound](figures/pinn_solution.png)

---

## 2. How Lean Certifies the Continuous PDE Residual & True-Solution Error

All theorems live in [`lean/Noether/Library/Pinn.lean`](../../lean/Noether/Library/Pinn.lean) (zero `sorry`s) and are linked directly to the JAX code in [`examples/pinn/heat_pinn.py`](heat_pinn.py):

1. **Exact `HasDerivAt` soundness:** Lean proves that the symbolic expressions for $\partial_t u_\theta$, $\partial_x u_\theta$, and $\partial_{xx} u_\theta$ are the *true mathematical derivatives* of `heatPinn` everywhere on $\mathbb{R}$ (`hasDerivAt_relu2`, `hasDerivAt_relu3`, `heatPinn_hasDerivAt_t/x/xx`).
2. **Global Maximum Principle ($0 \le u_\theta(x, t) \le 1$):** A single 1×1 verified rational interval evaluation certifies $N_\theta(s, t) \in [-6, -1]$ everywhere on $[0, 1] \times [0, \frac{1}{2}]$, which immediately yields both $u_\theta(x, t) \ge 0$ (non-negativity) and $u_\theta(x, t) \le u_0(x) \le 1$ (no spurious overshoots).
3. **Global Continuous PDE Residual Bound ($|\partial_t u_\theta - \frac{1}{10}\partial_{xx} u_\theta| \le \frac{1}{10}$):** Using exact reflection symmetry to halve the domain to $[0, \frac{1}{2}] \times [0, \frac{1}{2}]$, Lean checks a verified $32 \times 16$ rational interval grid (512 cells) and certifies that the worst-case interval bound across all 512 cells is `0.0989 < 0.10`.
4. **1D Parabolic Maximum Principle (`parabolic_error_bound`):** Proved from scratch in Lean + Mathlib (compactness + interior second-derivative test + left-hand time-derivative test). Combined with the residual bound, this proves that for **every** true $C^{2,1}$ solution $u_{\text{true}}$ of the heat equation with the same initial and boundary conditions:

$$\forall x \in [0, 1],\; \forall t \in [0, \tfrac{1}{2}], \qquad \bigl|u_\theta(x, t) - u_{\mathrm{true}}(x, t)\bigr| \le \frac{1}{10}\,t \le \frac{1}{20} = 0.05$$

*(Against the exact infinite Fourier series, the true peak error is $6.71 \times 10^{-4}$, well inside the certified envelope.)*

![Pointwise PDE residual and 32x16 Lean interval certificate](figures/pinn_residual_grid.png)

---

## 3. Summary of Verified Theorems

| Kernel | Obligation | Statement | Status |
|---|---|---|---|
| `heat_pinn` | `initial_condition` | $\forall x,\; u_\theta(x, 0) = u_0(x)$ | `✓` auto |
| `heat_pinn` | `bc_left` | $\forall t,\; u_\theta(0, t) = 0$ | `✓` auto |
| `heat_pinn` | `bc_right` | $\forall t,\; u_\theta(1, t) = 0$ | `✓` auto |
| `heat_pinn` | `reflection_symmetry` | $\forall x, t,\; u_\theta(1 - x, t) = u_\theta(x, t)$ | `✓` Lean |
| `heat_pinn` | `nonnegative` | $\forall (x, t) \in [0,1] \times [0,\frac{1}{2}],\; 0 \le u_\theta(x, t)$ | `✓` Lean (interval) |
| `heat_pinn` | `max_principle_ceiling` | $\forall (x, t) \in [0,1] \times [0,\frac{1}{2}],\; u_\theta(x, t) \le 1$ | `✓` Lean (interval) |
| `heat_pinn_residual` | `pde_residual_bound` | $\forall (x, t) \in [0,1] \times [0,\frac{1}{2}],\; |\partial_t u_\theta - \frac{1}{10}\partial_{xx} u_\theta| \le \frac{1}{10}$ | `✓` Lean (512 cells) |
| `Noether.Library.Pinn` | `heatPinn_true_solution_error_bound` | $\forall u_{\text{true}},\; \forall (x, t),\; |u_\theta - u_{\text{true}}| \le \frac{1}{10} t \le 0.05$ | `✓` Lean (Parabolic MP) |
| `broken_heat_pinn` | `bc_right` | Missing $(1-x)$ factor (negative control) | `x` expected fail |

---

## 4. Reproduce

```bash
# Verify all 8 obligations on the trained JAX PINN from scratch
noether check examples/pinn/heat_pinn.py --no-cache

# Regenerate the figures
python examples/pinn/make_figures.py
```

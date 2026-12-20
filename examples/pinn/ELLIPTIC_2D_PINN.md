# Certified 2D Anisotropic Elliptic PINN in Lean

This example extends `noether`'s PINN verification stack to a **genuinely 2D, anisotropic, non-separable elliptic PDE** (screened Poisson / Yukawa / steady reaction-diffusion) on the unit square $[0, 1]^2$:

$$-\partial_{xx} u(x, y) - 2\,\partial_{yy} u(x, y) + 4\,u(x, y) = f(x, y), \qquad u\big|_{\partial([0, 1]^2)} = 0$$

with non-separable source:

$$f(x, y) = 16\,x(1-x)\,y(1-y)\bigl(1 + x(1-x) + 2\,y(1-y)\bigr).$$

Because $D_x = 1 \neq D_y = 2$ and $f(x, y)$ is non-separable, the PDE is genuinely two-dimensional and has no simple closed-form elementary solution.

---

## 1. Trained 2D `ReLU³` PINN

We train a $2 \to 8 \to 1$ **`ReLU³` PINN** ($\sigma(z) = \max(z, 0)^3$) in JAX against the continuous 2D PDE residual and quantize all 33 weights to exact dyadic rationals $k / 1024$:

$$u_\theta(x, y) = x(1-x)\,y(1-y)\,N_\theta\!\bigl((2x-1)^2,\; (2y-1)^2\bigr)$$

- **6 of the 8 hidden neurons switch active/inactive across $[0, 1]^2$** (hyperbolic and elliptic switching curves visible in the left panel below).
- **Accuracy:** Against a $128 \times 128$ 2D sine-spectral reference solution, the quantized network achieves a peak $L^\infty$ error of **$1.21 \times 10^{-5}$** (**0.023%** of peak value $0.0521$).

![Trained 2D ReLU³ PINN, true 2D error, and 24x24 Lean interval certificate](figures/elliptic_2d_pinn.png)

---

## 2. Lean 4 Verification (`Noether.Library.Pinn2D`)

All theorems live in [`lean/Noether/Library/Pinn2D.lean`](../../lean/Noether/Library/Pinn2D.lean) (zero `sorry`s) and verify the JAX code in [`examples/pinn/elliptic_2d_pinn.py`](elliptic_2d_pinn.py):

1. **Exact 4-edge Dirichlet BCs & 2D Reflection Symmetries:** `u_θ = 0` on $x = 0, 1$ and $y = 0, 1$; $u_\theta(1-x, y) = u_\theta(x, y)$ and $u_\theta(x, 1-y) = u_\theta(x, y)$.
2. **Global Positivity & Ceiling ($0 \le u_\theta(x, y) \le \frac{1}{16}$):** Certified everywhere on $[0, 1]^2$ by a single 1×1 verified rational interval evaluation ($N_\theta \in [0, 1]$).
3. **Exact $C^{2,2}$ Partial Derivatives:** `HasDerivAt` proofs that the symbolic $\partial_x, \partial_{xx}, \partial_y, \partial_{yy}$ formulas match the true mathematical derivatives everywhere on $\mathbb{R}^2$.
4. **576-Cell 2D Interval PDE Residual Certificate:** Exploiting both reflection symmetries to halve each axis to $[0, \frac{1}{2}]^2$, Lean verifies a $24 \times 24$ rational interval grid certifying:
   $$\forall (x, y) \in [0, 1]^2, \qquad \bigl|-\partial_{xx} u_\theta - 2\,\partial_{yy} u_\theta + 4\,u_\theta - f(x, y)\bigr| \le \frac{3}{20} = 0.15$$
   (worst cell bound: `0.1414 < 0.15`).
5. **2D Anisotropic Elliptic Maximum Principle (`elliptic2D_error_bound`):** Proved from scratch in Lean + Mathlib using compactness and the 1D second-derivative test in both $x$ and $y$. At any interior maximum $(x_0, y_0) \in (0, 1)^2$ of $e = u_\theta - u_{\text{true}}$, both $e_{xx} \le 0$ and $e_{yy} \le 0$, so $4\,e \le -e_{xx} - 2 e_{yy} + 4 e \le \frac{3}{20}$:
   $$\forall (x, y) \in [0, 1]^2, \qquad \bigl|u_\theta(x, y) - u_{\mathrm{true}}(x, y)\bigr| \le \frac{3}{80} = 0.0375$$
   against *every* true $C^{2,2}$ solution $u_{\text{true}}$ of the 2D PDE.

---

## 3. Summary of Verified Theorems

| Kernel | Obligation | Statement | Status |
|---|---|---|---|
| `elliptic_2d_pinn` | `bc_x0`, `bc_x1`, `bc_y0`, `bc_y1` | $u_\theta|_{\partial([0,1]^2)} = 0$ (all 4 edges) | `✓` auto |
| `elliptic_2d_pinn` | `symm_x`, `symm_y` | $u_\theta(1-x, y) = u_\theta(x, y)$, $u_\theta(x, 1-y) = u_\theta(x, y)$ | `✓` Lean |
| `elliptic_2d_pinn` | `nonnegative` | $\forall (x, y) \in [0,1]^2,\; 0 \le u_\theta(x, y)$ | `✓` Lean (interval) |
| `elliptic_2d_pinn` | `upper_bound` | $\forall (x, y) \in [0,1]^2,\; u_\theta(x, y) \le \frac{1}{16}$ | `✓` Lean (interval) |
| `elliptic_2d_pinn_residual` | `pde_residual_bound` | $\forall (x, y) \in [0,1]^2,\; |-u_{xx} - 2u_{yy} + 4u - f| \le \frac{3}{20}$ | `✓` Lean (576 cells) |
| `Noether.Library.Pinn2D` | `elliptic2DPinn_true_solution_error_bound` | $\forall u_{\text{true}},\; \forall (x, y),\; |u_\theta - u_{\text{true}}| \le \frac{3}{80}$ | `✓` Lean (Elliptic MP) |
| `broken_elliptic_2d_pinn` | `bc_y1` | Missing $(1-y)$ factor (negative control) | `x` expected fail |

---

## 4. Reproduce

```bash
noether check examples/pinn/elliptic_2d_pinn.py --no-cache
```

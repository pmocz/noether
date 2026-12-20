# Certified 2D Toroidal Grad–Shafranov Tokamak Equilibrium PINN in Lean

This example verifies a trained neural network solving the **axisymmetric toroidal Grad–Shafranov MHD equilibrium equation** on a tokamak cross-section $(R, Z) \in [1, 2] \times [-\frac{1}{2}, \frac{1}{2}]$ (major radius $R_0 = 1.5$, minor radius $a = 0.5$, aspect ratio $R_0 / a = 3$):

$$-\Delta^*\Psi(R, Z) \;\equiv\; -\partial_{RR}\Psi + \frac{1}{R}\,\partial_R\Psi - \partial_{ZZ}\Psi \;=\; S(R, Z), \qquad \Psi\big|_{\partial\Omega} = 0$$

with confined non-separable toroidal plasma current profile:

$$S(R, Z) = 16\,(R - 1)(2 - R)\!\left(\tfrac{1}{4} - Z^2\right)\!\Bigl(R^2 + 1 + 2\bigl(\tfrac{1}{4} - Z^2\bigr)\Bigr).$$

The first-order toroidal curvature term $+\frac{1}{R}\partial_R\Psi$ and the $R^2$ pressure-gradient current break inboard–outboard symmetry and push the magnetic axis outward toward larger $R$ (**the Shafranov shift**).

---

## 1. Trained 2D `ReLU³` Tokamak PINN

We train a $2 \to 8 \to 1$ **`ReLU³` PINN** in JAX against the continuous Grad–Shafranov residual and quantize all 33 weights to exact dyadic rationals $k / 1024$:

$$\Psi_\theta(R, Z) = (R - 1)(2 - R)\!\left(\tfrac{1}{4} - Z^2\right) N_\theta\!\bigl(R - \tfrac{3}{2},\; 4 Z^2\bigr)$$

- **4 of 8 hidden neurons switch active/inactive** across the tokamak cross-section.
- **Accuracy:** Against a $161 \times 161$ finite-difference reference, the quantized PINN achieves a peak $L^\infty$ error of **$1.56 \times 10^{-4}$** (**0.079%** of peak flux $0.1973$), with magnetic axis at $R_{\text{axis}} \approx 1.556$ (outward Shafranov shift $+0.056$).

![Certified 2D Toroidal Grad-Shafranov Tokamak PINN, true error, and 48x24 Lean Aff2 certificate](figures/grad_shafranov_pinn.png)

---

## 2. Lean 4 Verification (`Noether.Library.GradShafranov`)

All theorems live in [`lean/Noether/Library/GradShafranov.lean`](../../lean/Noether/Library/GradShafranov.lean) (zero `sorry`s) and verify the live JAX code in [`examples/pinn/grad_shafranov_pinn.py`](grad_shafranov_pinn.py):

1. **Exact 4-Wall Conducting Boundary Conditions & Up-Down Symmetry:** $\Psi_\theta = 0$ on $R = 1, 2$ and $Z = \pm\frac{1}{2}$; $\Psi_\theta(R, -Z) = \Psi_\theta(R, Z)$.
2. **Exact Continuous Cylindrical $\nabla \cdot \mathbf{B}_p = 0$ (`gsPinn_divB_zero`):** For the poloidal magnetic field $B_R = -\frac{1}{R}\partial_Z\Psi_\theta$, $B_Z = \frac{1}{R}\partial_R\Psi_\theta$, Lean proves $\partial_R(R B_R) + \partial_Z(R B_Z) = 0$ identically everywhere for all $R > 0, Z \in \mathbb{R}$.
3. **Certified Global Flux Bounds ($0 \le \Psi_\theta \le \frac{1}{4}$):** Certified via an 8-cell ($4 \times 2$) `Aff2` grid ($N_\theta \in [0, 4]$ — no spurious negative flux islands).
4. **1,152-Cell $R$-Weighted 2D Affine-Arithmetic (`Aff2`) Residual Certificate:** Exploiting up-down symmetry on $[1, 2] \times [0, \frac{1}{2}]$, Lean verifies a $48 \times 24$ `Aff2` grid certifying:
   $$\forall (R, Z) \in [1, 2] \times [-\tfrac{1}{2}, \tfrac{1}{2}], \qquad \bigl|-R\,\partial_{RR}\Psi_\theta + \partial_R\Psi_\theta - R\,\partial_{ZZ}\Psi_\theta - R\,S(R, Z)\bigr| \le \frac{1}{30}\,R$$
   (i.e. $|-\Delta^*\Psi_\theta - S| \le \frac{1}{30} = 0.0333$; worst cell `0.0322`).
5. **Pure ($\kappa = 0$) Toroidal Grad–Shafranov Maximum Principle (`gradShafranov_barrier_error_bound`):** Proved from scratch in Lean + Mathlib using the quadratic barrier $B(Z) = \frac{1}{2}(\frac{1}{4} - Z^2)$ (which satisfies $-R B_{RR} + B_R - R B_{ZZ} = R$ identically and $0 \le B \le \frac{1}{8}$). At any interior maximum, $\partial_R w = 0$ annihilates the toroidal curvature term and $\partial_{RR} w, \partial_{ZZ} w \le 0$:
   $$\forall \Psi_{\mathrm{true}} \in C^{2,2},\; \forall (R, Z) \in \Omega, \qquad \bigl|\Psi_\theta(R, Z) - \Psi_{\mathrm{true}}(R, Z)\bigr| \le \frac{1}{60}\!\left(\frac{1}{4} - Z^2\right) \le \frac{1}{240}$$
   (**2.11% of peak**!) against *every* true $C^{2,2}$ solution.
6. **Certified Outward Shafranov Shift of the Unknown True Solution (`gsPinn_true_shafranov_shift`):** As an immediate corollary of the $1/240$ error certificate, Lean proves that *every* true $C^{2,2}$ solution of the Grad–Shafranov PDE has strictly larger outboard flux than inboard flux at symmetric points around $R_0 = 1.5$:
   $$\Psi_{\mathrm{true}}(1.6, 0) \;>\; \Psi_{\mathrm{true}}(1.4, 0).$$

---

## 3. Summary of Verified Theorems

| Kernel | Obligation | Statement | Status |
|---|---|---|---|
| `grad_shafranov_pinn` | `bc_R1`, `bc_R2`, `bc_Zlo`, `bc_Zhi` | $\Psi_\theta|_{\partial\Omega} = 0$ (all 4 conducting walls) | `✓` auto |
| `grad_shafranov_pinn` | `symm_Z` | $\Psi_\theta(R, -Z) = \Psi_\theta(R, Z)$ | `✓` Lean |
| `grad_shafranov_pinn` | `nonnegative`, `upper_bound` | $\forall (R, Z) \in \Omega,\; 0 \le \Psi_\theta(R, Z) \le \frac{1}{4}$ | `✓` Lean (`Aff2`) |
| `grad_shafranov_pinn` | `shafranov_shift` | $\Psi_\theta(1.625, 0) > \Psi_\theta(1.375, 0)$ | `✓` Lean |
| `grad_shafranov_pinn_residual` | `pde_residual_bound` | $\forall (R, Z) \in \Omega,\; 30\,|-R\Psi_{RR} + \Psi_R - R\Psi_{ZZ} - RS| \le R$ | `✓` Lean (1,152 `Aff2` cells) |
| `Noether.Library.GradShafranov` | `gsPinn_divB_zero` | $\forall R > 0, Z,\; \partial_R(R B_R) + \partial_Z(R B_Z) = 0$ | `✓` Lean (`HasDerivAt`) |
| `Noether.Library.GradShafranov` | `gsPinn_true_solution_error_bound` | $\forall \Psi_{\text{true}},\; |\Psi_\theta - \Psi_{\text{true}}| \le \frac{1}{240}$ (2.1% peak) | `✓` Lean (GS Barrier MP) |
| `Noether.Library.GradShafranov` | `gsPinn_true_shafranov_shift` | $\forall \Psi_{\text{true}},\; \Psi_{\text{true}}(1.6, 0) > \Psi_{\text{true}}(1.4, 0)$ | `✓` Lean |
| `broken_grad_shafranov_pinn` | `bc_R2` | Missing $(2 - R)$ factor (negative control) | `x` expected fail |

---

## 4. Reproduce

```bash
noether check examples/pinn/grad_shafranov_pinn.py --no-cache
```

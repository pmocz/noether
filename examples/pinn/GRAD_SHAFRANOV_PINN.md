# A PINN for the Grad–Shafranov Operator, with a Certified Error Bound

This example trains a small neural network to solve a linear PDE built on the Grad–Shafranov
operator, then proves in Lean how far the network can be from the exact solution, without
knowing that solution. The error bound is the result. The rest of the theorems are
consequences of it, or hold by construction.

## 1. The problem

On the box $\Omega = [1, 2] \times [-\frac{1}{2}, \frac{1}{2}]$ in $(R, Z)$:

$$-\Delta^*\Psi \;\equiv\; -\partial_{RR}\Psi + \frac{1}{R}\,\partial_R\Psi - \partial_{ZZ}\Psi \;=\; S(R, Z), \qquad \Psi\big|_{\partial\Omega} = 0,$$

$$S(R, Z) = 16\,(R - 1)(2 - R)\!\left(\tfrac{1}{4} - Z^2\right)\!\Bigl(R^2 + 1 + 2\bigl(\tfrac{1}{4} - Z^2\bigr)\Bigr).$$

$\Delta^*$ is the operator of the axisymmetric MHD equilibrium equation, and the $\frac{1}{R}\partial_R$
term is its toroidal curvature. The problem is a test problem, not a tokamak equilibrium:

- **It is linear.** In a real equilibrium the right-hand side is $\mu_0 R^2 p'(\Psi) + FF'(\Psi)$, a
  function of the unknown $\Psi$. Here $S$ is a fixed function of position. The nonlinear case
  is where a maximum-principle bound gets hard, since it needs the right-hand side to be
  monotone in $\Psi$.
- **$S$ is manufactured.** It was chosen to vanish on the boundary. Its factor $R^2 + 1$ makes it
  larger on the outboard side, and that alone moves the peak outward (section 4).
- **The boundary is a rectangular wall** with $\Psi = 0$, not a flux surface.

## 2. The network

The network is a $2 \to 8 \to 1$ `ReLU³` network, multiplied by a factor that vanishes on the
walls:

$$\Psi_\theta(R, Z) = (R - 1)(2 - R)\!\left(\tfrac{1}{4} - Z^2\right) N_\theta\!\bigl(R - \tfrac{3}{2},\; 4 Z^2\bigr).$$

Its 33 weights are multiples of $1/1024$, so Lean and Python hold the same numbers exactly.
Four of the eight hidden neurons switch on or off inside $\Omega$. The other four are a cubic
polynomial there.

Against a Richardson-extrapolated finite-difference reference (from $321^2$ and $641^2$ grids,
itself accurate to about $10^{-5}$), the largest error is $1.6 \times 10^{-4}$, or 0.08% of the
peak flux $0.197$. Both the network and the reference have their peak at $R \approx 1.556$.
These numbers are measured, not proved.

![PINN, its true error, and the 48x24 residual certificate](figures/grad_shafranov_pinn.png)

## 3. The result: a bound against the exact solution

The theorems are in [`lean/Noether/Library/GradShafranov.lean`](../../lean/Noether/Library/GradShafranov.lean).
The chain has three steps.

1. **Residual bound** (`gsPinn_residual_bound`). On a $48 \times 24$ grid of cells over
   $[1, 2] \times [0, \frac{1}{2}]$, extended to $Z < 0$ by symmetry, affine arithmetic shows
   $$\bigl|-R\,\partial_{RR}\Psi_\theta + \partial_R\Psi_\theta - R\,\partial_{ZZ}\Psi_\theta - R\,S\bigr| \le \frac{R}{30}.$$
   The derivatives in this bound are written out by hand, in Lean and in the JAX kernel.
   Lean proves they are the network's true derivatives (`gsPinn_hasDerivAt_*`).
2. **Maximum principle** (`gradShafranov_barrier_error_bound`). This is proved in Lean from
   scratch for $L w = -R w_{RR} + w_R - R w_{ZZ}$. It uses the barrier
   $B(Z) = \frac{1}{2}(\frac{1}{4} - Z^2)$, which satisfies $L B = R$. At an interior maximum,
   $w_R = 0$ removes the curvature term and $w_{RR}, w_{ZZ} \le 0$.
3. **Error bound** (`gsPinn_true_solution_error_bound`). Together, steps 1 and 2 give
   $$\bigl|\Psi_\theta(R, Z) - \Psi_{\mathrm{true}}(R, Z)\bigr| \le \frac{1}{60}\!\left(\frac{1}{4} - Z^2\right) \le \frac{1}{240}$$
   for every $\Psi_{\mathrm{true}}$ that is continuous on $\overline{\Omega}$, twice differentiable
   in $R$ and in $Z$ inside $\Omega$, zero on the walls, and solves the PDE.

**What this does not say:**

- **It assumes a solution exists.** The theorem is about every solution, so it also implies at
  most one exists. That one does exist is standard elliptic theory, not proved here.
- **It is loose.** $1/240 \approx 4.2 \times 10^{-3}$ (2.1% of the peak) is about 26 times the
  measured error. The bound also does not shrink near the walls $R = 1$ and $R = 2$, because
  the barrier depends only on $Z$.
- **It is about real numbers.** The network as evaluated in float32 is not covered.

## 4. Corollary: the solution is larger outboard than inboard

`gsPinn_true_shafranov_shift` proves $\Psi_{\mathrm{true}}(1.6, 0) > \Psi_{\mathrm{true}}(1.4, 0)$. The
network's gap there is about $0.020$, larger than twice the error bound, $2/240 \approx 0.0083$.

The theorem is named after the Shafranov shift, the outward displacement of a tokamak's
magnetic axis caused by toroidal geometry. Most of the asymmetry proved here comes from the
source instead. Finite-difference solutions with each effect switched off:

| Operator | Source | Peak at $R$ | $\Psi(1.6, 0) - \Psi(1.4, 0)$ |
|---|---|---|---|
| $\Delta^*$ (toroidal) | $S$ as above | 1.556 | 0.0205 |
| $\Delta^*$ (toroidal) | $S$ with $R^2 \to 2.25$ (symmetric) | 1.519 | 0.0072 |
| Laplacian | $S$ as above | 1.538 | 0.0134 |
| Laplacian | symmetric | 1.500 | 0 |

The toroidal term alone gives a gap of $0.0072$. That is below the $0.0083$ this certificate
needs, so with a symmetric source the method would not prove the shift. The theorem is a
correct statement about this source, not a certificate of the toroidal effect.

## 5. Properties that hold by construction

These are proved, but they hold for any network of this form, trained or not.

| Theorem | Why it holds |
|---|---|
| $\Psi_\theta = 0$ on the four walls | The factor $(R - 1)(2 - R)(\frac{1}{4} - Z^2)$ |
| $\Psi_\theta(R, -Z) = \Psi_\theta(R, Z)$ | The network sees $Z$ only through $4Z^2$ |
| $\partial_R(R B_R) + \partial_Z(R B_Z) = 0$ for $B_R = -\frac{1}{R}\partial_Z\Psi_\theta$, $B_Z = \frac{1}{R}\partial_R\Psi_\theta$ (`gsPinn_divB_zero`) | True for every smooth $\Psi$: the mixed partials commute |
| $0 \le \Psi_\theta \le \frac{1}{4}$ | Checked on an 8-cell grid ($N_\theta \in [0, 4]$). The true solution is non-negative anyway, by the maximum principle with $S \ge 0$; the peak is $0.197$ |

## 6. What is trusted

- **`native_decide`.** The two grid checks, the residual bound and the flux bounds, run as
  compiled code via `native_decide`. They add the axiom
  `gsResidualAffGridCheck_true._native.native_decide.ax_1_1` to the error bound and its
  corollary, which trusts Lean's compiler, not only its kernel. The maximum principle and
  `gsPinn_divB_zero` use only `propext`, `Classical.choice` and `Quot.sound`.
- **The Python–Lean link.** The obligations `noether check` generates from the JAX code are
  proved by rewriting them into the library's `gsPinn` and its derivatives. If the weights in
  Python and Lean disagree, those proofs fail.
- **The error bound and its corollary are library theorems**, about `gsPinn`, not obligations
  generated from the JAX code. They reach the JAX code through the rewriting above.

## 7. Summary

| Kernel | Obligation | Statement | Proved by |
|---|---|---|---|
| `grad_shafranov_pinn` | `bc_R1`, `bc_R2`, `bc_Zlo`, `bc_Zhi` | $\Psi_\theta = 0$ on the walls | Noether |
| `grad_shafranov_pinn` | `symm_Z` | $\Psi_\theta(R, -Z) = \Psi_\theta(R, Z)$ | hand proof |
| `grad_shafranov_pinn` | `nonnegative`, `upper_bound` | $0 \le \Psi_\theta \le \frac{1}{4}$ on $\Omega$ | hand proof (grid, `native_decide`) |
| `grad_shafranov_pinn` | `shafranov_shift` | $\Psi_\theta(1.625, 0) > \Psi_\theta(1.375, 0)$ (the network only) | hand proof |
| `grad_shafranov_pinn_residual` | `pde_residual_bound` | $30\,\lvert -R\Psi_{RR} + \Psi_R - R\Psi_{ZZ} - RS \rvert \le R$ on $\Omega$ | hand proof (1,152 cells, `native_decide`) |
| library | `gsPinn_true_solution_error_bound` | $\lvert \Psi_\theta - \Psi_{\mathrm{true}} \rvert \le \frac{1}{60}(\frac{1}{4} - Z^2) \le \frac{1}{240}$ | Lean (`native_decide` via the residual) |
| library | `gsPinn_true_shafranov_shift` | $\Psi_{\mathrm{true}}(1.6, 0) > \Psi_{\mathrm{true}}(1.4, 0)$ | Lean (`native_decide` via the residual) |
| library | `gsPinn_divB_zero` | $\partial_R(R B_R) + \partial_Z(R B_Z) = 0$ | Lean |
| `broken_grad_shafranov_pinn` | `bc_R2` | Missing $(2 - R)$ factor (negative control) | expected to fail |

## 8. Possible improvements

- **Tighter bound:** a barrier in both $R$ and $Z$ would shrink the bound near the walls, and
  might bring it under the $0.0036$ needed to certify the toroidal shift with a symmetric source.
- **Fewer trusted parts:** `decide +kernel` in place of `native_decide`, if the grid checks
  finish in reasonable time.
- **Toroidal effect alone:** a symmetric source, so that a proved outward shift comes from the
  toroidal term.
- **Nonlinear equilibrium:** a Solov'ev profile, or a right-hand side $f(R, \Psi)$ monotone in
  $\Psi$, to move toward a real one.

## 9. Reproduce

```bash
noether check examples/pinn/grad_shafranov_pinn.py --no-cache
```

The expected result is 4 proved by Noether, 5 by hand proofs, and 1 expected failure.

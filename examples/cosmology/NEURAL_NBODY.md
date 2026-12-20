# Lean-Certified Neural-P³M Cosmological N-Body Simulator

![Certified Neural-P³M Cosmological N-Body Simulation](figures/neural_nbody.png)

Cosmological N-body simulations evolve dark matter via the collisionless Vlasov–Poisson system. Standard Particle-Mesh (PM) FFT solvers are fast but wash out sub-grid halo structure on coarse grids; Particle-Particle Particle-Mesh (P³M) restores small-scale gravity with a short-range kernel, and modern learned surrogates (Neural-P³M) replace that short-range kernel with a neural network.

Unconstrained neural force surrogates can break Newton's third law, inject spurious linear or angular momentum, become repulsive, or lose compact support at the mesh cutoff $r_{\mathrm{cut}}$. This demo shows how **Noether** certifies a trained JAX neural short-range gravity kernel **and** the full symplectic Drift–Kick–Drift (DKD) N-body integrator in Lean 4 with **zero `sorry`s**, for **all particle counts $N$** and **all timesteps $T$**.

---

## 1. The Trained Neural Short-Range Force Kernel

We train a compact `1 → 8 → 1` `ReLU²` MLP $g_\theta(s)$ on the normalized squared distance $s = r^2 / r_{\mathrm{cut}}^2 \in [0, 1]$ to approximate a softened short-range gravitational force kernel:

$$g_\theta(s) = \sum_{k=1}^{8} w_k \, \max\!\bigl(0,\, c_k - s\bigr)^2$$

with exact dyadic rational weights ($k / 1024$) and $w_k \ge 0$, $c_k \in [0, 1]$. The network achieves **1.19% max error** against the exact softened short-range target with $g_\theta(0) = 0.9881$ and $g_\theta(1) = 0$ identically.

---

## 2. Formally Verified Theorems (Lean 4, Zero `sorry`s)

### Kernel Properties (`lean/Noether/Library/NeuralNBody.lean` & `examples/cosmology/neural_nbody.py`)

| Property | Lean Theorem | Meaning |
| --- | --- | --- |
| **Strict Attractiveness** | `neuralSrGravity_nonneg` | $g_\theta(s) \ge 0$ for all $s \in \mathbb{R}$ — gravity never becomes repulsive |
| **Exact Compact Cutoff** | `neuralSrGravity_cutoff` | $g_\theta(s) = 0$ for all $s \ge 1$ — zero force beyond $r_{\mathrm{cut}}$ (continuous $C^1$ cutoff) |
| **Monotone Decay** | `neuralSrGravity_antitone` | $s_1 \le s_2 \implies g_\theta(s_2) \le g_\theta(s_1)$ — force decays monotonically with distance |
| **Non-Singular Ceiling** | `neuralSrGravity_le_one` | $g_\theta(s) \le 1$ for all $s \ge 0$ — guaranteed force softening at $r \to 0$ |
| **IEEE-754 Running Error Bound** | `neural_sr_gravity_fl_error_bound` (`noether.ErrorBound()`) | $\forall\text{ Format},\,\forall s,\;|g_{\theta,\mathrm{fl}}(s) - g_\theta(s)| \le r_{\mathrm{fl}}(s)$ — max certified radius: **$9.91 \times 10^{-7}$** (`float32`), **$1.85 \times 10^{-15}$** (`float64`), **$8.14 \times 10^{-3}$** (`float16`), **$6.63 \times 10^{-2}$** (`bfloat16`) |
| **IEEE-754 Rounded Invariants** | `srGravityKernel_rounded_bounds` | $0 \le \mathrm{rnd}(g_\theta(s)) \le 1$ and $\mathrm{rnd}(g_\theta(1)) = 0$ for every round-to-nearest IEEE-754 `Format` |
| **Multi-Step Float Momentum Drift** | `nbody_float_momentum_drift` | $\left|\sum m_i v_{i,\mathrm{fl}}^{(T)} - \sum m_i v_{i,\mathrm{fl}}^{(0)}\right| \le T \left(\sum |m_i|\right) \varepsilon$ for **all $N$** and **all $T$** |
| **Exact-Kernel $L^\infty$ Error** | `srGravityKernel_approx_exact` | $\forall s \in [0, 1],\; |g_\theta(s) - g_{\mathrm{exact}}(s)| \le \frac{1}{64}$ (**1.56%**) via 512-cell quadratic-grid monotone interval certificate |
| **Pairwise Force Error ($\forall N$)** | `nbody_accel_error_bound` | $|a_{x,\theta}(i) - a_{x,\mathrm{exact}}(i)| \le \varepsilon_g \sum_j |m_j|\,|x_i - x_j|$ for every particle $i$ and **all $N$** |
| **Grönwall Trajectory Bound ($\forall T$)** | `nbody_gronwall_trajectory_bound` | $E_0 = 0 \;\land\; E_{t+1} \le (1 + \alpha) E_t + \beta \implies E_T \le \frac{\beta}{\alpha}\bigl((1 + \alpha)^T - 1\bigr)$ |

### Shape-Polymorphic N-Body Integrator (`∀ N, ∀ T`)

Embedded inside a symplectic Drift–Kick–Drift (DKD) leapfrog step `neural_nbody_dkd_step` with symbolic particle count `("N",)`:

| Property | Lean Theorem | Scope |
| --- | --- | --- |
| **Linear Momentum Conservation ($P_x$)** | `tensor_dkd_conserves_px` / `dkdTraj_conserves_px` | Exact in $\mathbb{R}$ for **all $N \in \mathbb{N}$** and **all $T \in \mathbb{N}$** |
| **Linear Momentum Conservation ($P_y$)** | `tensor_dkd_conserves_py` / `dkdTraj_conserves_py` | Exact in $\mathbb{R}$ for **all $N \in \mathbb{N}$** and **all $T \in \mathbb{N}$** |
| **Angular Momentum Conservation ($L_z$)** | `tensor_dkd_conserves_lz` / `dkdTraj_conserves_lz` | Exact in $\mathbb{R}$ for **all $N \in \mathbb{N}$** and **all $T \in \mathbb{N}$** (central radial force $\implies \sum_i \mathbf{r}_i \times \mathbf{F}_i = 0$) |
| **Exact Time-Reversibility** | `dkdStep_time_reversible` | Reversing velocities and stepping by $\Delta t$ exactly recovers initial positions and momenta |
| **Negative Control** | `broken_neural_nbody_kick` | Breaks Newton's 3rd law (`m_i` instead of `m_j`) — **rejected** by `noether check` |

---

## 3. 2D Cosmological Structure-Formation Benchmark

`examples/cosmology/run_cosmo_sim.py` evolves $N = 4096$ dark-matter particles ($64^2$ Zel'dovich Gaussian random field initial conditions) for 70 DKD steps on a periodic box, combining a CIC-deconvolved Ewald-split coarse PM mesh ($32^2$) with an exact 2D spatial cell list for the compact-support Lean-certified neural short-range force:

| Method | Mesh Size | Mean $P(k)$ Error | Large-Scale ($k/2\pi < 10$) Error | Max $|\Delta \mathbf{P}|$ |
| --- | ---: | ---: | ---: | ---: |
| **High-Res PM ($1024^2$ FFT)** | $1{,}048{,}576$ cells | Reference | Reference | $2.12 \times 10^{-9}$ |
| **Coarse PM ($32^2$ FFT)** | $1{,}024$ cells | 40.9% | 36.1% | $1.46 \times 10^{-9}$ |
| **Certified Neural-P³M ($32^2 + g_\theta$)** | **$1{,}024$ cells (1024× fewer)** | **6.7%** | **3.3%** | **$4.13 \times 10^{-9}$** |

*(In 3D cosmological runs, a $32\times$ coarser mesh reduces grid memory and FFT cost by $32^3 = 32{,}768\times$ while the Lean-certified short-range kernel restores sub-grid halo clustering.)*

### Out-of-Sample Generalization (`seed=137`, Zero Retuning)

Running the exact same Lean-certified kernel and Ewald split on an independent Gaussian random field realization (`--seed 137`) reproduces the new cosmic web and halo positions with **1.5%** large-scale ($k/2\pi < 10$) error, **9.9%** mean $P(k)$ error (vs. **25.6%** for Coarse PM), and $|\Delta \mathbf{P}| = 1.41 \times 10^{-9}$:

![Certified Neural-P³M Out-of-Sample Realization (seed=137)](figures/neural_nbody_seed137.png)

### Scale-Invariant Resolution Convergence (Zero Retraining)

Because 2D gravity is scale-free and $g_\theta(s)$ depends only on the dimensionless ratio $s = r^2 / r_{\mathrm{cut}}^2$, the **exact same Lean-certified weights** transfer to any base PM mesh $N_g^2$ via the analytical scaling $r_{\mathrm{cut}} \approx 1.78 / N_g$, $\mathrm{amp} \propto G / r_{\mathrm{cut}}^2 \propto N_g^2$ (`examples/cosmology/run_convergence.py`):

| Base Mesh ($N_g^2$) | Coarse PM $P(k)$ Error | Certified Neural-P³M $P(k)$ Error | Error Reduction | Max $|\Delta \mathbf{P}|$ |
| --- | ---: | ---: | ---: | ---: |
| **$16^2$** | 82.3% | **18.1%** | 4.5× | $9.17 \times 10^{-10}$ |
| **$32^2$** | 40.9% | **6.7%** | 6.1× | $5.09 \times 10^{-10}$ |
| **$64^2$** | 11.3% | **2.8%** | 4.0× | $8.99 \times 10^{-10}$ |
| **$128^2$** | 4.3% | **1.6%** | 2.7× | $1.39 \times 10^{-9}$ |

![Scale-Invariant Resolution Convergence](figures/neural_nbody_convergence.png)

### High-Resolution Convergence ($128^2 \to 1024^2$ vs. $2048^2$ Ground Truth)

Scaling up to $N = 128^2 = 16{,}384$ particles (85 DKD steps, $1024^2$ diagnostic grid probing $k/2\pi \le 450$) against a **$2048^2$ PM** ground truth (`examples/cosmology/run_hires_convergence.py`) — still using the **exact same Lean-certified $g_\theta$** with zero retraining:

| Base Mesh ($N_g^2$) | Coarse PM $P(k)$ Error | Certified Neural-P³M $P(k)$ Error | Error Reduction | Neural-P³M Runtime (vs. 798 ms $2048^2$) | Max $|\Delta \mathbf{P}|$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| **$128^2$** | 20.0% | **2.9%** | 6.9× | 619 ms (1.3× faster) | $1.63 \times 10^{-9}$ |
| **$256^2$** | 4.6% | **0.7%** | 6.7× | 618 ms (1.3× faster) | $9.44 \times 10^{-10}$ |
| **$512^2$** | 1.8% | **0.6%** | 3.1× | 389 ms (2.1× faster) | $8.08 \times 10^{-10}$ |
| **$1024^2$** | 0.3% | **0.4%** | 0.9× | 510 ms (1.6× faster) | $3.98 \times 10^{-10}$ |

![High-Resolution Convergence vs. 2048^2 Reference](figures/neural_nbody_hires_2048.png)

### 3D Cosmological N-Body ($16^3 \to 64^3$ vs. $256^3$ Ground Truth)

Running the **exact same Lean-certified $g_\theta(s)$** in **3D** (`examples/cosmology/run_cosmo_3d.py`, $N = 32^3 = 32{,}768$ particles, 45 DKD steps, analytical 3D Newtonian scaling $\mathrm{amp} = 75 \, G / r_{\mathrm{cut}}^3 \propto N_g^3$) against a **$256^3$ PM** ground truth ($16.8\text{M}$ grid cells):

| Base 3D Mesh ($N_g^3$) | Coarse PM $P(k)$ Error | Certified Neural-P³M $P(k)$ Error | Error Reduction | Mesh Reduction | Max $|\Delta \mathbf{P}|$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| **$16^3$** | 74.5% | **39.5%** | 1.9× | 4096× | $1.07 \times 10^{-9}$ |
| **$32^3$** | 57.6% | **13.1%** | 4.4× | **512×** | $4.11 \times 10^{-10}$ |
| **$64^3$** | 27.9% | **2.3%** | **12.1×** | **64×** | $5.83 \times 10^{-10}$ |

![3D Certified Neural-P³M Cosmological N-Body](figures/neural_nbody_3d.png)

---

## 4. Reproduce

Verify the JAX kernels and shape-polymorphic Lean proofs:

```bash
noether check examples/cosmology/neural_nbody.py --no-cache
```

Run the 2D cosmological N-body benchmark and regenerate the figure:

```bash
python examples/cosmology/run_cosmo_sim.py
```

---

## Key Files

- [`examples/cosmology/neural_nbody.py`](neural_nbody.py) — Verified JAX kernels (`neural_sr_gravity`, `neural_nbody_dkd_step`) and negative control (`broken_neural_nbody_kick`)
- [`examples/cosmology/run_cosmo_sim.py`](run_cosmo_sim.py) — 2D cosmological structure-formation benchmark and figure generator
- [`lean/Noether/Library/NeuralNBody.lean`](../../lean/Noether/Library/NeuralNBody.lean) — Lean 4 library with all kernel, conservation, and time-reversibility theorems
- [`lean/Noether/Proofs/NeuralSrGravity.lean`](../../lean/Noether/Proofs/NeuralSrGravity.lean) & [`lean/Noether/Proofs/NeuralNbodyDkdStep.lean`](../../lean/Noether/Proofs/NeuralNbodyDkdStep.lean) — Manual proof bridges from emitted JAX IR to the library theorems

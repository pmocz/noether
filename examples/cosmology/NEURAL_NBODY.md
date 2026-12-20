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

`examples/cosmology/run_cosmo_sim.py` evolves $N = 4096$ dark-matter particles ($64^2$ Zel'dovich Gaussian random field initial conditions) for 70 DKD steps on a periodic box, using an exact 2D spatial cell list for the compact-support neural short-range force:

| Method | Runtime (70 steps) | Speedup vs. $1024^2$ PM | Max $|\Delta \mathbf{P}|$ | Small-Scale Clustering |
| --- | ---: | ---: | ---: | --- |
| **High-Res PM ($1024^2$ FFT)** | 154.5 ms | 1.0× | $2.12 \times 10^{-9}$ | Reference |
| **Coarse PM ($32^2$ FFT)** | 7.3 ms | 21.2× | $1.46 \times 10^{-9}$ | Washes out halos ($k > k_{\mathrm{Nyq}}$) |
| **Certified Neural-P³M ($32^2 + g_\theta$)** | **131.6 ms** | **1.2×** | **$4.69 \times 10^{-10}$** | **Restores halos & high-$k$ $P(k)$** |

*(In 3D cosmological runs, the grid cost scales as $N_g^3 \log N_g$, so keeping a coarse PM mesh plus a compact short-range kernel yields a much larger speedup.)*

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

# A faster Euler solver, proved to be the same solver

[adirondax](https://github.com/AdirondaxProject/adirondax) (Apache-2.0) solves the 2-D Euler
equations with second-order finite volumes. This example takes the step it uses for its
Kelvin-Helmholtz problem (fixed time step, no slope limiter, periodic box), makes it faster, and
proves in Lean that each faster version computes the same thing over the reals, on every grid.

`adirondax_step` in `fused_euler.py` is a line-by-line copy of adirondax's step. The proofs are about
the copy; in float64 the two gave identical arrays after 64 steps.

![Density at t = 2 from the original and the fused solver, and their difference](figures/kelvin_helmholtz.png)

The whole Kelvin-Helmholtz run at 256², 3200 steps, takes 19.7 s with the original step, 1.5 s with
the fused one (13x) and 0.65 s with the fused one on 8 slabs (30x). In float32 the answers end at most
4.5e-4 apart; nearly all of that is the original's own rounding, as measured below.

## Speed

Float32 on an Apple M5 Pro CPU, JAX 0.12.1. The reference is adirondax's own function in a
`lax.scan`. All rows run on the same 15 cores: eight "devices" are eight XLA host devices, not more
hardware.

| | 256² (the example), ms/step | speedup | 1024², ms/step | speedup |
|---|---:|---:|---:|---:|
| adirondax | 6.06 | 1 | 29.3 | 1 |
| adirondax, each stage's result stored | 0.69 | 8.8 | 5.25 | 5.6 |
| fused step, nothing stored | 3.20 | 1.9 | 54.6 | 0.5 |
| **fused step** | 0.47 | **13.0** | 3.10 | **9.5** |
| fused, 8 slabs, ghost cells exchanged every step | 0.57 | 10.7 | 2.70 | 10.9 |
| ... every 2 steps | 0.37 | 16.6 | 2.34 | 12.6 |
| ... every 4 steps | 0.26 | 23.7 | 2.29 | 12.8 |
| **... every 8 steps** | 0.21 | **29.4** | 2.35 | **12.5** |

**Most of the gain is not algebra.** XLA's CPU compiler fuses each stage into every neighbour that
reads it, and so recomputes the slopes, the half step and the fluxes many times over.
`lax.optimization_barrier` makes it store them. Six of those in the original code, with no change to
the mathematics, give 8.8x at 256². The algebra gives a further 1.5x to 1.7x, and without the
barriers it can be slower than the original. This was measured on the CPU only.

Fusing across time pays when the grid is split between devices, since eight steps then need one
exchange of ghost cells. On one device, tiling over time gave nothing in earlier trials.

## What is proved

| Claim | |
|---|---|
| `fused_step` = `adirondax_step`, for density > 0, gamma > 1 and any cell size | proved for all `n`, `m` |
| `conserved(primitive(U))` = `U`, so steps can hand over conserved variables | proved for all `n`, `m` |
| `two_step_block`, `eight_step_block` = 2, 8 separate steps | proved for all `n`, `m` |

* **One step.** With no limiter the slopes are linear in the cells, so `dx` cancels from the face
  states and only `dt/dx` is left. Ghost cells are copied once, and slices replace the rolls.
* **Many steps.** A step is local, the same function of the 5 x 5 cells around each cell, so a step
  on a window of the periodic plane is a window on the next plane, two cells smaller on each side.
  The lemma `block_eq` holds for any number of steps, any grid, and even more ghost cells than cells.

Two shortcuts that look as good are not the same solver. Their error is a theorem too, for gas moving
at speed 1 without pressure on a 2 x 2 grid, with `λ = dt/dx` between 0 and 1:

| Shortcut | What goes wrong |
|---|---|
| `one_long_step`: one step of `2 dt` for two of `dt` | the density is off by `2λ²` times the jump between neighbours |
| `stale_ghosts`: two steps on the ghost cells of one | mass `λ²(3 - λ)(ρ₁ - ρ₀)` appears from nothing |

## What is not proved

* **Floats.** The proofs are over the reals. Over the example's whole run (3200 steps, to t = 2) the
  fused solver ends within 4e-13 of adirondax in float64. In float32, measured from adirondax in
  float64, the largest error is 1.0e-5 for the fused solver and 4.5e-4 for the original (with its
  stages stored).
* **The exchange between devices.** `ppermute` has no Lean model. The proof covers a block on the whole
  grid with ghost cells copied from it; the slabs were only compared numerically.
* **Chaining to adirondax over many steps** needs the density to stay nonzero after each step, which is
  a hypothesis of the round trip and not a consequence of the scheme.
* **Division by zero.** The claims use `total=True`: Lean's `x / 0` is `0`, so they say nothing of JAX's
  result where a density reaches zero or a pressure turns negative.

## Run it

```bash
noether check examples/fused_euler/fused_euler.py
python examples/fused_euler/_kelvin_helmholtz.py          # the whole run, and the figure
python examples/fused_euler/_benchmark.py --adirondax /path/to/adirondax
```

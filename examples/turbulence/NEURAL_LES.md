# A neural subgrid closure that cannot blow up

A learned turbulence model can fit data well and still destabilise the solver it is put in. This
example builds one for 1D Burgers turbulence whose physics is in the architecture. The theorems
hold **for every weight, hidden width and grid size**, so retraining cannot break them.

- [`neural_les.py`](neural_les.py): the closure, the solver and what is proved about them
- [`_run_burgers_les.py`](_run_burgers_les.py): training and comparison; results in
  [`burgers_les.json`](burgers_les.json)

## The model

On each face, with `du = u[i+1] - u[i]`, the subgrid flux is `mixing(du) * du`, where `mixing` is
the absolute value of a bias-free ReLU network of `du`, the sum of its two neighbours and the
size of their difference. Smagorinsky's model is the special case `mixing = C |du|`.

## What is proved

| kernel | theorem | what gives it |
|---|---|---|
| `closure` | no net force on the flow | it is a divergence |
| | Galilean invariant | it sees only velocity differences |
| | never adds energy | `abs` on the network's output |
| | symmetric under `u → -flip(u)` | symmetric features |
| | homogeneous of degree 2 in `u`, as Smagorinsky's | no biases; ReLU |
| `les_rhs` | conserves momentum, never adds energy, Galilean covariant | convective flux `(l² + lr + r²)/6` |
| `les_step` | conserves momentum; `Σu²` never grows, for any `dt ≥ 0` | relaxed midpoint step |
| `les_run` | the same after any number of adaptive steps | induction over the loop |

Assumptions: `inv_dx ≥ 0`, `nu ≥ 0`, `dt ≥ 0`. Six theorems are proved automatically and ten by
hand, in `lean/Noether/Proofs/`. They use Lean's three standard axioms only.

Two controls fail, as they should: `signed_closure` drops the `abs`, and `euler_les_step`
replaces the relaxed step with forward Euler.

## What it costs in accuracy

Decaying Burgers turbulence, `nu = 5e-4`. The reference is a 2048-cell run averaged to 64 cells.
Each entry is the relative L² error averaged over time and 32 unseen flows: the median over five
seeds, then the range. Only the first column resembles the training data. `nu` is fixed, so "10x
velocity" is ten times the Reynolds number.

| closure | same distribution | twice as long | 10x velocity | 128 cells | 32 cells |
|---|---|---|---|---|---|
| none | 0.641 (0.619–0.661) | 0.480 (0.462–0.503) | 2.542 (2.362–2.699) | 0.141 (0.141–0.143) | 1.947 (1.805–2.041) |
| Smagorinsky, fitted | 0.096 (0.095–0.097) | 0.085 (0.081–0.086) | 0.122 (0.121–0.124) | 0.053 (0.052–0.054) | 0.169 (0.167–0.173) |
| free network | 0.079 (0.065–0.096) | 0.124 (0.074–0.176) | 2.017 (1.873–2.128) | 0.055 (0.045–0.084) | 0.138 (0.103–0.177) |
| without `abs` * | 0.043 (0.031–0.081) | 0.039 (0.031–0.090) | 0.047 (0.033–0.132) | 0.024 (0.020–0.032) | 0.132 (0.100–1.803) |
| **certified** | 0.040 (0.037–0.075) | 0.038 (0.034–0.079) | 0.043 (0.039–0.085) | 0.021 (0.019–0.029) | 0.141 (0.127–0.237) |

\* Four seeds: in the fifth, training diverged to NaN. In another, 7 of 32 runs blew up on 32
cells; its error counts the other 25.

- **Against Smagorinsky** the certified closure is better for every seed in the first four
  columns, by about a factor of two. On 32 cells it wins for only three seeds of five.
- **Against the free network** it is better for every seed in the first four columns, most of all
  at a velocity the network never saw, where homogeneity decides the matter. On 32 cells it wins
  for only two of five.
- **Against the same network without `abs`** it is not more accurate. Of the four seeds where
  both trained, the unconstrained one is better for three in the first three columns and on 32
  cells, and worse for all four on 128. What `abs` buys is reliability: without it the energy rose
  above its initial value in every seed and case, by 1% to 38% and once by a factor of ten.

`les_step` gives the same errors as the plain midpoint rule to within 0.001, so the guarantee on
the time step is close to free here.

## On finer grids

The closures trained on 64 cells, run on finer grids without retraining. Relative L² error
against an 8192-cell run, on eight flows that no seed trained on; the certified column is the
median over five seeds, then the range. These flows differ from the table's above, and so do the
errors at 64 cells.

| cells | none | Smagorinsky | certified |
|---|---|---|---|
| 64 | 83.2% | 10.3% | 5.3% (4.6–7.7) |
| 128 | 14.7% | 5.90% | 2.63% (2.48–3.18) |
| 256 | 4.75% | 2.96% | 1.62% (1.51–1.78) |
| 512 | 1.36% | 1.25% | 0.80% (0.72–0.88) |
| 1024 | 0.34% | 0.43% | 0.28% (0.26–0.31) |
| 2048 | 0.080% | 0.127% | 0.068% (0.068–0.080) |
| 4096 | 0.016% | 0.035% | 0.014% (0.012–0.016) |

![Error against grid size](figures/les_resolution.png)

The certified closure fades as the grid resolves the shocks, though it knows neither `nu` nor the
cell size. Smagorinsky's does not fade fast enough: from 1024 cells it is worse than no closure.
At 4096 cells the certified closure and none are level: they differ by less than the reference's
own likely error, about 0.004%. Coarser grids are harder, as the 32-cell column above shows.

## What it looks like

![Animation: DNS against no closure, Smagorinsky and the certified closure](figures/les_vs_dns.gif)

Seed 3, whose certified closure has the median error of the five, on the unseen flow where that
closure has its median error. Without a closure the shocks break up into grid-scale oscillations.
Smagorinsky rings next to shocks; the certified closure mostly does not. Both smear a shock over
a cell or two, as 64 cells must. Of the properties listed, momentum and energy hold for the whole
time step, the others for the closure.

![Velocity at three times, at the training Reynolds number and ten times it](figures/les_vs_dns.png)

Over all 32 flows both closures follow the energy decay. The spectrum separates them:
Smagorinsky loses energy at the smallest resolved scales, and without a closure it piles up there.

![Energy decay, spectrum and error over 32 flows](figures/les_statistics.png)

![Velocity in space and time, and its difference from DNS](figures/les_space_time.png)

The figures' DNS uses 4096 cells, or 16384 at ten times the velocity, where shocks are too thin
for the table's 2048. That does not affect the table: averaged to 64 cells, the 2048-cell
reference differed from a converged run by 0.03% on average and 0.5% at most, on six flows.

## The theorem, exercised

1000 runs per seed with random weights over four decades and time
steps far past any CFL limit: energy never rose by more than 2e-16 of itself in a step, and
momentum stayed within 3e-14 of zero. Forward Euler gained energy or blew up in about 80% of them.

## What this does not show

- **Stable is not accurate.** Nothing here proves an error bound. At absurd time steps `les_step`
  is stable because it advances little: in 70% of the stress runs, less than half of `dt`. With a
  fixed `dt` two runs once stalled altogether, which is why `next_length` shortens rejected steps.
  That it then always reaches `t_end` is measured, not proved.
- **No backscatter.** The closure can only drain energy. In 3D turbulence energy also flows back
  from small scales locally, and forbidding it is a real restriction.
- **Exact arithmetic.** The theorems are over the reals. The experiment is in float64.
- **1D Burgers** has shocks but no vortices. It tests the method, not a claim about 3D turbulence.
- The baselines are small and trained alike, not tuned hard. They are not the state of the art.

## Reproducing

```bash
noether check examples/turbulence
for seed in 0 1 2 3 4; do python examples/turbulence/_run_burgers_les.py $seed; done   # ~3 min each
python examples/turbulence/_run_burgers_les.py summary
python examples/turbulence/_plot_burgers_les.py   # figures, ~2 min

python examples/turbulence/_run_burgers_resolution.py reference   # ~1 min
for seed in 0 1 2 3 4; do python examples/turbulence/_run_burgers_resolution.py $seed; done   # ~3 min each
python examples/turbulence/_run_burgers_resolution.py summary
```

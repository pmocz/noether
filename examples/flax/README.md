# Flax, proved

Theorems about real `flax.nnx` modules, not about re-implementations of them.

Each kernel here builds the real module, from `flax/nnx/...`, inside the function that
`@noether.prove` traces. It merges in weights of *symbolic* shape and calls the module's own
`__call__` or `update`. Lean then proves the property for **every** size, every weight and every
input:

```python
_GRU = nnx.split(nnx.GRUCell(1, 1, rngs=nnx.Rngs(0)))[0]   # the graph, built once at a toy size

def gru_cell(wi, bi, wh):                                   # the real cell, any size, any weights
    return nnx.merge(_GRU, {"dense_i": {"kernel": wi, "bias": bi}, "dense_h": {"kernel": wh}})

def in_unit_box(x):
    return forall_idx(x, lambda i: noether.and_(ge(at(x, i), -1.0), le(at(x, i), 1.0)))

def stays_in_box(f, h, xs, wi, bi, wh):
    return [in_unit_box(h)], in_unit_box(f(h, xs, wi, bi, wh))

@noether.prove(
    Custom(build=stays_in_box, name="state_stays_in_unit_box"),
    shapes={"h": "n", "xs": ("t", "m"), "wi": ("m", "3*n"), "bi": ("3*n",), "wh": ("n", "3*n")},
)
def gru_over_sequence(h, xs, wi, bi, wh):
    cell = gru_cell(wi, bi, wh)
    out, _ = jax.lax.scan(lambda c, x: (cell(c, x)[0], None), h, xs)
    return out
```

```
$ noether check examples/flax/recurrent.py
gru_over_sequence
  ✓ state_stays_in_unit_box  (∀ n t m)
```

`(∀ n t m)` means the proof covers every hidden size, every sequence length and every input
size. It also covers every value of every weight, including the ones your training run produces.

## What is proved

| file | module | theorem | how |
|---|---|---|---|
| `ema.py` | `nnx.EMA` | an update stays in any box `[lo, hi]` that holds the average and the parameter, for every decay in `[0, 1)` | hand |
| | | at update number `warmup_steps`, the rate is exactly `1 - decay` | hand |
| | | after that, it is the plain EMA `decay·avg + (1-decay)·param` | hand |
| | | with `decay = W/(W+1)`, warmup is *exactly* the running mean of the initial average and every parameter so far | hand |
| | | a whole training run (`lax.scan`, any number of steps) never leaves the box | hand |
| `recurrent.py` | `nnx.GRUCell` | one step: a state in `[-1, 1]` stays there | hand |
| | | a whole sequence, any length: likewise | hand |
| | `nnx.LSTMCell` | the hidden output is strictly inside `(-1, 1)`, with no hypothesis at all | hand |
| | | the cell state grows by at most 1 per step: `‖c'‖ ≤ ‖c‖ + 1` | hand |
| `layernorm.py` | `nnx.LayerNorm` | the output sums to zero | auto |
| | | shifting the input by a constant changes nothing, for every `eps > 0` | auto |
| | | the default "fast" variance `max(0, E[x²] − E[x]²)` is *exactly* the two-pass variance | auto |
| | | scaling the input changes nothing, when `eps = 0` | hand |
| | | the output's mean square is at most 1 | hand |
| `metrics.py` | `nnx.metrics.Welford` | after `update(a)`, `update(b)`: mean = `jnp.mean(a ++ b)`, std = `jnp.std(a ++ b)`, for every pair of batch sizes | hand |
| | `nnx.metrics.Average` | likewise for its `compute()` | hand |

"auto" means `noether_auto` closed the goal by itself. The "hand" proofs are in
`lean/Noether/Proofs/`. Most are short: a `simp only` that unfolds the module, then one lemma
from the new `Lemmas/Activation.lean`, `Lemmas/Convex.lean` or `Lemmas/Moments.lean`. The longest,
Welford's, is about fifteen lines.

The generated statements are readable. Here is `Average`'s, with the casts tidied:

```lean
theorem average_streaming_equals_batch {m n : ℕ} (a : Tensor [n]) (b : Tensor [m])
    (hdom0 : 0 + n + m ≠ 0) :
    ((0 + sum a) + sum b) / ((0 + n) + m) = mean (a ++ᵗ b)
```

The `0 +` terms are the metric's freshly reset state, and the hypothesis is the division in
`compute()`.

`tweet.py` is the Welford theorem on its own, in about twenty lines.

### Negative controls

`broken.py` pairs the same modules with claims that are easy to assume and are false:
LayerNorm scale invariance with `eps > 0`, a GRU landing in the box from anywhere, a bounded
LSTM cell state, and EMA warmup acting as a running mean after warmup. `noether check` fails
on all four. `python examples/flax/broken.py` prints a counterexample for each, computed by the
real modules. So the failures are false statements, not a weak prover. For the LayerNorm claim,
the leftover goal shows exactly why: `c²·var + eps` sits under the square root where
`c²·(var + eps)` would be needed.

## Bugs found along the way

### In Flax

1. **`nnx.RoPE` can't be exported with a symbolic sequence length.**
   `flax/nnx/nn/attention.py:425` (and `:383`) calls `jnp.arange(float(seq_len))`. `float()` of
   a symbolic dimension raises, so `jax.export` with `seq_len` symbolic fails. Fix:
   `jnp.arange(seq_len, dtype=...)`.
2. **`LayerNorm`, `RMSNorm`, `GroupNorm` and `InstanceNorm` test their scale and bias by
   truthiness.** `normalization.py:560-561, 694, 908-909, 1226-1227` use
   `if self.scale` / `if self.bias`. A `Variable`'s truth value is `len(value)`, so this raises
   at a symbolic feature size (shape-polymorphic export), and an empty scale or bias would be
   silently skipped. `BatchNorm` (`:383-384`) and `Linear` use `is not None`, which is what
   was meant.
3. **One empty batch makes `nnx.metrics.Welford` NaN forever.** `update` adds
   `values.mean()` and `values.var()` weighted by the batch size. For an empty batch both are
   NaN, and NaN × 0 is NaN. `Average` handles an empty batch fine. Noether surfaced this as
   the side conditions `n ≠ 0`, `m ≠ 0`, which `Welford`'s theorem needs and `Average`'s does
   not.
   ```python
   w = nnx.metrics.Welford(); w.update(values=jnp.array([])); w.update(values=jnp.array([1., 2.]))
   w.compute().mean   # nan
   ```
4. **`nnx.metrics` round float64 inputs to float32, even under `jax_enable_x64`.** `Average`
   and `Welford` keep their state in hard-coded float32 (`metrics.py:94, 179-180`), and JAX
   already warns that the implicit downcast in their in-place updates will become an error.
   ```python
   x = jnp.array([1e8 + 1, 1e8 + 3])          # x64 on: true mean 100000002
   a = nnx.metrics.Average(); a.update(values=x); a.compute()   # 100000000.0, float32
   ```
5. Minor: `nnx.state(nnx.Param(...))`, and `nnx.EMA` built around a bare `Variable`, fail with an
   opaque `IndexError` from `traverse_util.unflatten_mapping`.
6. Minor: a callable `decay` in `nnx.EMA` is never range-checked, unlike a float one. Also, the
   `uint32` update count is cast to `int32` for the schedule, so it goes negative after 2³¹
   updates.

The real-number model can't see one class of bug. `jnp.isfinite` is modelled as always true,
so the non-finite masking bug fixed in [google/flax#5619](https://github.com/google/flax/pull/5619) (`nnx.metrics.Average`) is invisible to these
proofs.

### In Noether (all fixed here)

- `lax.scan` from JAX 0.12 carries its arity in `ft_in`, not `num_consts`/`num_carry`. Lowering
  raised `KeyError`.
- A scan over a matrix of inputs emitted an ill-typed `sorry`. Now each step reads a row
  (`Tensor.row`, `Tensor.elem`), and several `xs` travel as a nested pair.
- Two inlined sub-functions with one name (e.g. three `jnp.var` calls at different shapes)
  emitted duplicate Lean `def`s. They now get `_2`, `_3`, … suffixes.
- **Two kernels with the same function name in different files shared one Lean module.** Each
  run overwrote the other's generated theorems and appended stubs to the other's hand proofs.
  `noether check` now refuses, with a message naming the other file. Every generated
  module records its source file, even when all of its proofs are hand-written.
- **`jax_enable_x64` leaked between files.** A file that switches it on changed how every
  kernel checked after it was traced: float32 constants became float64 ones, and hand proofs
  elsewhere went STALE. Each kernel now records the setting it was defined under, and the
  CLI resets it before importing each file.
- A scalar's `Tensor.ofInt`, compound dimensions like `3*n` in `shapes=`, and one-element arrays
  versus scalars each failed to emit or type-check.

## What Noether gained

- Lowering for `logistic` (sigmoid), `square`, `rsqrt`, `split`, `dim_as_value`, a vector-matrix
  `dot_general`, identity/unit `reshape`, and a scalar-overwrite `scatter`. Also recognition of
  `sum(x) / n` as `mean x`.
- `Tensor.append` (`++ᵗ`, for `jnp.concatenate`), `Tensor.row`, `Tensor.elem`, and
  `scan_invariant_of`: a one-step invariant that also uses a per-step hypothesis on the input
  lifts to the whole scan.
- Lemma files: `Activation` (sigmoid and tanh bounds, the GRU blend, the LSTM cell),
  `Convex` (convex combinations and EMA warmup rates), `Moments` (mean and variance algebra,
  their behaviour under shift and scale, and sums over a concatenation).

## Running it

```bash
noether check examples/flax/ema.py examples/flax/recurrent.py examples/flax/layernorm.py examples/flax/metrics.py
noether check examples/flax/broken.py     # 4 failed, by design
python examples/flax/broken.py            # the counterexamples
```

Floats are modelled as real numbers, so these theorems say nothing about rounding. A traced
attribute such as `EMA.decay` or `LayerNorm.epsilon` is installed with `nnx.data(...)` after
construction. That skips the constructor's own checks, so the examples restate them as
hypotheses.

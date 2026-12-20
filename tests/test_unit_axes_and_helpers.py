"""Regression tests for gaps found tracing flax models under JAX 0.12.

1. JAX 0.12 emits ``stack`` (``jnp.stack``) and ``unstack`` (iterating over an array).
2. A layer with one output declares ``(1,)`` biases and ``(n, 1)`` kernels; parameters keep their
   declared shapes, so they used to meet unit-free computed values in a broadcast that failed.
3. A hand-proved theorem's statement can name a helper definition (``jnp.hstack`` wraps
   ``atleast_1d`` in a ``jit``); the generated module must still define it.
4. Helper lemmas written in a hand-proof file, outside the proofs' tactic blocks, must be
   compiled with the proofs, not dropped.
"""

from __future__ import annotations

import jax.numpy as jnp
import pytest

import noether as nth
from noether import Real
from noether.errors import UnsupportedPrimitive
from noether.tracing import trace
from noether.lean.project import LeanProject
from noether.lean.theorem import build_theorem, emit_module
from noether.validate import validate


def _ok(fn, specs):
    report = validate(fn, specs, trials=6)
    assert report.ok, report.detail


# --- 1. stack / unstack ---------------------------------------------------------------------


def test_stack_scalars_into_vector():
    _ok(lambda a, b: jnp.sum(jnp.stack([a, b]) * jnp.array([1.0, 3.0])), {"a": Real[()], "b": Real[()]})


def test_unstack_vector_into_entries():
    def f(z):
        a, b, c = z
        return a * b - c

    _ok(f, {"z": Real[3]})


def test_stack_then_unstack_embedding():
    def f(t, x):
        a, c = jnp.stack([t, x])
        return a + jnp.cos(c)

    _ok(f, {"t": Real[()], "x": Real[()]})


def test_stack_of_vectors_is_refused_clearly():
    with pytest.raises(UnsupportedPrimitive, match="stack"):
        trace(lambda u, v: jnp.sum(jnp.stack([u, v])), {"u": Real[2], "v": Real[2]})


# --- 2. parameters with size-1 axes ----------------------------------------------------------


def test_dense_layer_with_one_output():
    # flax's weight-factorised Dense with features=1: kernel = g * v, g (1,), v (n, 1), b (1,)
    _ok(
        lambda x, g, v, b: (x @ (g * v) + b)[0],
        {"x": Real[4], "g": Real[1], "v": Real[4, 1], "b": Real[1]},
    )


def test_row_vector_parameter():
    _ok(lambda w, x: jnp.sum(w * x), {"w": Real[1, 3], "x": Real[3]})


def test_one_by_one_parameter():
    _ok(lambda s, x: jnp.sum(s * x), {"s": Real[1, 1], "x": Real[3]})


def test_scalar_times_unit_vector_parameter():
    _ok(lambda b: (2.0 * b)[0], {"b": Real[1]})


# --- 3. helper definitions of hand-proved theorems ------------------------------------------


def _hstack_theorem():
    @nth.prove(
        nth.Custom(name="nonneg", build=lambda fn, **kw: ([], nth.ge(fn(**kw), 0.0))),
        shapes={"a": (), "b": ()},
    )
    def hstack_sq(a, b):
        e = jnp.hstack([a, b])  # jnp wraps atleast_1d in a jit: a helper definition
        return jnp.sum(e * e)

    (ob,) = hstack_sq.__noether__.build_obligations()
    return build_theorem(ob)


def test_hand_proved_theorem_keeps_its_helper_defs():
    thm = _hstack_theorem()
    assert thm.defs, "expected jnp.hstack to bring a helper definition"
    helper = thm.defs[0].split("def ", 1)[1].split()[0]

    # Proved by hand: the generated module states no theorem, but must define the helper.
    text, spans = emit_module([], proofs={}, defs_only=[thm])
    assert f"def {helper}" in text
    assert thm.name not in spans
    assert f"theorem {thm.name}" not in text


# --- 4. helper lemmas in hand-proof files -----------------------------------------------------

_PROOFS = """import Noether
import Noether.Generated.Demo

open Noether Noether.Tensor

namespace Noether.Generated

/-- Before the first proof. -/
private theorem before (a : ℝ) : a + 0 = a := by
  ring

-- noether: demo_first stmt-hash=abc123
theorem demo_first (x : ℝ) : x = x := by
  simp only [before]
  rfl

private lemma between (a : ℝ) : 0 + a = a := by
  ring

-- noether: demo_second stmt-hash=def456
theorem demo_second (x : ℝ) : x = x := by
  rfl

@[simp] private theorem after (a : ℝ) : a * 1 = a := by ring

end Noether.Generated
"""


def test_proof_file_helpers_are_kept(tmp_path):
    proj = LeanProject(tmp_path)
    proj.ensure_dirs()
    proj.proof_file("Demo").write_text(_PROOFS)

    bodies = proj.read_proof_bodies("Demo")
    assert bodies == {"demo_first": "simp only [before]\n  rfl", "demo_second": "rfl"}

    preamble = proj.read_proof_preamble("Demo")
    for name in ("before", "between", "after"):
        assert f"theorem {name}" in preamble or f"lemma {name}" in preamble
    assert "demo_first" not in preamble and "end Noether.Generated" not in preamble
    assert preamble.index("before") < preamble.index("between") < preamble.index("after")


def test_preamble_is_emitted_before_the_theorems():
    thm = _hstack_theorem()
    text, spans = emit_module([thm], proofs={thm.name: "sorry"}, preamble="lemma helper_x : True := trivial")
    lines = text.splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("lemma helper_x"))
    assert at + 1 < spans[thm.name][0]

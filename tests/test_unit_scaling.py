"""Unit-scaling symmetry with several positive scale factors (examples/structure/unit_scaling.py).

The proofs run in CI's `noether check examples`; here the statements are pinned: each scale
factor is a real argument with a hypothesis `> 0`, which is what `noether_scaled` keys on, and
`|λ x|` stays in the statement for the proof to rewrite, not the emitter.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

import noether as nth
from noether.lean.theorem import build_theorem
from noether.validate import validate
from noether.typing import specs_from_shapes

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "structure" / "unit_scaling.py"


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("unit_scaling_example", EXAMPLE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    yield mod
    nth.clear_registry()


def _statement(fn) -> str:
    (obligation,) = fn.__noether__.build_obligations()
    return build_theorem(obligation).statement


@pytest.mark.parametrize(
    "name, shapes",
    [
        ("relative_guard", {"x": "n", "y": "n"}),
        ("floored_density", {"rho": "n", "rho_floor": ()}),
        ("signal_time_step", {"v": "n", "cs": "n", "dx": (), "cfl": ()}),
    ],
)
def test_lowering_agrees_with_jax(module, name, shapes):
    fn = getattr(module, name)
    report = validate(fn, specs_from_shapes(fn, shapes), seed=0)
    assert report.ok, report.detail


def test_each_scale_factor_is_a_positive_hypothesis(module):
    text = _statement(module.signal_time_step)
    assert "(b : ℝ) (c : ℝ)" in text
    assert "(hyp0 : b > (0 : ℝ)) (hyp1 : c > (0 : ℝ))" in text
    assert "Tensor.map abs ((Tensor.replicate b) * v)" in text


def test_a_floor_scales_with_its_density(module):
    text = _statement(module.floored_density)
    assert "Tensor.map₂ max ((Tensor.replicate a) * rho) (Tensor.replicate (a * rho_floor))" in text

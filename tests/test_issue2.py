"""Regression tests for the feedback in pmocz/noether#2 (trying Noether on a small FV code).

1. Lowering for operators a finite-volume code reaches for: ghost cells (`jnp.pad`, periodic
   padding), reshapes, `jnp.arange`, `jnp.mod`/`fmod`/`floor`, `~`, `jnp.all`/`any`, updates
   `u.at[1:].op(...)`, and concatenation along either axis of a 2-D state.
2. Integer indexing and unstacking along a leading axis at a symbolic size (`U[0]`, `rho, m = U`).
3. Sizes that agree with JAX only when `n >= 1` (`u[:1]` of a declared `n`) are refused with a
   hint to declare `n + 1`, not reported as a Noether bug.
4. Two kernels of one name in different files get different Lean modules.
"""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import pytest

import noether as nth
from noether import numpy as nnp
from noether.check import Checker
from noether.errors import UnsupportedPrimitive, UnsupportedShape
from noether.lean.cache import ProofCache
from noether.lean.project import LeanProject
from noether.lean.emit import emit_defs
from noether.tracing import trace
from noether.typing import specs_from_shapes
from noether.validate import validate

N, NX = {"u": "n"}, {"u": "n", "x": "n"}

# name -> (kernel, declared shapes); each must agree with JAX entry for entry
CASES = {
    "pad": (lambda u: jnp.pad(u, 1), N),
    "pad_constant": (lambda u: jnp.pad(u, (2, 1), constant_values=2.5), N),
    "pad_rank2": (lambda u: jnp.pad(u, ((1, 2), (0, 1))), {"u": ("n", "m")}),
    "pad_wrap": (lambda u: nnp.pad(u, (2, 3), mode="wrap"), N),
    "pad_wrap_axis1": (lambda u: nnp.pad(u, ((0, 0), (2, 1)), mode="wrap"), {"u": ("n", "m")}),
    "reshape": (lambda u: u.reshape(4, 2).mean(axis=1), {"u": 8}),
    "reshape_symbolic": (lambda u: u.reshape(-1, 2).sum(axis=1), {"u": "2*n"}),
    "flatten": (lambda u: u.reshape(-1), {"u": ("n", 3)}),
    "iota": (lambda u: u * jnp.arange(u.shape[0]), N),
    "mod": (lambda u, x: u * jnp.mod(x, -0.7), NX),
    "fmod": (lambda u, x: u * jnp.fmod(x, 0.3), NX),
    "floor": (lambda u, x: u * (x - jnp.floor(x)), NX),
    "ceil": (lambda u, x: u * jnp.ceil(x), NX),
    "not": (lambda u, x: jnp.where(~(x > 0), 0.0, u), NX),
    "all": (lambda u, x: jnp.where(jnp.all(x > -1.5), u, 0.0), NX),
    "any": (lambda u, x: jnp.where(jnp.any(x > 1.5), u, 0.0), NX),
    "at_multiply": (lambda u: u.at[1:].multiply(2.0), N),
    "at_set": (lambda u: u.at[1:].set(0.5), N),
    "at_max": (lambda u: u.at[1:].max(0.0), N),
    "at_add_array": (lambda u, y: u.at[1:].add(y), {"u": "n+1", "y": "n"}),
    "at_multiply_array": (lambda u, y: u.at[:2].multiply(y), {"u": 5, "y": 2}),
    "concat_axis1": (lambda u: jnp.concatenate([u, u], axis=1), {"u": ("n", "m")}),
    "concat_axis0": (lambda u: jnp.concatenate([u, 2 * u[:1]], axis=0), {"u": ("n+1", "m")}),
    "take_row": (lambda U: U[1] * U[0], {"U": (2, "n")}),
    "take_column": (lambda U: U[:, 1] - U[:, 0], {"U": ("n", 3)}),
    "shift_right": (lambda u: jnp.concatenate([u[:1], u[:-1]]), {"u": "n+1"}),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_lowering_agrees_with_jax(name: str):
    fn, shapes = CASES[name]
    fn.__name__ = name
    report = validate(fn, specs_from_shapes(fn, shapes), seed=0)
    assert report.ok, report.detail


def test_unstack_a_symbolic_state():
    def kinetic(U):
        rho, m = U
        return m * m / rho

    report = validate(kinetic, specs_from_shapes(kinetic, {"U": (2, "n")}), seed=0)
    assert report.ok, report.detail


def _lean(fn, shapes) -> str:
    return "\n".join(emit_defs(trace(fn, name=fn.__name__, shapes=shapes)))


def test_ghost_cells_render_as_pads():
    def ghost(u):
        return nnp.pad(u, 1, mode="wrap") + jnp.pad(u, 1)

    text = _lean(ghost, N)
    assert "Tensor.padWrap0" in text and "Tensor.pad0" in text


def test_indexing_past_a_symbolic_size_is_refused_with_a_hint():
    def first(U):
        return U[0]

    with pytest.raises(UnsupportedPrimitive, match="index 0 on an axis of size m"):
        trace(first, name="first", shapes={"U": ("m", "n")})


def test_a_size_that_holds_only_for_n_at_least_1_asks_for_n_plus_1():
    def shift_right(u):
        return jnp.concatenate([u[:1], u[:-1]])

    with pytest.raises(UnsupportedShape, match="n \\+ 1"):
        trace(shift_right, name="shift_right", shapes={"u": "n"})


# --- module names --------------------------------------------------------------------------


def _project(root: Path) -> LeanProject:
    (root / "Noether" / "Generated").mkdir(parents=True)
    (root / "Noether" / "Proofs").mkdir()
    (root / "lakefile.toml").write_text('name = "noether"\n')
    (root / "Noether.lean").write_text("import Noether.Tensor\n")
    (root / "Noether" / "Tensor.lean").write_text("-- tensors\n")
    return LeanProject(root)


def _kernel_from(path: Path):
    """`double` defined in the file `path`, registered with one property."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("def double(u):\n    return 2.0 * u\n")
    scope: dict = {}
    exec(compile(path.read_text(), str(path), "exec"), scope)
    nth.clear_registry()
    nth.prove(scope["double"], nth.Linear(in_="u"), shapes={"u": "n"})
    (spec,) = nth.api.registry()
    return spec


def test_kernels_of_one_name_in_two_files_get_two_modules(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    project = _project(tmp_path / "lean")
    checker = Checker(project, None, ProofCache(tmp_path / ".noether" / "cache.json"))  # type: ignore[arg-type]
    a = _kernel_from(tmp_path / "solver.py")
    b = _kernel_from(tmp_path / "radiation" / "limiters.py")
    checker.check([a, b], emit_only=True)
    generated = sorted(p.stem for p in (tmp_path / "lean" / "Noether" / "Generated").glob("*.lean"))
    assert len(generated) == 2 and "Double" in generated, generated

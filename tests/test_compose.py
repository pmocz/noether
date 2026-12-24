"""A kernel that calls another proved kernel is proved from the callee's theorems.

Lean is replaced by a stub that proves everything and records what it was asked to check, so
these tests cover what Noether emits and caches, not whether Lean accepts it.
"""

from pathlib import Path

import jax
import jax.numpy as jnp

import noether as nth
from noether.check import Checker
from noether.lean.cache import ProofCache
from noether.lean.driver import CheckResult
from noether.lean.project import LeanProject
from noether.report import Status

SHAPES = {"u": "n", "c": ()}


class StubLean:
    def __init__(self):
        self.checked: list[str] = []
        self.built: list[str] = []

    def check_file(self, path: Path) -> CheckResult:
        self.checked.append(path.stem)
        return CheckResult(True, (), "", "")

    def build_module(self, module: str) -> CheckResult:
        self.built.append(module)
        return CheckResult(True, (), "", "")

    def residual_goal(self, text: str) -> None:
        return None


def _checker(tmp_path: Path, lean: StubLean) -> Checker:
    root = tmp_path / "lean"
    if not root.exists():
        (root / "Noether" / "Generated").mkdir(parents=True)
        (root / "Noether" / "Proofs").mkdir()
        (root / "lakefile.toml").write_text('name = "noether"\n')
        (root / "Noether.lean").write_text("import Noether.Tensor\n")
    return Checker(LeanProject(root), lean, ProofCache(tmp_path / ".noether" / "cache.json"))  # type: ignore[arg-type]


def _kernels(step_body):
    """`step`, proved, and `twice`, which calls it."""
    nth.clear_registry()

    @nth.prove(nth.Conserves(nth.sum, of="u"), shapes=SHAPES)
    def step(u, c):
        return step_body(u, c)

    @nth.prove(nth.Conserves(nth.sum, of="u"), shapes=SHAPES)
    def twice(u, c):
        return step(step(u, c), c)

    return step, twice


def _upwind(u, c):
    return u - c * (u - jnp.roll(u, 1))


def _upwind_rearranged(u, c):
    return (1 - c) * u + c * jnp.roll(u, 1)


def test_the_decorated_kernel_runs_as_before():
    _, twice = _kernels(_upwind)
    u = jnp.arange(4.0)
    assert jnp.allclose(twice(u, 0.5), _upwind(_upwind(u, 0.5), 0.5))
    assert jnp.allclose(jax.jit(twice)(u, 0.5), twice(u, 0.5))


def test_a_caller_imports_the_callees_theorems_instead_of_its_body(tmp_path: Path):
    _, twice = _kernels(_upwind)
    lean = StubLean()
    results = _checker(tmp_path, lean).check([twice.__noether__])

    # The callee is checked first, though only the caller was asked for.
    assert [r.kernel for r in results] == ["step", "twice"]
    assert all(r.status is Status.PROVED for r in results)
    generated = tmp_path / "lean" / "Noether" / "Generated"
    caller = (generated / "Twice.lean").read_text()
    assert "import Noether.Generated.Spec.Step" in caller
    assert "open Noether.Generated.Spec.Step (step)" in caller
    assert "def step " not in caller
    spec = (generated / "Spec" / "Step.lean").read_text()
    assert "attribute [irreducible] Noether.Generated.Spec.Step.step" in spec
    assert "attribute [noether_spec] Noether.Generated.Spec.Step.step_conserves_u" in spec
    assert "attribute [noether_simp] Noether.Generated.Spec.Step.step_conserves_u" in spec
    assert (generated / "Spec" / ".gitignore").read_text().endswith("*\n")
    assert lean.built == ["Noether.Generated.Spec.Step"]


def test_rewriting_the_callee_keeps_the_callers_cached_proof(tmp_path: Path):
    _, twice = _kernels(_upwind)
    _checker(tmp_path, StubLean()).check([twice.__noether__])

    _, twice = _kernels(_upwind_rearranged)
    lean = StubLean()
    results = _checker(tmp_path, lean).check([twice.__noether__])
    assert lean.checked == ["Step"]
    assert {r.kernel: r.cached for r in results} == {"step": False, "twice": True}


def test_a_callee_with_a_division_is_unfolded(tmp_path: Path):
    _, twice = _kernels(lambda u, c: u / c)
    _checker(tmp_path, StubLean()).check([twice.__noether__])
    caller = (tmp_path / "lean" / "Noether" / "Generated" / "Twice.lean").read_text()
    assert "Spec" not in caller
    assert "@[noether_simp] noncomputable def step " in caller


def test_a_loop_state_does_not_capture_a_parameter_of_the_same_name(tmp_path: Path):
    nth.clear_registry()

    @nth.prove(nth.Conserves(nth.sum, of="u"), shapes=SHAPES)
    def loop(u, c):
        out, _ = jax.lax.scan(lambda v, _: (_upwind(v, c), None), u, None, length=3)
        return out

    _checker(tmp_path, StubLean()).check([loop.__noether__])
    text = (tmp_path / "lean" / "Noether" / "Generated" / "Loop.lean").read_text()
    assert "(fun c' => loop_body c c')" in text


def test_a_loop_over_inputs_reads_one_row_per_step(tmp_path: Path):
    nth.clear_registry()

    @nth.prove(nth.Conserves(nth.sum, of="u"), shapes={"u": "n", "xs": ("t", "n")})
    def loop(u, xs):
        out, _ = jax.lax.scan(lambda v, x: (v + x - jnp.roll(x, 1), None), u, xs)
        return out

    _checker(tmp_path, StubLean()).check([loop.__noether__])
    text = (tmp_path / "lean" / "Noether" / "Generated" / "Loop.lean").read_text()
    assert "(fun c x => loop_body c x) u t (fun k => Tensor.row xs k)" in text

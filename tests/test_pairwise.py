"""Pairwise differences and sums over a later axis, and the report when Lean cannot read a claim."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import noether as nth
from noether import Custom, eq
from noether.check import Checker
from noether.lean.cache import ProofCache
from noether.lean.driver import CheckResult, Diagnostic, LeanDriver
from noether.lean.project import LeanProject
from noether.report import Status


def vectors(x, m):
    return jnp.sum(m[None, :] * (x[None, :] - x[:, None]), axis=1)


def points(x, m):
    return jnp.sum(m[None, :, None] * (x[None, :, :] - x[:, None, :]), axis=1)


def stretched_last(x, m):
    return x[:, :, None] * x[:, None, :] + m[None, None, :]


@pytest.fixture(autouse=True)
def registry():
    nth.clear_registry()
    yield
    nth.clear_registry()


@pytest.mark.parametrize(
    "fn, shapes, x, m",
    [
        (vectors, {"x": ("N",), "m": ("N",)}, (4,), (4,)),
        (points, {"x": ("N", "D"), "m": ("N",)}, (4, 3), (4,)),
        (stretched_last, {"x": ("N", "D"), "m": ("D",)}, (4, 3), (3,)),
    ],
)
def test_the_lowered_kernel_is_the_kernel(fn, shapes, x, m):
    from noether.ir.from_jaxpr import lower_closed_jaxpr
    from noether.ir.interp import eval_func

    rng = np.random.default_rng(0)
    x, m = rng.normal(size=x).astype(np.float32), rng.normal(size=m).astype(np.float32)
    func = lower_closed_jaxpr(jax.make_jaxpr(fn)(x, m), fn.__name__)
    np.testing.assert_allclose(eval_func(func, [x, m], {}), fn(x, m), rtol=1e-4, atol=1e-5)
    nth.prove(fn, nth.Homogeneous(1, in_="m"), shapes=shapes)
    (spec,) = nth.api.registry()
    assert spec.build_obligations()


def test_the_shape_is_written_only_where_lean_could_not_tell(tmp_path):
    def text(fn, *shapes):
        from noether.ir.from_jaxpr import lower_closed_jaxpr
        from noether.lean.emit import emit_def

        args = [np.ones(s, np.float32) for s in shapes]
        return emit_def(lower_closed_jaxpr(jax.make_jaxpr(fn)(*args), fn.__name__))

    assert "sumAxis (s := [4, 4]) ⟨1, by simp⟩" in text(vectors, (4,), (4,))
    assert "sumAxis ⟨1, by simp⟩" in text(lambda a: jnp.sum(2.0 * a, axis=1), (3, 4))


class Unreadable:
    """Lean, stopping at the statement, on the line before the proof."""

    def __init__(self, message):
        self.message = message

    def check_file(self, path):
        lines = path.read_text().splitlines()
        proofs = [i for i, line in enumerate(lines, 1) if line == "  noether_auto"]
        found = tuple(Diagnostic("error", i - 1, 23, self.message) for i in proofs)
        return CheckResult(False, found, "", "")

    def residual_goal(self, text):
        return None


def check(tmp_path, message, **kw):
    root = tmp_path / "lean"
    (root / "Noether" / "Generated").mkdir(parents=True)
    (root / "Noether" / "Proofs").mkdir()
    (root / "lakefile.toml").write_text('name = "noether"\n')
    claim = Custom(lambda f, x, m: eq(jnp.sum(m * f(x, m)), 0.0), "no_net_force")
    nth.prove(vectors, claim, shapes={"x": ("N",), "m": ("N",)}, **kw)
    checker = Checker(LeanProject(root), driver=Unreadable(message),
                      cache=ProofCache(tmp_path / "cache.json"))
    (result,) = checker.check(list(nth.api.registry()))
    return result, list((root / "Noether" / "Proofs").iterdir())


@pytest.mark.parametrize("declared", [{}, {"expect_fail": ["no_net_force"]}])
def test_a_statement_lean_cannot_read_is_an_error(tmp_path, declared):
    """Also when the claim is declared to fail: it has not, as nothing was claimed."""
    result, stubs = check(tmp_path, "failed to synthesize HMul", **declared)
    assert result.status is Status.ERROR
    assert "could not read the statement" in result.detail
    assert "failed to synthesize HMul" in result.detail
    assert not stubs


def test_a_proof_left_open_is_still_a_failure(tmp_path):
    result, stubs = check(tmp_path, "unsolved goals\n⊢ False")
    assert result.status is Status.FAILED and stubs


@pytest.mark.skipif(not LeanDriver.available(), reason="needs Lean")
def test_lean_adds_a_later_axis_sum_to_a_tensor():
    from noether.lean.project import default_root

    project = LeanProject(default_root())
    if not (project.root / ".lake" / "build" / "lib").exists():
        pytest.skip("needs the library built")
    path = project.auto_check_file("TestPairwise")
    path.write_text(
        "import Noether\nopen Noether\n"
        "example {N D : ℕ} (m : Tensor [N, D]) (s : Tensor [N, N, D]) :\n"
        "    m * Tensor.sumAxis ⟨1, by simp⟩ s + m = m + m * Tensor.sumAxis ⟨1, by simp⟩ s := by\n"
        "  funext i; simp [add_comm]\n"
    )
    result = LeanDriver(project).check_file(path)
    path.unlink()
    assert result.ok, result.diagnostics


@pytest.mark.parametrize("declared", [{}, {"expect_fail": ["no_net_force"]}])
def test_a_definition_lean_cannot_read_is_an_error(tmp_path, monkeypatch, declared):
    """A claim about a definition that Lean rejected has not failed either, on any run."""
    broken = CheckResult(False, (Diagnostic("error", 2, 0, "type mismatch"),), "", "")
    monkeypatch.setattr(Unreadable, "check_file", lambda self, path: broken)
    result, stubs = check(tmp_path, "", **declared)
    assert result.status is Status.ERROR
    assert "could not read a definition" in result.detail and not stubs
    assert not ProofCache(tmp_path / "cache.json").entries


def test_a_split_has_the_size_jax_gives_it():
    """`jnp.split` into three of `3*n`: the last piece has size `n`, not `3*n - 2*n`, which Lean
    does not take for `n` when the pieces are combined."""
    from noether.ir.from_jaxpr import lower_closed_jaxpr
    from noether.lean.emit import emit_def

    def gates(x):
        a, b, c = jnp.split(x, 3)
        return a * b + c

    (n,) = jax.export.symbolic_shape("n")
    closed = jax.make_jaxpr(gates)(jax.ShapeDtypeStruct((3 * n,), jnp.float32))
    text = emit_def(lower_closed_jaxpr(closed, "gates"))
    assert text.count("(m := n)") == 3
    x = np.arange(6, dtype=np.float32)
    from noether.ir.interp import eval_func

    func = lower_closed_jaxpr(jax.make_jaxpr(gates)(x), "gates")
    np.testing.assert_allclose(eval_func(func, [x], {}), gates(x))

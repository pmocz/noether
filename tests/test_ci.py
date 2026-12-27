"""What running Noether in CI relies on: a cache key that tracks the Lean library, declared
failures that pass the run and are cached, and generated modules that read the same in every
checkout, so a drift check can compare them.

Lean is replaced by a stub driver that passes or fails every theorem, and the Lean project by
one in a temporary directory, so nothing here touches the committed modules.
"""

from pathlib import Path
from subprocess import CompletedProcess

import jax.numpy as jnp
import pytest

import noether as nth
from noether.check import Checker
from noether.lean.cache import ProofCache
from noether.lean.driver import CheckResult, Diagnostic, LeanDriver
from noether.lean.project import LeanProject
from noether.report import (
    Status,
    exit_code,
    github_annotations,
    ledger_from,
    render,
    render_markdown,
)

REPO = Path(__file__).resolve().parents[1]


class StubLean:
    """Proves everything, or nothing: a failure is an error outside every theorem's span,
    which fails each theorem in the module."""

    def __init__(self, proves: bool):
        self.proves = proves
        self.runs = 0

    def check_file(self, path: Path) -> CheckResult:
        self.runs += 1
        if self.proves:
            return CheckResult(True, (), "", "")
        return CheckResult(
            False, (Diagnostic("error", 1, 0, "unsolved goals"),), "", ""
        )

    def residual_goal(self, text: str) -> None:
        return None


def _project(tmp_path: Path) -> LeanProject:
    root = tmp_path / "lean"
    (root / "Noether" / "Generated").mkdir(parents=True)
    (root / "Noether" / "Proofs").mkdir()
    (root / "lakefile.toml").write_text('name = "noether"\n')
    (root / "Noether.lean").write_text("import Noether.Tensor\n")
    (root / "Noether" / "Tensor.lean").write_text("-- tensors\n")
    return LeanProject(root)


def _checker(tmp_path: Path, lean: StubLean | None, **kw) -> Checker:
    """A checker on the temporary project, which persists across checkers like a CI cache."""
    root = tmp_path / "lean"
    return Checker(
        LeanProject(root) if root.exists() else _project(tmp_path),
        lean,  # type: ignore[arg-type]
        ProofCache(tmp_path / ".noether" / "cache.json"),
        **kw,
    )


def _kernel(fn, **kw):
    nth.clear_registry()
    nth.prove(fn, nth.Conserves(nth.sum, of="u"), shapes={"u": "n", "c": ()}, **kw)
    (spec,) = nth.api.registry()
    return spec


def leaky(u, c):
    return u - c * u


# --------------------------------------------------------------------------- sorry


def test_a_sorry_does_not_pass(tmp_path: Path, monkeypatch):
    out = '{"severity": "warning", "kind": "hasSorry", "data": "declaration uses `sorry`"}'
    driver = LeanDriver(_project(tmp_path))
    monkeypatch.setattr(driver, "_run", lambda args, **kw: CompletedProcess(args, 0, out, ""))
    assert not driver.check_file(driver.project.root / "Noether.lean").ok


# --------------------------------------------------------------------------- the cache key


def test_the_library_hash_tracks_the_support_library_only(tmp_path: Path):
    project = _project(tmp_path)
    before = project.library_hash()
    (project.generated_dir / "Kernel.lean").write_text("theorem t : True := trivial\n")
    (project.proofs_dir / "Kernel.lean").write_text("-- a hand proof\n")
    assert project.library_hash() == before
    (project.root / "Noether" / "Tensor.lean").write_text("-- tensors, changed\n")
    assert project.library_hash() != before


def test_a_library_change_invalidates_cached_passes(tmp_path: Path):
    kernel = _kernel(leaky)
    lean = StubLean(proves=True)
    _checker(tmp_path, lean).check([kernel])
    _checker(tmp_path, lean).check([kernel])
    assert lean.runs == 1
    (tmp_path / "lean" / "Noether" / "Tensor.lean").write_text("-- tensors, changed\n")
    _checker(tmp_path, lean).check([kernel])
    assert lean.runs == 2


# --------------------------------------------------------------------------- idioms


def test_the_report_says_when_an_idiom_was_rebuilt(tmp_path: Path):
    def rolled(u, c):
        return u - c * (u - jnp.roll(u, 1))

    note = "note: jnp.roll rebuilt as a single operation"
    lean = StubLean(proves=True)
    for _ in range(2):  # a cached result reports it too
        results = _checker(tmp_path, lean).check([_kernel(rolled)])
        assert render(results).count(note) == 1
    assert note not in render(_checker(tmp_path, lean).check([_kernel(leaky)]))


# --------------------------------------------------------------------------- expect_fail


@pytest.mark.parametrize("name", ["conserves sum(u)", "leaky_conserves_u"])
def test_a_declared_failure_passes_the_run_and_is_cached(tmp_path: Path, name: str):
    kernel = _kernel(leaky, expect_fail=[name])
    lean = StubLean(proves=False)
    (first,) = _checker(tmp_path, lean).check([kernel])
    assert first.status is Status.XFAIL and not first.cached
    assert exit_code([first]) == 0
    assert not (tmp_path / "lean" / "Noether" / "Proofs" / "Leaky.lean").exists()

    (second,) = _checker(tmp_path, lean).check([kernel])
    assert second.status is Status.XFAIL and second.cached
    assert lean.runs == 1
    assert ledger_from([second]).expected_failures == ["leaky: conserves sum(u)"]


def test_a_declared_failure_that_proves_fails_the_run(tmp_path: Path):
    kernel = _kernel(leaky, expect_fail=["conserves sum(u)"])
    (result,) = _checker(tmp_path, StubLean(proves=True)).check([kernel])
    assert result.status is Status.XPASS
    assert exit_code([result]) == 1


def test_a_cached_pass_does_not_satisfy_a_new_expect_fail(tmp_path: Path):
    lean = StubLean(proves=True)
    _checker(tmp_path, lean).check([_kernel(leaky)])
    (result,) = _checker(tmp_path, lean).check(
        [_kernel(leaky, expect_fail=["conserves sum(u)"])]
    )
    assert result.status is Status.XPASS and lean.runs == 2


def test_an_undeclared_failure_still_fails_and_is_not_skipped_next_time(tmp_path: Path):
    lean = StubLean(proves=False)
    (result,) = _checker(tmp_path, lean).check([_kernel(leaky)])
    assert result.status is Status.FAILED and exit_code([result]) == 1
    _checker(tmp_path, lean).check([_kernel(leaky)])
    assert lean.runs == 2


def test_expect_fail_naming_nothing_is_an_error(tmp_path: Path):
    kernel = _kernel(leaky, expect_fail=["conserves mass"])
    results = _checker(tmp_path, StubLean(proves=True)).check([kernel])
    errors = [r for r in results if r.status is Status.ERROR]
    assert len(errors) == 1 and "leaky_conserves_u" in errors[0].detail
    assert exit_code(results) == 1


# --------------------------------------------------------------------------- drift check


def test_emit_check_finds_a_changed_statement_and_writes_nothing(tmp_path: Path):
    _checker(tmp_path, None).check([_kernel(leaky)], emit_only=True)
    module = tmp_path / "lean" / "Noether" / "Generated" / "Leaky.lean"
    committed = module.read_text()

    frozen = _checker(tmp_path, None, frozen=True)
    frozen.check([_kernel(leaky)], emit_only=True)
    assert frozen.drifted == []

    def doubled(u, c):
        return u - 2.0 * c * u

    doubled.__name__ = "leaky"  # the same kernel, edited
    frozen = _checker(tmp_path, None, frozen=True)
    frozen.check([_kernel(doubled)], emit_only=True)
    assert frozen.drifted == [module]
    assert module.read_text() == committed


def test_generated_modules_record_sources_relative_to_the_repository(tmp_path: Path):
    checker = Checker(LeanProject(REPO / "lean"))
    assert checker._relative(f"{__file__}:12") == "tests/test_ci.py"
    assert checker._relative("/elsewhere/kernel.py:3") == "/elsewhere/kernel.py"


# --------------------------------------------------------------------------- CI output


def test_the_summary_and_annotations_name_what_needs_attention(tmp_path: Path):
    kernel = _kernel(leaky)
    results = _checker(tmp_path, StubLean(proves=False)).check([kernel])
    summary = render_markdown(results, ledger_from(results))
    assert "1 of 1 obligations need attention" in summary
    assert "| ✗ | `leaky` | conserves sum(u) |" in summary
    (line,) = github_annotations(results, str(REPO))
    assert line.startswith("::error file=tests/test_ci.py,line=")
    assert "title=noether leaky::conserves sum(u): failed" in line
    assert "\n" not in line


def test_nothing_is_annotated_when_everything_holds_as_declared(tmp_path: Path):
    passing = _checker(tmp_path, StubLean(proves=True)).check([_kernel(leaky)])
    assert github_annotations(passing, str(REPO)) == []
    assert "All 1 obligations hold as declared" in render_markdown(
        passing, ledger_from(passing)
    )


# --- keeping a project's copy of the Lean library current ---------------------------------


def _library(root: Path, lemma: str = "theorem a : True := trivial") -> Path:
    (root / "Noether" / "Lemmas").mkdir(parents=True)
    (root / "lakefile.toml").write_text('name = "noether"\n')
    (root / "Noether.lean").write_text("import Noether.Lemmas.A\n")
    (root / "Noether" / "Lemmas" / "A.lean").write_text(lemma)
    return root


def test_sync_library_updates_the_library_and_leaves_the_project_alone(tmp_path):
    from noether.lean.project import diff_library, sync_library

    source = _library(tmp_path / "pkg", "theorem a : True := by trivial")
    (source / "Noether" / "Lemmas" / "B.lean").write_text("theorem b : True := trivial")
    target = _library(tmp_path / "proj")
    for d, text in [("Generated", "-- statement"), ("Proofs", "-- my proof")]:
        (target / "Noether" / d).mkdir()
        (target / "Noether" / d / "K.lean").write_text(text)
    (target / "Noether" / "Mine.lean").write_text("-- the user's own")

    diff = sync_library(source, target)

    assert diff.changed == [Path("Noether/Lemmas/A.lean")]
    assert diff.missing == [Path("Noether/Lemmas/B.lean")]
    assert diff.extra == [Path("Noether/Mine.lean")]
    assert (target / "Noether/Lemmas/A.lean").read_text() == "theorem a : True := by trivial"
    assert (target / "Noether/Lemmas/B.lean").exists()
    assert (target / "Noether/Generated/K.lean").read_text() == "-- statement"
    assert (target / "Noether/Proofs/K.lean").read_text() == "-- my proof"
    assert (target / "Noether/Mine.lean").exists()
    assert not diff_library(source, target).outdated


def test_outdated_library_compares_with_the_installed_noether(tmp_path, monkeypatch):
    from noether.lean import project

    source = _library(tmp_path / "pkg")
    target = _library(tmp_path / "proj")
    monkeypatch.setattr(project, "packaged_lean", lambda: source)
    assert project.outdated_library(target) is None
    assert project.outdated_library(source) is None
    (source / "Noether/Lemmas/A.lean").write_text("theorem a : True := by trivial")
    diff = project.outdated_library(target)
    assert diff is not None and diff.changed == [Path("Noether/Lemmas/A.lean")]

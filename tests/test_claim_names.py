"""Two claims of one kind on one argument ask for the same theorem name, and must not share it:
a cached pass, a hand proof or an `expect_fail` of one would then count for the other.

Lean is replaced by a stub that accepts or rejects everything, so these tests cover what Noether
asks and caches, not whether Lean accepts it.
"""

from pathlib import Path

import jax.numpy as jnp

import noether as nth
from noether.check import Checker
from noether.lean.cache import ProofCache
from noether.lean.driver import CheckResult, Diagnostic
from noether.lean.project import LeanProject
from noether.report import Status


class StubLean:
    """Rejects each theorem whose statement contains one of `rejects`."""

    def __init__(self, *rejects: str):
        self.rejects = rejects

    def check_file(self, path: Path) -> CheckResult:
        bad = tuple(
            Diagnostic("error", n, 0, "unsolved goals")
            for n, line in enumerate(path.read_text().splitlines(), 1)
            if line.startswith("    ((spread ") and any(r in line for r in self.rejects)
        )
        return CheckResult(not bad, bad, "", "")

    def residual_goal(self, text: str) -> None:
        return None


def shifted(X):
    return X + 1.0


def doubled(X):
    return 2.0 * X


def _kernel(*props, **kw):
    nth.clear_registry()

    @nth.prove(*props, shapes={"X": "n"}, **kw)
    def spread(X):
        return X - jnp.roll(X, 1)

    return spread.__noether__


def _invariant(under):
    return nth.Invariant(under=under, in_="X")


def _check(tmp_path: Path, kernel, *rejects: str):
    root = tmp_path / "lean"
    if not root.exists():
        (root / "Noether" / "Generated").mkdir(parents=True)
        (root / "Noether" / "Proofs").mkdir()
        (root / "lakefile.toml").write_text('name = "noether"\n')
        (root / "Noether.lean").write_text("import Noether.Tensor\n")
    cache = ProofCache(tmp_path / ".noether" / "cache.json")
    results = Checker(LeanProject(root), StubLean(*rejects), cache).check([kernel])  # type: ignore[arg-type]
    return {r.property_name: r.status for r in results}


def _names(*props) -> list[str]:
    return [o.name for o in _kernel(*props).build_obligations()]


def test_the_first_claim_keeps_its_name_and_the_next_is_numbered():
    assert _names(_invariant(shifted)) == ["spread_invariant_X"]
    assert _names(_invariant(shifted), _invariant(doubled), _invariant(jnp.negative)) == [
        "spread_invariant_X",
        "spread_invariant_X_2",
        "spread_invariant_X_3",
    ]


def test_a_number_never_takes_a_name_another_claim_asked_for():
    def claim(name):
        return nth.Custom(name=name, build=lambda f, X: nth.eq(f(X), f(X)))

    names = _names(claim("same"), claim("same"), claim("same_2"))
    assert names == ["spread_same", "spread_same_3", "spread_same_2"]


def test_a_claim_named_in_words_gets_a_lean_identifier():
    def claim(name):
        return nth.Custom(name=name, build=lambda f, X: nth.eq(f(X), f(X)))

    names = _names(claim("4x time doubles SNR"), claim("4x time-doubles SNR"))
    assert names == ["spread_4x_time_doubles_SNR", "spread_4x_time_doubles_SNR_2"]


def test_a_cached_pass_does_not_count_for_a_false_claim_of_the_same_kind(tmp_path: Path):
    times_two = "(2 : ℝ)"
    assert _check(tmp_path, _kernel(_invariant(shifted)), times_two) == {
        "invariant under shifted(X)": Status.PROVED
    }
    both = _kernel(_invariant(doubled), _invariant(shifted))
    assert _check(tmp_path, both, times_two) == {
        "invariant under doubled(X)": Status.FAILED,
        "invariant under shifted(X)": Status.PROVED,
    }


def test_expecting_one_claim_to_fail_does_not_excuse_the_other(tmp_path: Path):
    kernel = _kernel(
        _invariant(doubled),
        _invariant(shifted),
        expect_fail=["invariant under doubled(X)"],
    )
    assert _check(tmp_path, kernel, "spread") == {
        "invariant under doubled(X)": Status.XFAIL,
        "invariant under shifted(X)": Status.FAILED,
    }

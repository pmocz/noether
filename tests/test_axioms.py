"""The ledger lists what each proof rests on beyond Lean's standard axioms, as Lean reports it.

Lean is replaced by a stub that logs what `noether.lean.axioms.query` would."""

import re

import jax.numpy as jnp
import pytest

import noether as nth
from noether.check import Checker
from noether.lean import axioms
from noether.lean.cache import ProofCache
from noether.lean.driver import CheckResult, Diagnostic
from noether.lean.project import LeanProject
from noether.report import Status, ledger_from, render

NATIVE = "Lib.grid_ok._native.native_decide.ax_1_1"
STANDARD = "propext Classical.choice Quot.sound"


class StubLean:
    """Proves everything, and answers the query at the end of the file with `extra`."""

    def __init__(self, extra=""):
        self.extra, self.runs = extra, 0

    def check_file(self, path):
        self.runs += 1
        (listed,) = re.findall(r"names : List Name := \[(.*)\]", path.read_text())
        logged = tuple(
            Diagnostic("information", 99, 0, f"noether-axioms {n}: {STANDARD} {self.extra}")
            for n in re.findall(r"`Noether\.Generated\.(\w+)", listed)
        )
        return CheckResult(True, logged, "", "")


@pytest.fixture
def check(tmp_path):
    root = tmp_path / "lean"
    (root / "Noether" / "Generated").mkdir(parents=True)
    (root / "Noether" / "Proofs").mkdir()
    (root / "lakefile.toml").write_text('name = "noether"\n')
    project = LeanProject(root)

    @nth.prove(nth.Conserves(nth.sum, of="u"), shapes={"u": "n"})
    def shifted(u):
        return jnp.roll(u, 1)

    def run(lean):
        checker = Checker(project, driver=lean, cache=ProofCache(tmp_path / "cache.json"))
        (result,) = checker.check([shifted.__noether__])
        checker.cache.save()
        return result

    yield run
    nth.clear_registry()


def test_the_standard_axioms_are_not_news(check):
    result = check(StubLean())
    assert result.axioms == ()
    assert "no axioms beyond Lean's standard three" in ledger_from([result]).render()


def test_native_decide_is_listed_and_survives_the_cache(check):
    lean = StubLean(NATIVE)
    first, second = check(lean), check(lean)
    assert lean.runs == 1 and second.cached
    for result in (first, second):
        ledger = ledger_from([result])
        entry = "native_decide in Lib.grid_ok (trusts Lean's compiler)"
        assert ledger.extra_axioms == {entry: ["shifted: conserves sum(u)"]}
        assert entry in ledger.render()
        assert "no axioms beyond" not in ledger.render()
        assert "axioms beyond Lean's standard three are used" in render([result])


def test_a_sorry_behind_a_lemma_fails_the_theorem(check):
    result = check(StubLean("sorryAx"))
    assert result.status is Status.FAILED
    assert "sorry" in result.detail


def test_the_committed_module_does_not_ask(check):
    result = check(StubLean())
    assert "collectAxioms" not in open(result.lean_file).read()


def test_an_axiom_of_the_users_own_is_named():
    assert axioms.read(["noether-axioms t: propext My.cheat", "other"]) == {"t": ("My.cheat",)}
    assert axioms.describe("My.cheat") == "My.cheat"


def test_a_proof_whose_axioms_are_unknown_is_reported(check):
    lean = StubLean()
    lean.check_file = lambda path: CheckResult(True, (), "", "")
    ledger = ledger_from([check(lean)])
    assert ledger.unread_axioms == ["shifted: conserves sum(u)"]
    assert "no axioms beyond" not in ledger.render()

"""pytest integration.

Every ``@prove``d property becomes a test case, so proof obligations live in CI
next to the numerical tests rather than in a separate ritual nobody runs.

Lean is slow, so the plugin leans on the proof cache: unchanged kernels are not
re-proved.  When Lean is missing entirely the tests *skip* rather than pass --
an unproved obligation must never look like a proved one.
"""

from __future__ import annotations

import pytest

from .api import KernelSpec
from .check import Checker
from .errors import NoetherError
from .report import Status

_CHECKER: Checker | None = None
_RESULTS: dict[tuple[str, str], object] = {}


def pytest_addoption(parser):
    group = parser.getgroup("noether")
    group.addoption(
        "--noether-no-cache",
        action="store_true",
        help="re-run every Noether proof obligation, ignoring the cache",
    )
    group.addoption(
        "--noether-emit-only",
        action="store_true",
        help="emit Lean for each obligation but do not build it",
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "noether: property proof obligations discharged by Lean")


def pytest_collection_modifyitems(config, items):
    for item in items:
        if isinstance(item, NoetherItem):
            item.add_marker(pytest.mark.noether)


def pytest_collect_file(file_path, parent):
    if file_path.suffix == ".py" and file_path.name.startswith("test_noether"):
        return NoetherFile.from_parent(parent, path=file_path)
    return None


class NoetherFile(pytest.Module):
    """A test module whose ``@prove`` decorators become obligations."""

    def collect(self):
        yield from super().collect()
        module = self.obj
        specs = [
            obj.__noether__
            for obj in vars(module).values()
            if callable(obj) and hasattr(obj, "__noether__")
        ]
        for spec in specs:
            for prop in spec.properties:
                yield NoetherItem.from_parent(
                    self,
                    name=f"{spec.name}::{prop.describe()}",
                    kernel=spec,
                    property_index=spec.properties.index(prop),
                )


class NoetherItem(pytest.Item):
    def __init__(self, *, kernel: KernelSpec, property_index: int, **kwargs):
        super().__init__(**kwargs)
        self.kernel = kernel
        self.property_index = property_index

    def runtest(self):
        global _CHECKER
        if _CHECKER is None:
            _CHECKER = Checker.create(
                use_cache=not self.config.getoption("--noether-no-cache")
            )
        key = (self.kernel.name, self.property_index)
        if key not in _RESULTS:
            try:
                results = _CHECKER.check(
                    [self.kernel],
                    emit_only=self.config.getoption("--noether-emit-only"),
                )
            except NoetherError as exc:
                raise NoetherProofError(str(exc)) from None
            for i, r in enumerate(results):
                _RESULTS[(self.kernel.name, i)] = r
        result = _RESULTS.get(key)
        if result is None:
            raise NoetherProofError("Noether produced no result for this property")
        if result.status is Status.SKIPPED:
            pytest.skip(result.detail or "Lean unavailable")
        if result.status is Status.XFAIL:
            pytest.xfail(result.detail)
        if not result.status.ok:
            raise NoetherProofError(
                f"{result.property_name}: {result.status.value}\n{result.detail}\n\n"
                f"statement:\n{result.statement}"
            )
        if result.vacuous_risk:
            raise NoetherProofError(
                f"{result.property_name}: proved, possibly vacuously\n{result.witness_detail}\n\n"
                f"statement:\n{result.statement}"
            )

    def repr_failure(self, excinfo, style=None):
        if isinstance(excinfo.value, NoetherProofError):
            return str(excinfo.value)
        return super().repr_failure(excinfo, style)

    def reportinfo(self):
        return self.path, 0, f"noether: {self.name}"


class NoetherProofError(Exception):
    """An obligation Lean did not discharge."""

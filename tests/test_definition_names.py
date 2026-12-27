"""Two definitions that differ never share a name.

Definitions are merged by name on the way to Lean. If two that differ share one, Lean is shown the
first in place of the second, and proves claims that are false of the code.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import noether as nth
from noether.lean.theorem import build_theorem


@pytest.fixture(autouse=True)
def _registry():
    nth.clear_registry()
    yield
    nth.clear_registry()


def _theorems(kernel, shapes, *builds):
    claims = [nth.Custom(name=f"claim{i}", build=b) for i, b in enumerate(builds)]
    nth.prove(kernel, *claims, shapes=shapes)
    (spec,) = nth.registry()
    return [build_theorem(o) for o in spec.build_obligations()]


def _names(theorem):
    return [d.split("def ", 1)[1].split()[0] for d in theorem.defs]


def _sides(theorem):
    lhs, rhs = theorem.statement.split(":\n", 1)[1].split(" = ")
    return lhs, rhs


def test_one_helper_with_two_static_arguments():
    def kernel(u):
        return jnp.gradient(u, axis=0), jnp.gradient(u, axis=1)

    (thm,) = _theorems(kernel, {"u": ("n + 2", "n + 2")}, lambda f, u: nth.eq(*f(u)))
    assert _names(thm) == ["gradient", "gradient_alt2"]
    lhs, rhs = _sides(thm)
    assert "gradient u" in lhs and "gradient_alt2 u" in rhs


def test_the_two_helpers_may_be_in_different_theorems_of_one_module():
    def kernel(u):
        return jnp.gradient(u, axis=0), jnp.gradient(u, axis=1)

    shapes = {"u": ("n + 2", "n + 2")}
    rows, columns = _theorems(
        kernel, shapes,
        lambda f, u: nth.eq(jnp.gradient(u, axis=0), 0.0 * u),
        lambda f, u: nth.eq(jnp.gradient(u, axis=1), 0.0 * u),
    )
    assert _names(rows) != _names(columns)


def test_two_scans_in_one_kernel():
    def kernel(x, y):
        up = jax.lax.scan(lambda c, g: (c + g, None), x, y)[0]
        down = jax.lax.scan(lambda c, g: (c - g, None), x, y)[0]
        return up, down

    (thm,) = _theorems(kernel, {"x": (), "y": "n"}, lambda f, x, y: nth.eq(*f(x, y)))
    assert len(thm.defs) == 2
    lhs, rhs = _sides(thm)
    assert lhs.strip() != rhs.strip()


def test_two_while_loops_in_one_kernel():
    def kernel(x):
        up = jax.lax.while_loop(lambda c: c < 5.0, lambda c: c + 1.0, x)
        down = jax.lax.while_loop(lambda c: c > 5.0, lambda c: c - 1.0, x)
        return up, down

    (thm,) = _theorems(kernel, {"x": ()}, lambda f, x: nth.eq(*f(x)))
    assert len(thm.defs) == 4 and len(set(_names(thm))) == 4


def test_the_same_definition_keeps_one_name():
    def kernel(u):
        return jnp.gradient(u, axis=0) + jnp.gradient(2.0 * u, axis=0)

    build = lambda f, u: nth.eq(f(u), 3.0 * jnp.gradient(u, axis=0))  # noqa: E731
    for thm in _theorems(kernel, {"u": ("n + 2", "n + 2")}, build, build):
        assert [n for n in _names(thm) if n.startswith("gradient")] == ["gradient"]


def test_definitions_that_differ_only_in_a_long_captured_array():
    from noether.ir.core import Const, Func, Type, Var
    from noether.ir.from_jaxpr import _uniquely_named, one_module

    a = np.zeros(5000)
    b = a.copy()
    b[2500] = 1.0  # numpy elides this entry when it prints the array
    ty = Type("real", (5000,))
    f, g = (Func("f", (Var("x", ty),), (), Const("k", v, ty)) for v in (a, b))
    with one_module():
        assert [_uniquely_named(h).name for h in (f, g, f)] == ["f", "f_alt2", "f"]

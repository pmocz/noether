"""Two `lax.custom_root` solves are one Lean value only when they run the same solver.

`Noether.customRoot` is opaque, so Lean knows two solves are equal exactly when they are written the
same. Without the solver in the term, the root of `x = c` and the root of `x = 2 c` were both
`customRoot c u`, and the false claim that they agree was proved."""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

import noether as nth
from noether.errors import UnsupportedPrimitive
from noether.ir.solver import solver_id
from noether.lean.emit import emit_defs
from noether.lean.theorem import build_theorem

pytest.importorskip("jax.experimental.hijax")  # older JAX has no `custom_root` primitive to lower


@pytest.fixture(autouse=True)
def _registry():
    nth.clear_registry()
    yield
    nth.clear_registry()


def _relax(f, x0):
    return x0 - f(x0)


def _root(residual, u, solve=_relax):
    return lax.custom_root(residual, u, solve, lambda g, y: y)


def _solvers(fn, shapes):
    text = "\n".join(emit_defs(nth.trace(fn, shapes=shapes)))
    return re.findall(r"Noether\.customRoot (0x[0-9a-f]+) ", text)


def _differ(fn, shapes):
    ids = _solvers(fn, shapes)
    assert len(ids) == 2
    return ids[0] != ids[1]


CU = {"c": "n", "u": "n"}


def test_different_residuals():
    assert _differ(lambda c, u: _root(lambda x: x - c, u) + _root(lambda x: x - 2 * c, u), CU)


def test_the_false_claim_is_not_a_reflexivity():
    def once(c, u):
        return _root(lambda x: x - c, u)

    def twice(c, u):
        return _root(lambda x: x - 2 * c, u)

    nth.prove(
        once,
        nth.Custom(name="false", build=lambda f, c, u: nth.eq(f(c, u), twice(c, u))),
        nth.Custom(name="true", build=lambda f, c, u: nth.eq(f(c, u), once(c, u))),
        shapes=CU,
    )
    (spec,) = nth.registry()
    sides = [
        build_theorem(o).statement.split(":\n", 1)[1].split(" = ") for o in spec.build_obligations()
    ]
    assert sides[0][0].strip() != sides[0][1].strip()
    assert sides[1][0].strip() == sides[1][1].strip()


def test_one_residual_solved_two_ways():
    def fn(c, u):
        return _root(lambda x: x - c, u) + _root(lambda x: x - c, u, lambda f, x: x - 0.5 * f(x))

    assert _differ(fn, CU)


def test_solvers_that_differ_inside_a_loop():
    def loop(k):
        return lambda f, x0: lax.fori_loop(0, k, lambda _, x: x - 0.5 * f(x), x0)

    fn = lambda c, u: sum(_root(lambda x: x - c, u, loop(k)) for k in (3, 4))  # noqa: E731
    assert _differ(fn, CU)


def test_solvers_that_differ_in_a_captured_array():
    a, b = np.zeros(2000), np.zeros(2000)
    b[1000] = 1.0  # elided when numpy prints the array
    ids = [solver_id(jax.make_jaxpr(lambda x: x - k)(a)) for k in (a, b, a.copy())]
    assert ids[0] == ids[2] != ids[1]


def test_a_dimension_used_as_a_number():
    # Neither solver has an argument whose type mentions the dimension it multiplies by.
    def fn(a, b, c, u):
        n, m = a.shape[0], b.shape[0]
        return _root(lambda x: x - n * c, u) + _root(lambda x: x - m * c, u)

    assert _differ(fn, {"a": "n", "b": "m", "c": (), "u": ()})


def test_two_helpers_with_different_solvers_keep_two_definitions():
    @jax.jit
    def solve(c, u):
        return _root(lambda x: x - c, u)

    first = solve

    @jax.jit
    def solve(c, u):
        return _root(lambda x: x - 2 * c, u)

    text = emit_defs(nth.trace(lambda c, u: first(c, u) + solve(c, u), shapes=CU))
    assert len([d for d in text if "customRoot" in d]) == 2


def test_the_same_solver_is_the_same_everywhere():
    def fn(c, u):
        return _root(lambda x: x - c, u) + _root(lambda x: x - c, 2 * u)

    a, b = _solvers(fn, CU)
    assert a == b
    # Another trace, and another name for the grid size: a kernel called at `m` is the same kernel.
    assert _solvers(fn, CU) == _solvers(fn, {"c": "m", "u": "m"}) == [a, b]


def test_a_solver_that_calls_back_into_python_is_refused():
    def fn(c, u):
        ty = jax.ShapeDtypeStruct((), u.dtype)
        return _root(lambda x: x - c, u, lambda f, x0: jax.pure_callback(np.sin, ty, x0))

    with pytest.raises(UnsupportedPrimitive, match="custom_root"):
        nth.trace(fn, shapes={"c": (), "u": ()})


def test_a_solver_with_a_custom_derivative():
    @jax.custom_jvp
    def g(x):
        return jnp.sin(x)

    g.defjvp(lambda p, t: (g(*p), t[0]))
    fn = lambda c, u: _root(lambda x: g(x) - c, u) + _root(lambda x: g(x) - c, u)  # noqa: E731
    a, b = _solvers(fn, CU)
    assert a == b


def test_a_krylov_solver_with_a_custom_vjp():
    @jax.custom_vjp
    def g(x):
        return 2.0 * x

    g.defvjp(lambda x: (g(x), None), lambda _, t: (t,))

    def cg(steps):
        return lambda f, x0: jax.scipy.sparse.linalg.cg(lambda v: f(v) - f(0 * v), -f(0 * x0), maxiter=steps)[0]

    fn = lambda c, u: sum(_root(lambda x: g(x) - c, u, cg(k)) for k in (5, 5, 6))  # noqa: E731
    a, b, c = _solvers(fn, {"c": 4, "u": 4})
    assert a == b != c

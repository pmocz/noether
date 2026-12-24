"""Tests for PyTree/dict specs, ND roll/sum0/slice, opaque custom_root, and while_loop."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

import noether
from noether import Conserves, Custom, Real
from noether.ir import Root, While, free_vars
from noether.ir.inline import inline
from noether.lean.emit import emit_def, emit_defs
from noether.lean.theorem import build_theorem
from noether.tracing import trace
from noether.typing import coerce_spec, flatten_specs, to_jax_avals
from noether.validate import validate


def test_pytree_dict_specs_and_trace():
    shapes = {
        "W": {"rho": ("nx", "ny"), "P": ("nx", "ny")},
        "dt": (),
    }
    specs = {k: coerce_spec(v, where=k) for k, v in shapes.items()}
    flat = flatten_specs(specs)
    # JAX sorts dict keys alphabetically: P before rho.
    assert list(flat.keys()) == ["W_P", "W_rho", "dt"]
    assert flat["W_P"].shape == flat["W_rho"].shape

    avals = to_jax_avals(specs)
    assert isinstance(avals["W"], dict)
    assert avals["W"]["rho"].shape == avals["W"]["P"].shape

    def step(W, dt):
        return {
            "rho": W["rho"] - dt * (W["rho"] - jnp.roll(W["rho"], 1, axis=0)),
            "P": W["P"] - dt * (W["P"] - jnp.roll(W["P"], 1, axis=1)),
        }

    func = trace(step, specs)
    assert [p.name for p in func.params] == ["W_P", "W_rho", "dt"]
    report = validate(step, specs, sizes=(2, 4), trials=4)
    assert report.ok, report.detail


def test_nd_roll_and_sum0_and_validate():
    def multigroup(E, I):
        e_shift = jnp.roll(E, 1, axis=2)
        i_shift = jnp.roll(I, -1, axis=3)
        return jnp.sum(e_shift, axis=0) + jnp.sum(i_shift, axis=(0, 1))

    specs = {
        "E": Real["ng", "nx", "ny"],
        "I": Real["ng", "nd", "nx", "ny"],
    }
    func = trace(multigroup, specs)
    lean = emit_def(func)
    assert "Tensor.roll2" in lean
    assert "Tensor.roll3" in lean
    assert "Tensor.sum0" in lean

    report = validate(multigroup, specs, sizes=(2, 3), trials=4)
    assert report.ok, report.detail


def test_symbolic_slice_gather_1d_and_2d():
    def div1d(u, F, dt):
        return u - dt * (F[1:] - F[:-1])

    specs1 = {"u": Real["n"], "F": Real["n + 1"], "dt": Real[()]}
    func1 = trace(div1d, specs1)
    lean1 = emit_def(func1)
    assert "Tensor.slice" in lean1
    report1 = validate(div1d, specs1, sizes=(2, 5), trials=4)
    assert report1.ok, report1.detail

    def div2d(u, Fx, Fy, dt):
        return u - dt * ((Fx[1:, :] - Fx[:-1, :]) + (Fy[:, 1:] - Fy[:, :-1]))

    specs2 = {
        "u": Real["nx", "ny"],
        "Fx": Real["nx + 1", "ny"],
        "Fy": Real["nx", "ny + 1"],
        "dt": Real[()],
    }
    func2 = trace(div2d, specs2)
    lean2 = emit_def(func2)
    assert "Tensor.slice0" in lean2
    assert "Tensor.slice1" in lean2
    report2 = validate(div2d, specs2, sizes=(2, 4), trials=4)
    assert report2.ok, report2.detail


def test_while_loop_lowering_emission_and_guards():
    def adaptive(u, c, dt, t_target):
        def cond(carry):
            _, t = carry
            return t < t_target

        def body(carry):
            u_cur, t = carry
            h = jnp.minimum(dt, t_target - t)
            return u_cur - h * (c * u_cur - jnp.roll(c * u_cur, 1)), t + h

        u_out, _ = lax.while_loop(cond, body, (u, 0.0))
        return u_out

    specs = {"u": Real["n"], "c": Real[()], "dt": Real[()], "t_target": Real[()]}
    func = trace(adaptive, specs)
    assert any(isinstance(b.value, While) for b in func.body)
    lean = "\n".join(emit_defs(func))
    assert "Noether.whileLoop" in lean

    # Guard inside a while_loop body surfaces as a ∀ k : ℕ side condition.
    def div_loop(u, d):
        return lax.while_loop(
            lambda x: jnp.sum(x) > 0.0,
            lambda x: x / d,
            u,
        )

    prop = Conserves(noether.sum, of="u")
    ob = prop.obligations(div_loop, {"u": Real["n"], "d": Real[()]}, None)[0]
    thm = build_theorem(ob)
    assert thm.side_conditions
    assert "≠ 0" in thm.side_conditions[0].lean


def test_custom_root_lowering_emission_and_validate():
    def implicit_step(u, c):
        def res(x):
            return x - u + c * (x - jnp.roll(x, 1))

        x_new = lax.custom_root(res, u, lambda f, x0: x0 - 0.1 * f(x0), lambda g, y: y)
        return x_new - c * (x_new - jnp.roll(x_new, 1))

    specs = {"u": Real["n"], "c": Real[()]}
    func = trace(implicit_step, specs)
    assert any(isinstance(b.value, Root) for b in func.body)
    lean = emit_def(func)
    assert "Noether.customRoot" in lean

    report = validate(implicit_step, specs, sizes=(2, 5), trials=4)
    assert report.ok, report.detail


def test_custom_root_solver_reads_more_than_the_residual():
    def relaxed(u, c, w):
        return lax.custom_root(lambda x: x - c, u, lambda f, x0: x0 - w * f(x0), lambda g, y: y)

    specs = {"u": Real["n"], "c": Real["n"], "w": Real[()]}
    assert "w" in free_vars(inline(trace(relaxed, specs)))
    report = validate(relaxed, specs, sizes=(2, 5), trials=4)
    assert report.ok, report.detail

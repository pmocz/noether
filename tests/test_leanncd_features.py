"""Tests for LeanNCD-inspired features: axis-polymorphic ops, optics/AD, equivalence, Stage."""

from __future__ import annotations

import jax
import jax.numpy as jnp

import noether
from noether import (
    AdjointCorrect,
    Conserves,
    Equivalent,
    Real,
    RematEquivalent,
    Stage,
    strang,
    strang5,
)
from noether import numpy as nnp
from noether.lean.emit import emit_def
from noether.tracing import trace
from noether.validate import validate


def test_axis_polymorphic_broadcast_sum_and_5d_roll():
    def fn(profile, E):
        b = jnp.broadcast_to(profile[None, :, None], E.shape)
        return jnp.sum(E + b, axis=1)

    specs = {"profile": Real["nx"], "E": Real["ng", "nx", "ny"]}
    func = trace(fn, specs)
    lean = emit_def(func)
    assert "Tensor.broadcastAxis" in lean
    assert "Tensor.sumAxis" in lean

    report = validate(fn, specs, sizes=(2, 3), trials=4)
    assert report.ok, report.detail

    def roll5d(x):
        return jnp.roll(x, 1, axis=4)

    specs5 = {"x": Real["a", "b", "c", "d", "e"]}
    func5 = trace(roll5d, specs5)
    assert "Tensor.rollAxis" in emit_def(func5)
    report5 = validate(roll5d, specs5, sizes=(2,), trials=3)
    assert report5.ok, report5.detail


def test_batched_dot_general_ops():
    def bmm(A, B):
        return jnp.einsum("bij,bjk->bik", A, B)

    def bmv(A, x):
        return jnp.einsum("bij,bj->bi", A, x)

    def bdot(x, y):
        return jnp.einsum("bi,bi->b", x, y)

    for fn, specs, expected in [
        (bmm, {"A": Real["b", "m", "k"], "B": Real["b", "k", "n"]}, "Tensor.batchedMatmul"),
        (bmv, {"A": Real["b", "m", "n"], "x": Real["b", "n"]}, "Tensor.batchedMatvec"),
        (bdot, {"x": Real["b", "n"], "y": Real["b", "n"]}, "Tensor.batchedDot"),
    ]:
        func = trace(fn, specs)
        assert expected in emit_def(func)
        report = validate(fn, specs, sizes=(2, 3), trials=4)
        assert report.ok, report.detail


def test_adjoint_correct_and_remat_equivalent_obligations():
    def primal(v, rho):
        return 0.5 * rho * v**2

    @jax.custom_vjp
    def cvjp(v, rho):
        return 0.5 * rho * v**2

    cvjp.defvjp(lambda v, rho: (0.5 * rho * v**2, (v, rho)), lambda res, g: (res[1] * res[0] * g, 0.5 * res[0] ** 2 * g))

    obs = AdjointCorrect(wrt="v", against=primal).obligations(
        cvjp, {"v": Real["n"], "rho": Real["n"]}, None
    )
    assert len(obs) == 1
    assert "v_tan" in obs[0].specs and "cotan" in obs[0].specs

    def ref(u, c):
        y = u - c * (u - nnp.roll(u, 1))
        return y - c * (y - nnp.roll(y, 1))

    @jax.checkpoint
    def ckpt(u, c):
        y = u - c * (u - nnp.roll(u, 1))
        return y - c * (y - nnp.roll(y, 1))

    remat_obs = RematEquivalent(to=ref, wrt="u").obligations(
        ckpt, {"u": Real["n"], "c": Real[()]}, None
    )
    assert len(remat_obs) == 2


def test_equivalent_and_stage_strang():
    def ref(u, c):
        return u - c * (u - nnp.roll(u, 1))

    def fused(u, c):
        return (1.0 - c) * u + c * nnp.roll(u, 1)

    eq_obs = Equivalent(to=ref).obligations(fused, {"u": Real["n"], "c": Real[()]}, None)
    assert len(eq_obs) == 1

    st_a = Stage(lambda u, dt, c: u - dt * c * (u - nnp.roll(u, 1)), state="u", params=("dt", "c"))
    st_b = Stage(lambda u, dt, c: u - dt * c * (u - nnp.roll(u, -1)), state="u", params=("dt", "c"))
    s3 = strang(st_a, st_b)
    s5 = strang5(st_a, st_b, st_a)
    u = jnp.array([1.0, 2.0, 3.0, 4.0])
    assert jnp.allclose(jnp.sum(s3(u, 0.1, 0.5)), jnp.sum(u))
    assert jnp.allclose(jnp.sum(s5(u, 0.1, 0.5)), jnp.sum(u))

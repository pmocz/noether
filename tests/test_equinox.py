"""Tests for first-class JAX PyTree / Equinox Module support."""

from __future__ import annotations

import pytest

eqx = pytest.importorskip("equinox")
import jax
import jax.numpy as jnp

from noether import Conserves, Linear, Real
from noether import numpy as nnp
from noether.tracing import trace
from noether.typing import coerce_spec, flatten_specs, unflatten_dynamic
from noether.validate import validate


def test_equinox_linear_pytree_trace_and_validate():
    tmpl = eqx.nn.Linear(1, 1, use_bias=False, key=jax.random.PRNGKey(0))
    spec_layer = eqx.tree_at(lambda l: l.weight, tmpl, Real["m", "n"])
    specs = {"layer": coerce_spec(spec_layer), "x": coerce_spec("n")}

    flat = flatten_specs(specs)
    assert list(flat.keys()) == ["layer_weight", "x"]

    def apply(layer, x):
        return layer(x)

    func = trace(apply, specs)
    assert [p.name for p in func.params] == ["layer_weight", "x"]

    report = validate(apply, specs, sizes=(2, 4), trials=4)
    assert report.ok, report.detail

    obs = Linear(in_="x").obligations(apply, specs, None)
    assert len(obs) == 1


def test_equinox_module_with_static_callable_leaf():
    class CustomFlux(eqx.Module):
        alpha: jax.Array
        act: callable = jax.nn.tanh

        def __call__(self, u, dt):
            f = self.act(self.alpha * u)
            return u - dt * (f - nnp.roll(f, 1))

    spec_mod = CustomFlux(alpha=Real[()], act=jax.nn.tanh)
    specs = {"model": coerce_spec(spec_mod), "u": Real["n"], "dt": Real[()]}
    flat = flatten_specs(specs)
    # Static callable `act` is kept out of dynamic invars.
    assert list(flat.keys()) == ["model_alpha", "u", "dt"]

    rebuilt = unflatten_dynamic(specs, [0.5, jnp.ones(3), 0.1])
    assert rebuilt["model"].act is jax.nn.tanh

    def step(model, u, dt):
        return model(u, dt)

    report = validate(step, specs, sizes=(2, 5), trials=4)
    assert report.ok, report.detail

    obs = Conserves(jnp.sum, of="u").obligations(step, specs, None)
    assert len(obs) == 1

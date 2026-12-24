"""A helper lowered twice at one type signature with different bodies gets two Lean names.

A jitted helper with a static argument, or `jnp.where` with a condition broadcast along rows in one
call and along columns in another, has one Python name and one signature but two bodies. Named by
name and signature alone, both calls shared one Lean definition, the module emitted the first body,
and a false statement such as `scale(x, k=2) = scale(x, k=3)` became `x = x` and was proved."""

from functools import partial

import jax
import jax.numpy as jnp

import noether
from noether.lean.emit import emit_def

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnames="k")
def _scale(x, k):
    return x * k


@partial(jax.jit, static_argnames="axis")
def _bcast_add(A, v, axis):
    return A + (v[None, :] if axis == 0 else v[:, None])


def _helpers(fn, shapes):
    found = {}
    stack, seen = [noether.trace(fn, shapes=shapes)], set()
    while stack:
        f = stack.pop()
        if id(f) in seen:
            continue
        seen.add(id(f))
        stack.extend(f.callees())
        found.setdefault(f.name, set()).add(emit_def(f).split(":=", 1)[1])
    return found


def test_two_bodies_of_one_helper_get_two_names():
    found = _helpers(lambda x: (_scale(x, k=2.0), _scale(x, k=3.0)), {"x": "n"})
    scales = {n: b for n, b in found.items() if n.startswith("_scale")}
    assert len(scales) == 2
    assert all(len(b) == 1 for b in scales.values())


def test_rows_and_columns_broadcast_get_two_names():
    found = _helpers(lambda A, v: (_bcast_add(A, v, axis=0), _bcast_add(A, v, axis=1)),
                     {"A": ("n", "n"), "v": "n"})
    assert len([n for n in found if n.startswith("_bcast_add")]) == 2
    assert all(len(b) == 1 for b in found.values())


def test_one_body_called_twice_keeps_one_name():
    found = _helpers(lambda x: _scale(x, k=2.0) + _scale(2.0 * x, k=2.0), {"x": "n"})
    assert len([n for n in found if n.startswith("_scale")]) == 1


@jax.jit
def _scale_2(x):
    return x * 5.0


def test_suffixed_name_does_not_collide_with_a_helper_of_that_name():
    # `_scale` at its second body would be named `_scale_2`, which is already the Python name of
    # another helper; sharing it would make `_scale(x, k=3) = _scale_2(x)`, 3x = 5x, read x = x.
    for fn in (lambda x: (_scale_2(x), _scale(x, k=2.0), _scale(x, k=3.0)),
               lambda x: (_scale(x, k=2.0), _scale(x, k=3.0), _scale_2(x))):
        noether.clear_registry()
        found = _helpers(fn, {"x": "n"})
        scales = {n: b for n, b in found.items() if n.startswith("_scale")}
        assert len(scales) == 3
        assert all(len(b) == 1 for b in scales.values())

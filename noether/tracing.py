"""Turn a decorated Python function into Noether IR."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping

import jax

from .errors import SpecError
from .ir.core import Func
from .ir.from_jaxpr import lower_closed_jaxpr
from .typing import ArraySpec, SpecTree, flat_avals, flatten_specs, unflatten_dynamic


def signature_specs(fn: Callable) -> dict[str, ArraySpec]:
    """Read ``Real[...]`` annotations off a function signature."""
    sig = inspect.signature(fn)
    specs: dict[str, ArraySpec] = {}
    for pname, p in sig.parameters.items():
        ann = p.annotation
        if ann is inspect.Parameter.empty:
            raise SpecError(
                f"{fn.__name__}: parameter {pname!r} has no Noether annotation. "
                "Annotate every parameter, e.g. `u: Real['n']` for a symbolic "
                "length or `dt: Real[()]` for a scalar."
            )
        if not isinstance(ann, ArraySpec):
            raise SpecError(
                f"{fn.__name__}: parameter {pname!r} is annotated {ann!r}, which "
                "is not a Noether type. Use Real[...] / Int[...] / Bool[...]."
            )
        specs[pname] = ann
    return specs


def source_of(fn: Callable) -> str:
    """Where ``fn`` is written, as ``file:line``. A decorator such as ``jax.checkpoint`` wraps
    the function: the source is the function it wraps, not the wrapper's file in JAX."""
    try:
        fn = inspect.unwrap(fn)
    except ValueError:  # pragma: no cover - a cycle of __wrapped__
        pass
    try:
        f = inspect.getsourcefile(fn) or "<unknown>"
        _, line = inspect.getsourcelines(fn)
        return f"{f}:{line}"
    except (OSError, TypeError):  # pragma: no cover - builtins, exec'd code
        return "<unknown>"


def trace(
    fn: Callable,
    specs: Mapping[str, SpecTree] | None = None,
    *,
    name: str | None = None,
    shapes: Mapping[str, object] | None = None,
) -> Func:
    """Trace ``fn`` at its declared shapes and lower the jaxpr to Noether IR.

    The shapes come from ``specs`` (``Real[...]`` specs), from ``shapes`` in the shorthand
    ``prove`` takes (``{"u": "n", "dt": ()}``), or else from ``fn``'s annotations."""
    if specs is not None and shapes is not None:
        raise SpecError("trace: give specs or shapes, not both")
    if shapes is not None:
        from .typing import specs_from_shapes

        specs = specs_from_shapes(fn, dict(shapes))
    specs = dict(specs) if specs is not None else signature_specs(fn)
    flat = flatten_specs(specs)
    order = list(specs)

    def _call(*flat_args):
        kw = unflatten_dynamic(specs, flat_args)
        return fn(*[kw[k] for k in order])

    closed = jax.make_jaxpr(_call)(*flat_avals(specs))
    return lower_closed_jaxpr(
        closed,
        name or fn.__name__,
        param_names=list(flat),
        source=source_of(fn),
    )

"""Signature annotations: ``Real["n"]``, ``Real[128]``, ``Real[()]``.

A shape written with strings is *symbolic*: the generated theorem opens with
``∀ (n : ℕ)`` and holds at every size.  A shape written with integers proves the
property only at that size, and the report says so -- a proof at n=128 is a much
weaker statement than a proof for all n, and Noether never blurs the two.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Union

import jax
import numpy as np
from jax import export as jax_export

from .errors import SpecError
from .ir.core import BOOL, INT, REAL, Type
from .ir.shapes import DimOp, DimVar, parse_dim

#: A parameter spec: either a single tensor spec or a (possibly nested) dict of them.
SpecTree = Union["ArraySpec", dict[str, "SpecTree"]]


def is_spec_leaf(x: Any) -> bool:
    return isinstance(x, ArraySpec)


def _path_suffix(path) -> str:
    parts = []
    for entry in path:
        key = getattr(entry, "key", getattr(entry, "name", getattr(entry, "idx", str(entry))))
        parts.append(str(key))
    return "_".join(parts)


def flatten_specs(specs: Mapping[str, SpecTree]) -> dict[str, ArraySpec]:
    """Flatten a parameter spec map (which may hold dicts or any registered JAX PyTree such as
    an ``equinox.Module``) into one entry per ``ArraySpec`` leaf, in exact traversal order.
    Non-``ArraySpec`` static leaves (e.g. activation functions on an Equinox module) are kept
    out of the dynamic parameter list and re-attached by :func:`unflatten_dynamic`."""
    out: dict[str, ArraySpec] = {}
    for pname, spec in specs.items():
        if isinstance(spec, ArraySpec):
            out[pname] = spec
            continue
        leaves, _ = jax.tree_util.tree_flatten_with_path(spec, is_leaf=is_spec_leaf)
        for path, leaf in leaves:
            if not isinstance(leaf, ArraySpec):
                continue
            flat_name = f"{pname}_{_path_suffix(path)}" if path else pname
            while flat_name in out:
                flat_name += "_"
            out[flat_name] = leaf
    return out


def unflatten_dynamic(specs: Mapping[str, SpecTree], flat_vals) -> dict[str, Any]:
    """Rebuild each parameter PyTree in ``specs`` by filling its ``ArraySpec`` leaves from
    ``flat_vals`` while preserving any static non-``ArraySpec`` leaves (e.g. callables)."""
    it = iter(flat_vals)
    out: dict[str, Any] = {}
    for pname, spec in specs.items():
        if isinstance(spec, ArraySpec):
            out[pname] = next(it)
            continue
        leaves, treedef = jax.tree_util.tree_flatten(spec, is_leaf=is_spec_leaf)
        rebuilt = [next(it) if isinstance(leaf, ArraySpec) else leaf for leaf in leaves]
        out[pname] = jax.tree_util.tree_unflatten(treedef, rebuilt)
    return out


def flat_avals(specs: Mapping[str, SpecTree]) -> list[Any]:
    """Flat list of ``ShapeDtypeStruct``s corresponding to ``flatten_specs(specs)``."""
    flat = flatten_specs(specs)
    names: list[str] = []
    for spec in flat.values():
        for n in spec.symbolic_names:
            if n not in names:
                names.append(n)
    env: dict[str, Any] = {}
    if names:
        dims = jax_export.symbolic_shape(", ".join(names))
        env = dict(zip(names, dims))
    return [
        jax.ShapeDtypeStruct(
            tuple(_resolve(d, env) for d in spec.shape), _np_dtype(spec.dtype)
        )
        for spec in flat.values()
    ]


def flatten_witness(
    witness: Mapping[str, Any], specs: Mapping[str, SpecTree] | None = None
) -> dict[str, Any]:
    """Flatten any dict-valued entries in a witness map to match ``flatten_specs`` names."""
    out: dict[str, Any] = {}
    for k, v in witness.items():
        if isinstance(v, Mapping):
            leaves, _ = jax.tree_util.tree_flatten_with_path(v)
            for path, leaf in leaves:
                out[f"{k}_{_path_suffix(path)}"] = leaf
        else:
            out[k] = v
    return out


@dataclass(frozen=True)
class ArraySpec:
    """A declared parameter type."""

    dtype: str
    shape: tuple

    @property
    def symbolic_names(self) -> tuple[str, ...]:
        names: list[str] = []
        for d in self.shape:
            for v in d.vars() if not isinstance(d, int) else frozenset():
                if v not in names:
                    names.append(v)
        return tuple(names)

    def to_type(self) -> Type:
        return Type(self.dtype, self.shape)

    def __str__(self) -> str:
        return f"{self.dtype}[{','.join(str(d) for d in self.shape)}]"


class _SpecFactory:
    """``Real["n"]`` / ``Real[3, "n"]`` / ``Real[()]``."""

    def __init__(self, dtype: str, name: str):
        self.dtype = dtype
        self._name = name

    def __getitem__(self, item) -> ArraySpec:
        if item == () or item is None:
            return ArraySpec(self.dtype, ())
        dims = item if isinstance(item, tuple) else (item,)
        parsed = []
        for d in dims:
            if isinstance(d, (int, np.integer)):
                if d < 0:
                    raise SpecError(f"negative dimension {d}")
                parsed.append(int(d))
            elif isinstance(d, str):
                parsed.append(parse_dim(d))
            else:
                raise SpecError(
                    f"dimension must be an int or a symbolic name string, got {d!r}"
                )
        return ArraySpec(self.dtype, tuple(parsed))

    def __repr__(self):
        return self._name


Real = _SpecFactory(REAL, "Real")
Int = _SpecFactory(INT, "Int")
Bool = _SpecFactory(BOOL, "Bool")

_NP_DTYPE = {REAL: np.float32, INT: np.int32, BOOL: np.bool_}


def to_jax_avals(specs: Mapping[str, SpecTree]) -> dict[str, Any]:
    """Turn declared specs (plain, dict, or arbitrary JAX PyTrees such as ``equinox.Module``)
    into ``ShapeDtypeStruct``s, allocating one JAX symbolic dimension per distinct symbolic name
    so that shared names really do denote a shared size."""
    return unflatten_dynamic(specs, flat_avals(specs))


def _np_dtype(dtype: str):
    """The dtype a spec is traced at. Reals trace at float64 when JAX's x64 mode is on: a Python
    float constant in the kernel is weakly typed and takes its input's dtype, so tracing a
    float64 program at float32 would round its constants (2/3 becomes 0.6666666865348816) and
    the theorems would be about a program that never runs."""
    if dtype == REAL and jax.config.jax_enable_x64:
        return np.float64
    return _NP_DTYPE[dtype]


def _resolve(dim, env):
    if isinstance(dim, int):
        return dim
    if isinstance(dim, DimVar):
        return env[dim.name]
    # A sum or product of declared sizes, e.g. a fused layer's `3*n` features: JAX's symbolic
    # dimensions do the same arithmetic. `-` could go negative and `^` is not a JAX dimension.
    if isinstance(dim, DimOp) and dim.op in ("+", "*"):
        return dim.eval(env)
    raise SpecError(
        f"compound symbolic dimension {dim} is not allowed in a signature; "
        "declare a plain name (e.g. Real['n']) and let shapes be derived"
    )


def coerce_spec(value: Any, *, where: str = "") -> SpecTree:
    """Accept the shorthands people reach for when declaring shapes externally.

    ``"n"`` and ``("m", "n")`` and ``128`` and ``()`` all mean the obvious
    thing, and a dict ``{"rho": ("nx", "ny"), "P": ("nx", "ny")}`` declares a
    dict-valued PyTree parameter::

        nth.prove(advect, ..., shapes={"u": "n", "c": ()})
        nth.prove(step, ..., shapes={"W": {"rho": ("nx", "ny"), "P": ("nx", "ny")}, "dt": ()})
    """
    if isinstance(value, ArraySpec):
        return value
    if isinstance(value, Mapping):
        if not value:
            raise SpecError(f"empty dict shape spec{f' for {where}' if where else ''}")
        return {
            str(k): coerce_spec(v, where=f"{where}.{k}" if where else str(k))
            for k, v in value.items()
        }
    at = f" for {where}" if where else ""
    if value is None or value == ():
        return ArraySpec(REAL, ())
    if isinstance(value, (str, int, np.integer)):
        return Real[value]
    if isinstance(value, tuple):
        return Real[value]
    if isinstance(value, list):
        return Real[tuple(value)]
    # Any registered JAX PyTree (e.g. equinox.Module, NamedTuple, custom dataclass) whose
    # dynamic leaves are ArraySpecs (or shape shorthands).
    leaves, treedef = jax.tree_util.tree_flatten(value, is_leaf=is_spec_leaf)
    if not jax.tree_util.treedef_is_leaf(treedef) and any(
        isinstance(leaf, ArraySpec) for leaf in leaves
    ):
        return value
    raise SpecError(
        f"cannot read a shape{at} from {value!r}. Use a symbolic name "
        '("n"), a tuple of them (("m", "n")), an int for a fixed size, '
        "() for a scalar, a dict/PyTree of shapes, or a Real[...] spec."
    )


def specs_from_shapes(fn, shapes: dict[str, Any]) -> dict[str, SpecTree]:
    """Build the full spec map for ``fn`` from a ``shapes`` declaration.

    Every parameter must be accounted for; a missing one is an error rather
    than a guess, because silently defaulting a shape would produce a theorem
    about a different function than the caller had in mind.
    """
    import inspect

    try:
        params = [
            p.name
            for p in inspect.signature(fn).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
    except (TypeError, ValueError):
        params = list(shapes)

    unknown = [k for k in shapes if k not in params]
    if unknown:
        raise SpecError(
            f"{getattr(fn, '__name__', fn)}: shapes={{...}} mentions {unknown}, "
            f"which are not parameters (parameters: {params})"
        )
    missing = [p for p in params if p not in shapes]
    if missing:
        raise SpecError(
            f"{getattr(fn, '__name__', fn)}: no shape declared for {missing}. "
            f"Add them to shapes=, e.g. shapes={{{missing[0]!r}: 'n'}} for a "
            "symbolic vector or () for a scalar."
        )
    return {p: coerce_spec(shapes[p], where=p) for p in params}

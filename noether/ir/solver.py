"""Which solver a `lax.custom_root` runs, as a number that goes into its Lean term.

The solve is opaque in Lean, so two of them are equal there exactly when they are written the same.
The term must therefore say everything the result depends on: the arguments, the initial guess, and
the solver itself. The solver is given by a hash of its jaxpr, which depends on the program alone:
not on the kernel it is in, on what else is loaded, or on the process.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from typing import Any

import numpy as np

from ..errors import UnsupportedPrimitive

#: Parameters that say how a call is compiled or differentiated, not what it computes.
_NOT_THE_VALUE = {
    "custom_jvp_call": {"jvp_jaxpr_fun", "num_consts", "symbolic_zeros"},
    "custom_vjp_call": {"fwd_jaxpr_thunk", "bwd", "num_consts", "out_trees", "symbolic_zeros"},
}
_CALLS = {"jit", "pjit"}  # only their `jaxpr` matters: the rest is names, shardings and layouts

_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")


def solver_id(jaxpr: Any) -> str:
    """The solver's jaxpr as a Lean numeral. Different programs get different numbers."""
    h = hashlib.sha256()
    inner = getattr(jaxpr, "jaxpr", jaxpr)
    # Dimensions the arguments' types mention are named by position, so that a kernel called at
    # `m` runs the solver it was declared with at `n`: the types in the Lean term tell the sizes
    # apart. Any other dimension keeps its name, since nothing else in the term would show it.
    dims: dict[str, str] = {}
    for v in inner.invars:
        for d in v.aval.shape:
            for name in () if isinstance(d, int) else _IDENTIFIER.findall(str(d)):
                dims.setdefault(name, f"${len(dims)}")
    _jaxpr(jaxpr, h, dims)
    return f"0x{h.hexdigest()[:16]}"


def _jaxpr(closed: Any, h, dims: Mapping[str, str]) -> None:
    jaxpr = getattr(closed, "jaxpr", closed)
    consts = list(getattr(closed, "consts", None) or ())
    if len(consts) != len(jaxpr.constvars):
        raise _refused("a constant whose value JAX does not give")
    number: dict[Any, int] = {}

    def add(text: str) -> None:
        h.update(f"{len(text)}:{text}".encode())

    def aval(a) -> None:
        shape = getattr(a, "shape", None)
        if shape is None:
            add(type(a).__name__)
            return
        add(str(a.dtype))
        value(tuple(shape))

    def atom(v) -> None:
        if hasattr(v, "val"):
            add("literal")
            aval(v.aval)
            value(np.asarray(v.val))
        else:
            add(f"v{number[v]}")

    def bind(v) -> None:
        number[v] = len(number)
        aval(v.aval)

    def value(x) -> None:
        if x is None or isinstance(x, (bool, int, float, complex, str, bytes)):
            add(f"{type(x).__name__} {x!r}")
        elif isinstance(x, (np.ndarray, np.generic)) or type(x).__name__ == "ArrayImpl":
            a = np.asarray(x)
            add(f"array {a.dtype} {a.shape}")
            h.update(np.ascontiguousarray(a).tobytes())
        elif hasattr(x, "eqns") or hasattr(x, "jaxpr"):
            add("jaxpr")
            _jaxpr(x, h, dims)
        elif isinstance(x, Mapping):
            add(f"map {len(x)}")
            for k in sorted(x, key=str):
                add(str(k))
                value(x[k])
        elif isinstance(x, (tuple, list)):
            add(f"tuple {len(x)}")
            for y in x:
                value(y)
        elif type(x).__name__ == "_DimExpr":
            add("dim " + _IDENTIFIER.sub(lambda m: dims.get(m[0], m[0]), str(x)))
        else:
            # A Python function, say, which prints as an address: no text says what it computes.
            text = repr(x)
            if callable(x) and not isinstance(x, type) or " at 0x" in text:
                raise _refused(f"a {type(x).__name__}")
            add(text)

    for v in (*jaxpr.constvars, *jaxpr.invars):
        bind(v)
    for c in consts:
        value(c)
    add(f"eqns {len(jaxpr.eqns)}")
    for eqn in jaxpr.eqns:
        name, params = eqn.primitive.name, eqn.params
        add(name)
        if name in _CALLS:
            params = {"jaxpr": params["jaxpr"]}
        elif name == "call_hi_primitive":
            params = {"jaxpr": _expansion(params["_prim"])}
        skipped = _NOT_THE_VALUE.get(name, ())
        value({k: p for k, p in params.items() if k not in skipped})
        add(f"in {len(eqn.invars)}")
        for v in eqn.invars:
            atom(v)
        add(f"out {len(eqn.outvars)}")
        for v in eqn.outvars:
            bind(v)
    add(f"results {len(jaxpr.outvars)}")
    for v in jaxpr.outvars:
        atom(v)


def _expansion(prim: Any) -> Any:
    """What a high-level primitive (`jnp.frexp`, a function with a custom derivative, a nested
    `custom_root`) computes, in the operations it is made of."""
    if type(prim).__name__ == "CustomRoot":
        return prim.solve_jaxpr
    import jax

    args = [jax.ShapeDtypeStruct(a.shape, a.dtype) for a in prim.in_avals_flat]
    return jax.make_jaxpr(lambda *xs: prim.expand(*jax.tree_util.tree_unflatten(prim.in_tree, xs)))(
        *args
    )


def _refused(what: str) -> UnsupportedPrimitive:
    return UnsupportedPrimitive(
        f"custom_root whose solver contains {what}",
        hint="the theorem must say which solver runs, and this part cannot be written down. "
        "Write the solver in JAX operations.",
    )

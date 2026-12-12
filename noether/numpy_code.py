"""Prove properties of NumPy code.

Noether proves claims about a jaxpr. `from_numpy(fn)` returns a function JAX can trace: it runs
`fn` unchanged on `Array` objects that hold JAX values. NumPy's dispatch protocols
(`__array_ufunc__` and `__array_function__`) send every NumPy call that receives one to the
`jax.numpy` function of the same name. Calls that create an array from nothing, such as
`np.zeros(n)`, receive no `Array`, so while `fn` runs, its module's `np` is swapped for a shim
whose creation functions return `Array` too.

NumPy and JAX differ in a few places. Noether refuses each one rather than model it wrongly:

- Writes through a view. A basic slice (`u[1:-1]`) is a view, and writing to it writes to the
  array it came from, so `u[1:-1] += x` works. Views from `reshape`, `transpose`, `.T` and the
  like are read-only here.
- Reading a view after the array it came from was written to. NumPy shows the new values;
  a functional copy would show the old ones.
- An integer index outside a fixed-size axis. NumPy raises; JAX clamps it without a word.
- An index computed from the data. JAX clamps those too, and Noether cannot check them.
- Python control flow on array values (`if u[0] > 0`), and `np.random`.

`agree` runs the original function in NumPy and the traced version in JAX, both in float64, on
the same random inputs. `prove(..., numpy=True)` calls it before building any theorem, so a gap
between NumPy and this module turns into an error instead of a theorem about another program.
"""

from __future__ import annotations

import functools
import types
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .errors import NoetherError
from .typing import ArraySpec


class NumpyCodeError(NoetherError):
    """NumPy code does something the NumPy front end cannot model faithfully."""


#: NumPy functions whose result shares memory with their first argument.
_VIEW_FUNCTIONS = frozenset(
    {
        "atleast_1d", "atleast_2d", "atleast_3d", "broadcast_to", "diagonal", "expand_dims",
        "flip", "fliplr", "flipud", "imag", "moveaxis", "ravel", "real", "reshape", "rot90",
        "squeeze", "swapaxes", "transpose", "split", "array_split", "hsplit", "vsplit", "dsplit",
    }
)

#: `ufunc.reduce` and `ufunc.accumulate` as `jax.numpy` functions.
_REDUCE = {"add": "sum", "multiply": "prod", "maximum": "max", "minimum": "min",
           "logical_and": "all", "logical_or": "any"}
_ACCUMULATE = {"add": "cumsum", "multiply": "cumprod"}

#: Shim functions that create arrays without receiving one. `empty` gives zeros: reading
#: uninitialised memory is undefined in NumPy, so any value is a faithful model of it.
_CREATE = {
    "zeros": "zeros", "ones": "ones", "empty": "zeros", "full": "full",
    "zeros_like": "zeros_like", "ones_like": "ones_like", "empty_like": "zeros_like",
    "full_like": "full_like", "array": "array", "asarray": "asarray",
    "asanyarray": "asarray", "copy": "array", "arange": "arange", "linspace": "linspace",
    "eye": "eye", "identity": "identity",
}


def _is_traced(x: Any) -> bool:
    return isinstance(x, jax.core.Tracer)


class Array:
    """A NumPy array whose value is a JAX array, possibly a tracer."""

    __array_priority__ = 1000

    def __init__(self, value, *, parent: Array | None = None, key: Any = None,
                 writable: bool = True):
        self._value = value
        self._version = 0
        self._consumed = False
        # A view keeps the array it came from (`_parent`, with the index `_key` for a basic
        # slice), the root that owns the memory, and the root's version when it was last read.
        self._parent = parent
        self._key = key
        self._writable = writable
        self._root = None if parent is None else (parent._root or parent)
        self._stamp = None if self._root is None else self._root._version

    # -- value access ---------------------------------------------------------------------

    def _read(self):
        if self._consumed:
            raise NumpyCodeError(
                "an array is read after a proved NumPy kernel wrote to it in place. Noether "
                "sees that kernel only through its theorems, so it cannot know the new values. "
                "Use what the kernel returns instead."
            )
        if self._root is not None and self._root._version != self._stamp:
            raise NumpyCodeError(
                "a view is read after the array it came from was written to. NumPy would show "
                "the new values; Noether keeps views as copies and cannot. Take the view again "
                "after the write, or `.copy()` it before."
            )
        return self._value

    def _write(self, value) -> None:
        if self._parent is None:
            self._value = value
            self._version += 1
            return
        if not self._writable:
            raise NumpyCodeError(
                "a write through a view from reshape, transpose or the like. NumPy would change "
                "the original array; Noether models only writes through basic slices. "
                "`.copy()` the view first, or write to the original array."
            )
        self._parent._set(self._key, value)
        self._value = value
        self._stamp = self._root._version

    def _set(self, key, value) -> None:
        x = self._read()
        spliced = _splice(x, key, value)
        self._write(spliced if spliced is not None else x.at[key].set(value))

    # -- array attributes -----------------------------------------------------------------

    shape = property(lambda self: self._read().shape)
    ndim = property(lambda self: self._read().ndim)
    size = property(lambda self: self._read().size)
    dtype = property(lambda self: self._read().dtype)
    T = property(lambda self: np.transpose(self))
    real = property(lambda self: np.real(self))
    imag = property(lambda self: np.imag(self))

    def __len__(self) -> int:
        return self.shape[0]

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def __repr__(self) -> str:
        return f"noether.numpy_code.Array({self._value!r})"

    # -- conversions ----------------------------------------------------------------------

    def _concrete(self, what: str):
        value = self._read()
        if _is_traced(value):
            raise NumpyCodeError(
                f"{what} of an array value: Python control flow on data (`if`, `while`, "
                "`float(...)`, a builtin `max`/`min`) cannot be traced. Use `np.where`, "
                "`np.maximum` and the like instead."
            )
        return value

    def __bool__(self) -> bool:
        return bool(self._concrete("truth value"))

    def __float__(self) -> float:
        return float(self._concrete("float()"))

    def __int__(self) -> int:
        return int(self._concrete("int()"))

    def __index__(self) -> int:
        return int(self._concrete("an index"))

    def item(self):
        return self._concrete("item()").item()

    def __array__(self, dtype=None, copy=None):
        value = self._read()
        if _is_traced(value):
            raise NumpyCodeError(
                "NumPy converted a traced array into a plain ndarray. This happens when code "
                "calls a NumPy function that does not dispatch (for example `np.array([...])` "
                "built in a helper from another module, or writes an array into a plain "
                "ndarray). Create the arrays in the kernel's own module."
            )
        return np.asarray(value, dtype=dtype)

    # -- indexing -------------------------------------------------------------------------

    def __getitem__(self, key):
        key = _index(self, key)
        value = self._read()[key]
        if not _basic(key) or value.ndim == 0:
            return Array(value)  # advanced indexing and scalars copy in NumPy
        return Array(value, parent=self, key=key)

    def __setitem__(self, key, value) -> None:
        self._set(_index(self, key), _unwrap(value))

    # -- NumPy dispatch -------------------------------------------------------------------

    def __array_ufunc__(self, ufunc, method, *inputs, out=None, **kwargs):
        name = ufunc.__name__
        if method == "__call__":
            fn = getattr(jnp, name, None)
        elif method == "reduce":
            fn = getattr(jnp, _REDUCE.get(name, ""), None)
        elif method == "accumulate":
            fn = getattr(jnp, _ACCUMULATE.get(name, ""), None)
        else:
            fn = None
        if fn is None:
            raise NumpyCodeError(f"np.{name}.{method} has no jax.numpy equivalent here")
        unknown = set(kwargs) - {"axis", "dtype", "keepdims"}
        if unknown:
            raise NumpyCodeError(f"np.{name} with {sorted(unknown)} is not supported")
        result = fn(*_unwrap(inputs), **kwargs)
        return _to_out(result, out) if out is not None else _wrap(result)

    def __array_function__(self, func, types_, args, kwargs):
        name = func.__name__
        if name in ("asarray", "asanyarray") and len(args) == 1 and not kwargs:
            return args[0] if isinstance(args[0], Array) else _wrap(jnp.asarray(_unwrap(args[0])))
        fn = _jax_function(func)
        kwargs = dict(kwargs)
        out = kwargs.pop("out", None)
        result = fn(*_unwrap(args), **_unwrap(kwargs))
        if out is not None:
            return _to_out(result, out)
        if name in _VIEW_FUNCTIONS:
            base = next(a for a in args if isinstance(a, Array))
            return _wrap(result, view_of=base)
        return _wrap(result)

    # -- methods that are NumPy functions -------------------------------------------------

    def copy(self):
        return Array(self._read())

    def reshape(self, *shape, **kwargs):
        return np.reshape(self, shape[0] if len(shape) == 1 else shape, **kwargs)

    def transpose(self, *axes):
        return np.transpose(self, axes or None)

    def astype(self, dtype, copy=True):
        return Array(self._read().astype(dtype))

    def flatten(self):
        return Array(self._read().reshape(-1))

    def fill(self, value) -> None:
        self._write(jnp.full_like(self._read(), _unwrap(value)))

    def ravel(self):
        return np.ravel(self)

    def squeeze(self, axis=None):
        return np.squeeze(self, axis)

    def swapaxes(self, a, b):
        return np.swapaxes(self, a, b)


def _method(name):
    def method(self, *args, **kwargs):
        return getattr(np, name)(self, *args, **kwargs)

    method.__name__ = name
    return method


for _name in ("sum", "mean", "max", "min", "prod", "std", "var", "any", "all", "cumsum",
              "cumprod", "clip", "round", "dot", "conj", "argmax", "argmin", "diagonal"):
    setattr(Array, _name, _method(_name))


def _operator(fn, *, reflected=False, inplace=False):
    def op(self, other):
        if inplace:
            self._write(fn(self._read(), _unwrap(other)).astype(self._read().dtype))
            return self
        a, b = self._read(), _unwrap(other)
        return Array(fn(b, a) if reflected else fn(a, b))

    return op


for _name, _fn in {
    "add": jnp.add, "sub": jnp.subtract, "mul": jnp.multiply, "truediv": jnp.true_divide,
    "floordiv": jnp.floor_divide, "mod": jnp.mod, "pow": jnp.power, "matmul": jnp.matmul,
    "and": jnp.bitwise_and, "or": jnp.bitwise_or, "xor": jnp.bitwise_xor,
}.items():
    setattr(Array, f"__{_name}__", _operator(_fn))
    setattr(Array, f"__r{_name}__", _operator(_fn, reflected=True))
    setattr(Array, f"__i{_name}__", _operator(_fn, inplace=True))

for _name, _fn in {"lt": jnp.less, "le": jnp.less_equal, "gt": jnp.greater,
                   "ge": jnp.greater_equal, "eq": jnp.equal, "ne": jnp.not_equal}.items():
    setattr(Array, f"__{_name}__", _operator(_fn))

Array.__neg__ = lambda self: Array(-self._read())
Array.__pos__ = lambda self: Array(+self._read())
Array.__abs__ = lambda self: Array(jnp.abs(self._read()))
Array.__invert__ = lambda self: Array(jnp.invert(self._read()))
Array.__hash__ = None


# -- helpers ------------------------------------------------------------------------------


def _wrap(x, *, view_of: Array | None = None):
    if isinstance(x, jax.Array):
        if view_of is None:
            return Array(x)
        return Array(x, parent=view_of, writable=False)
    if isinstance(x, (list, tuple)):
        return type(x)(_wrap(v, view_of=view_of) for v in x)
    return x


def _unwrap(x):
    if isinstance(x, Array):
        return x._read()
    if isinstance(x, (list, tuple)):
        return type(x)(_unwrap(v) for v in x)
    if isinstance(x, dict):
        return {k: _unwrap(v) for k, v in x.items()}
    return x


def _to_out(result, out):
    outs = out if isinstance(out, tuple) else (out,)
    results = result if isinstance(result, tuple) else (result,)
    for o, r in zip(outs, results, strict=True):
        if not isinstance(o, Array):
            raise NumpyCodeError("`out=` must be an array the kernel created or received")
        o._write(jnp.broadcast_to(r, o.shape).astype(o.dtype))
    return out


def _jax_function(func) -> Callable:
    name = func.__name__
    for np_mod, jnp_mod in ((np, jnp), (np.linalg, jnp.linalg), (np.fft, jnp.fft)):
        if getattr(np_mod, name, None) is func and hasattr(jnp_mod, name):
            return getattr(jnp_mod, name)
    raise NumpyCodeError(f"np.{name} has no jax.numpy equivalent here")


def _basic(key) -> bool:
    """Whether NumPy indexing with `key` returns a view."""
    parts = key if isinstance(key, tuple) else (key,)
    return all(p is None or p is Ellipsis or isinstance(p, (int, slice)) for p in parts)


def _index(arr: Array, key):
    """`key` with arrays unwrapped, after checking what JAX would get wrong."""
    parts = list(key) if isinstance(key, tuple) else [key]
    shape = arr.shape
    explicit = sum(1 for p in parts if p is not None and p is not Ellipsis)
    axis = 0
    out = []
    for p in parts:
        if p is Ellipsis:
            axis += len(shape) - explicit
            out.append(p)
            continue
        if p is None:
            out.append(p)
            continue
        dim = shape[axis] if axis < len(shape) else None
        if isinstance(p, (bool, np.bool_)):
            raise NumpyCodeError("a Python bool used as an index is not supported")
        if isinstance(p, (int, np.integer)):
            if isinstance(dim, int) and not -dim <= int(p) < dim:
                raise NumpyCodeError(
                    f"index {int(p)} is out of bounds for axis {axis} with size {dim}. NumPy "
                    "raises here; JAX would clamp it and give an answer."
                )
            out.append(int(p))
        elif isinstance(p, slice):
            out.append(slice(*(_static(v) for v in (p.start, p.stop, p.step))))
        else:
            out.append(_index_array(p, dim, axis))
        axis += 1
    return tuple(out) if isinstance(key, tuple) else out[0]


def _splice(x, key, value):
    """`x` with `x[key] = value` built from slices and a concatenate, or None.

    `.at[key].set` lowers to `scatter`, which Noether does not model; for a vector written at
    one index or a unit-stride slice, slices and a concatenate say the same thing in
    primitives Noether proves things about.
    """
    if x.ndim != 1 or isinstance(key, tuple) and len(key) != 1:
        return None
    key = key[0] if isinstance(key, tuple) else key
    n = x.shape[0]
    if isinstance(key, int):
        start = key + n if key < 0 else key
        stop = start + 1
    elif isinstance(key, slice) and key.step in (None, 1):
        if isinstance(n, int):
            start, stop, _ = key.indices(n)
            stop = max(start, stop)
        else:
            if any(v is not None and not isinstance(v, int) for v in (key.start, key.stop)):
                return None
            start = 0 if key.start is None else key.start + n if key.start < 0 else key.start
            stop = n if key.stop is None else key.stop + n if key.stop < 0 else key.stop
    else:
        return None
    middle = jnp.broadcast_to(jnp.asarray(value, dtype=x.dtype), (stop - start,))
    pieces = [x[:start], middle, x[stop:]]
    return jnp.concatenate([p for p in pieces if not _empty(p)])


def _empty(p) -> bool:
    try:
        return p.shape[0] == 0
    except Exception:  # noqa: BLE001 - a symbolic length that may be zero is kept
        return False


def _static(v):
    if isinstance(v, Array):
        return v.__index__()
    return v


def _index_array(p, dim, axis):
    value = _unwrap(p)
    if _is_traced(value):
        raise NumpyCodeError(
            "an index array computed from the kernel's inputs. JAX clamps out-of-range "
            "entries where NumPy raises, and Noether cannot check them."
        )
    value = np.asarray(value)
    in_range = not (value.dtype.kind in "iu" and isinstance(dim, int) and value.size) or (
        -dim <= value.min() and value.max() < dim
    )
    if not in_range:
        raise NumpyCodeError(
            f"an index array reaches outside axis {axis} with size {dim}. NumPy raises "
            "here; JAX would clamp it."
        )
    return value


# -- the np shim --------------------------------------------------------------------------


def _create(jax_name: str):
    fn = getattr(jnp, jax_name)

    @functools.wraps(fn)
    def create(*args, **kwargs):
        if jax_name == "asarray" and len(args) == 1 and isinstance(args[0], Array):
            return args[0]
        return _wrap(fn(*_unwrap(args), **_unwrap(kwargs)))

    return create


class _Shim(types.ModuleType):
    """`numpy` as seen by a kernel while it is traced."""

    def __init__(self):
        super().__init__("numpy")
        for name, jax_name in _CREATE.items():
            setattr(self, name, _create(jax_name))

    def __getattr__(self, name):
        if name == "random":
            raise NumpyCodeError(
                "np.random inside a kernel: a proof needs a deterministic function. Pass the "
                "random numbers in as an argument."
            )
        return getattr(np, name)


_SHIM = _Shim()


def _patch(globals_: dict) -> list[tuple[str, Any]]:
    """Point the kernel module's `numpy` names at the shim; returns what to restore."""
    saved = []
    for name, value in list(globals_.items()):
        if value is np:
            replacement = _SHIM
        elif callable(value) and getattr(np, getattr(value, "__name__", ""), None) is value \
                and value.__name__ in _CREATE:
            replacement = getattr(_SHIM, value.__name__)
        else:
            continue
        saved.append((name, value))
        globals_[name] = replacement
    return saved


def from_numpy(fn: Callable) -> Callable:
    """`fn`, written with NumPy, as a function JAX can trace."""

    @functools.wraps(fn)
    def traced(*args, **kwargs):
        globals_ = getattr(fn, "__globals__", {})
        saved = _patch(globals_)
        try:
            args = tuple(jnp.asarray(a) if isinstance(a, np.ndarray) else a for a in args)
            wrapped = _wrap(args)
            result = fn(*wrapped, **{k: _wrap(v) for k, v in kwargs.items()})
            traced.__noether_writes__ = frozenset(
                i for i, a in enumerate(wrapped) if isinstance(a, Array) and a._version
            )
        finally:
            for name, value in saved:
                globals_[name] = value
        if result is None:
            raise NumpyCodeError(
                f"{fn.__name__} returns None. Noether proves claims about return values; "
                "return the arrays it updates."
            )
        return jax.tree_util.tree_map(jnp.asarray, _unwrap(result))

    traced.__noether_numpy__ = fn  # type: ignore[attr-defined]
    traced.__noether_writes__ = frozenset()  # type: ignore[attr-defined]
    return traced


def call_kernel(jitted: Callable, traced: Callable, args, kwargs):
    """Call a proved NumPy kernel from NumPy code that Noether is tracing.

    The call stays a call, so the caller's proofs use the kernel's theorems. An argument the
    kernel writes to in place cannot be read afterwards: its new value is not visible through
    the call.
    """
    result = jitted(*_unwrap(args), **_unwrap(kwargs))
    for i in traced.__noether_writes__:
        if i < len(args) and isinstance(args[i], Array):
            args[i]._version += 1
            args[i]._consumed = True
    return _wrap(result)


# -- differential check -------------------------------------------------------------------


def agree(
    fn: Callable,
    specs: Mapping[str, ArraySpec],
    *,
    sizes: Sequence[int] = (3, 4, 7),
    trials: int = 4,
    seed: int = 0,
    rtol: float = 1e-9,
) -> int:
    """Run `fn` in NumPy and through `from_numpy` on the same float64 inputs.

    Half the trials draw from a normal distribution and half from [0.5, 1.5], since physics
    kernels often divide by a density. Raises `NumpyCodeError` on any disagreement, including
    one side raising where the other does not, and returns the number of trials compared.
    """
    traced = from_numpy(fn)
    rng = np.random.default_rng(seed)
    dims = sorted({v for s in specs.values() for v in s.symbolic_names})
    compared = 0
    both = None
    for size in sizes if dims else sizes[:1]:
        env = {d: size for d in dims}
        for trial in range(trials):
            args = [_sample(s, env, rng, positive=trial % 2 == 1) for s in specs.values()]
            want, want_exc = _run(lambda args=args: fn(*[np.array(a, copy=True) for a in args]))
            with jax.enable_x64(True):
                got, got_exc = _run(lambda args=args: traced(*[jnp.asarray(a) for a in args]))
            where = f"{fn.__name__} at size {size}" if dims else fn.__name__
            if want_exc is not None and got_exc is not None:
                if isinstance(got_exc, NumpyCodeError):
                    raise got_exc
                both = (want_exc, got_exc)
                continue
            if want_exc is not None:
                raise NumpyCodeError(
                    f"{where}: NumPy raises {type(want_exc).__name__}: {want_exc}, but the "
                    "traced version returns a value, so a proof would cover inputs the code "
                    "rejects."
                )
            if got_exc is not None:
                if isinstance(got_exc, NumpyCodeError):
                    raise got_exc
                raise NumpyCodeError(
                    f"{where}: NumPy runs, but the traced version raises "
                    f"{type(got_exc).__name__}: {got_exc}"
                ) from got_exc
            _compare(where, want, got, rtol)
            compared += 1
    if not compared:
        raise NumpyCodeError(
            f"{fn.__name__} raised on every sampled input, in NumPy "
            f"({type(both[0]).__name__}: {both[0]}) and traced ({both[1]})"
        )
    return compared


def _run(thunk):
    try:
        with np.errstate(all="ignore"):
            return thunk(), None
    except Exception as exc:  # noqa: BLE001 - compared, not swallowed
        return None, exc


def _compare(where, want, got, rtol) -> None:
    want_leaves = jax.tree_util.tree_leaves(_as_tree(want))
    got_leaves = jax.tree_util.tree_leaves(_as_tree(got))
    if len(want_leaves) != len(got_leaves):
        raise NumpyCodeError(f"{where}: NumPy returns {len(want_leaves)} arrays, the traced "
                             f"version {len(got_leaves)}")
    for i, (w, g) in enumerate(zip(want_leaves, got_leaves)):
        w, g = np.asarray(w, dtype=np.float64), np.asarray(g, dtype=np.float64)
        if w.shape != g.shape:
            raise NumpyCodeError(f"{where}: output {i} has shape {w.shape} in NumPy and "
                                 f"{g.shape} traced")
        finite = np.isfinite(w)
        if not np.array_equal(finite, np.isfinite(g)):
            raise NumpyCodeError(f"{where}: output {i} is finite in different places")
        scale = max(1.0, float(np.max(np.abs(w[finite]), initial=0.0)))
        err = float(np.max(np.abs(w[finite] - g[finite]), initial=0.0)) / scale
        if err > rtol:
            raise NumpyCodeError(
                f"{where}: output {i} differs between NumPy and the traced version by {err:.3g} "
                "(relative). The traced program is not the NumPy program; please report it."
            )


def _as_tree(x):
    if isinstance(x, (list, tuple)):
        return [_as_tree(v) for v in x]
    if isinstance(x, dict):
        return {k: _as_tree(v) for k, v in x.items()}
    return np.asarray(x)


def _sample(spec: ArraySpec, env: Mapping[str, int], rng, *, positive: bool) -> np.ndarray:
    shape = tuple(d if isinstance(d, int) else d.eval(env) for d in spec.shape)
    if spec.dtype == "real":
        return rng.uniform(0.5, 1.5, size=shape) if positive else rng.normal(size=shape)
    if spec.dtype == "int":
        return rng.integers(0, 4, size=shape)
    return rng.integers(0, 2, size=shape).astype(bool)

"""The decorators.

``@prove`` attaches properties to a kernel; the kernel itself stays an ordinary
JAX function that runs, jits and differentiates exactly as before.  Nothing is
checked at import time -- checking happens in ``noether check`` or under pytest,
because tracing and proving are far too slow to do on every import.
"""

from __future__ import annotations

import copy
import functools

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import jax

from .errors import UnsupportedShape, SpecError
from .ir.from_jaxpr import one_module
from .numpy_code import agree, call_kernel, from_numpy
from .spec.properties import Custom, Property
from .spec.trace import Obligation, is_tracing, kernel_call, tracing
from .tracing import signature_specs, source_of
from .typing import ArraySpec, specs_from_shapes


@dataclass
class KernelSpec:
    """A decorated function together with the properties claimed about it."""

    fn: Callable
    properties: tuple[Property, ...]
    specs: Mapping[str, ArraySpec]
    source: str | None
    admitted: frozenset[str] = frozenset()
    #: Theorem or property names that must fail; see `prove`'s `expect_fail`.
    expected_failures: frozenset[str] = frozenset()
    #: Inputs the user says satisfy the hypotheses, tried before the sampled ones.
    witnesses: tuple[Mapping[str, Any], ...] = ()
    #: `jax_enable_x64` where the kernel was defined. It is global, so a file that turns it on
    #: would otherwise change how every kernel checked after it is traced (float32 constants
    #: become float64 ones, and the statements, and their hashes, change with them).
    x64: bool = False
    #: The NumPy original when `fn` came from `from_numpy`; checked against `fn` before use.
    numpy_fn: Callable | None = None
    _numpy_agrees: bool = False

    @property
    def name(self) -> str:
        return self.fn.__name__

    def build_obligations(self) -> list[Obligation]:
        if self.numpy_fn is not None and not self._numpy_agrees:
            agree(self.numpy_fn, self.specs)
            self._numpy_agrees = True
        out: list[Obligation] = []
        with jax.enable_x64(self.x64), tracing(), one_module():
            for prop in self.properties:
                try:
                    out.extend(prop.obligations(self.fn, self.specs, self.source))
                except Exception as exc:  # noqa: BLE001 - re-raised unless it is JAX's own
                    raise _tracing_error(exc, self.name) from exc
        return _distinctly_named(out)


def _distinctly_named(obligations: Sequence[Obligation]) -> list[Obligation]:
    """The obligations, with a number added to a name an earlier one has.

    A property names its theorem after its kind and argument, so two `Invariant`s in `X` ask for
    one name. Results, cached outcomes, hand proofs and `expect_fail` all go by the name: sharing
    it would let one claim pass on the other's proof. The first keeps the plain name, and no
    number gives a name that another property asked for."""
    asked = {o.name for o in obligations}
    used: set[str] = set()
    out: list[Obligation] = []
    for o in obligations:
        name, n = o.name, 1
        while name in used or (n > 1 and name in asked):
            n += 1
            name = f"{o.name}_{n}"
        used.add(name)
        out.append(o if name == o.name else replace(o, name=name))
    return out


def _tracing_error(exc: Exception, kernel: str) -> Exception:
    """JAX's own refusal to trace at a symbolic size, as a Noether error naming the kernel, so a
    check reports it on that kernel's line instead of stopping. Anything else is unchanged."""
    if type(exc).__name__ != "InconclusiveDimensionOperation":
        return exc
    first = str(exc).strip().splitlines()[0]
    return UnsupportedShape(
        f"JAX could not trace {kernel} at a symbolic size: {first}\n"
        "  hint: some jax.numpy functions decide on the size while tracing. jnp.pad with "
        "mode='wrap' is one: noether.numpy.pad(u, 1, mode='wrap') pads periodically at any "
        "size. Otherwise, declare fixed sizes for this kernel."
    )


#: Every kernel decorated in this process, in decoration order.
_REGISTRY: list[KernelSpec] = []


def registry() -> list[KernelSpec]:
    return list(_REGISTRY)


def clear_registry() -> None:
    _REGISTRY.clear()


def prove(
    *args: Property | Callable,
    shapes: Mapping[str, Any] | None = None,
    assume: Sequence[Callable] = (),
    admit: Sequence[str] = (),
    expect_fail: Sequence[str] = (),
    witness: Mapping[str, Any] | Sequence[Mapping[str, Any]] = (),
    numpy: bool = False,
    **kwargs,
) -> Callable:
    """Attach proof obligations to a JAX kernel.

    Two call forms.  As a decorator, when you own the function::

        @nth.prove(nth.Conserves(nth.sum, of="u"))
        def fv_step(u: Real["n"], lam: Real[()]) -> Real["n"]:
            ...

    Or applied to a function that already exists, leaving it untouched::

        def fv_step(u, lam):           # ordinary JAX, no Noether types
            ...

        nth.prove(fv_step, nth.Conserves(nth.sum, of="u"),
                  shapes={"u": "n", "lam": ()})

    The second form is the point: pointing Noether at a codebase should not
    require editing the code being verified.

    ``shapes`` declares each parameter's shape -- a symbolic name like ``"n"``
    proves the property for every size, an integer proves it only at that size
    (and the report says which).  Without ``shapes``, the shapes are read from
    ``Real[...]`` annotations.

    ``assume`` declares hypotheses every obligation may use, written against
    the kernel's parameters::

        @nth.prove(nth.Preserves("nonneg"), assume=[lambda k: nth.ge(k, 0.0)])

    They are recorded in the trust ledger: a theorem that silently depends on
    an unnoticed hypothesis is the classic way to fool yourself.

    ``witness`` gives an input that satisfies the hypotheses, as a map from parameter (or
    dimension) name to value, or a list of such maps. Every theorem with hypotheses is searched
    for such an input, since contradictory hypotheses make a theorem vacuous; supply one when
    the search cannot find it, e.g. ``witness={"u": 1.0, "n": 3}``.

    ``admit`` names theorems to accept without proof.  They are recorded in the
    trust ledger permanently; this is an escape hatch, not a shortcut.

    ``expect_fail`` names obligations that must *not* prove, by theorem name
    (``quartic_fields_energy_equation``) or property name as the report prints it
    (``conserves sum(u)``). A deliberately broken kernel keeps the checker honest:
    it passes the run by failing, and fails the run if it ever proves. The outcome
    is cached like a pass, so a known failure costs Lean nothing on the next run.

    ``numpy=True`` says the kernel is written with NumPy rather than ``jax.numpy``. Noether
    traces it through :func:`noether.numpy_code.from_numpy`, after checking on random inputs
    that the traced version computes what NumPy computes. Calls outside Noether still run
    NumPy.
    """
    subject: Callable | None = None
    if args and not isinstance(args[0], Property) and callable(args[0]):
        subject, args = args[0], args[1:]
    properties = args

    if not properties:
        raise SpecError(
            "prove() needs at least one property, e.g. "
            "prove(Conserves(nth.sum, of='u'))"
        )
    for p in properties:
        if not isinstance(p, Property):
            raise SpecError(
                f"prove() takes Property objects, got {type(p).__name__}. "
                "Did you mean Conserves(...) rather than Conserves?"
            )
    if kwargs:
        raise SpecError(f"unexpected prove() arguments: {sorted(kwargs)}")

    def deco(fn: Callable) -> Callable:
        specs = (
            specs_from_shapes(fn, dict(shapes))
            if shapes is not None
            else signature_specs(fn)
        )
        # A copy per kernel: one property object may serve several kernels, each with its own
        # assumptions.
        owned = tuple(copy.copy(p) for p in properties)
        for p in owned:
            p.assume = tuple(assume)
        spec = KernelSpec(
            fn=fn,
            properties=owned,
            specs=specs,
            source=source_of(fn),
            admitted=frozenset(admit),
            expected_failures=frozenset(expect_fail),
            witnesses=(witness,) if isinstance(witness, Mapping) else tuple(witness),
            x64=bool(jax.config.jax_enable_x64),
        )
        if numpy:
            spec.fn, spec.numpy_fn = from_numpy(fn), fn
        _REGISTRY.append(spec)
        try:
            fn.__noether__ = spec  # type: ignore[attr-defined]
        except (AttributeError, TypeError):
            pass  # frozen PyTrees / Equinox modules returned by eqx.filter_checkpoint
        traced = kernel_call(spec.fn)

        # Outside Noether this is `fn`. While Noether traces another kernel that calls it, the
        # call stays a call, so that kernel's proofs can use this one's proved theorems.
        @functools.wraps(fn)
        def kernel(*a, **kw):
            if not is_tracing():
                return fn(*a, **kw)
            if spec.numpy_fn is not None:
                return call_kernel(traced, spec.fn, a, kw)
            return traced(*a, **kw)

        kernel.__noether__ = spec  # type: ignore[attr-defined]
        return kernel

    # `prove(fn, ...)` registers immediately and hands back the wrapped function; `fn` itself
    # is left alone. Calls through the name it is bound to stay calls when another kernel is
    # traced, as for the decorator form.
    return deco(subject) if subject is not None else deco


def theorem(
    kernel: Callable,
    name: str | None = None,
    *,
    shapes: Mapping[str, Any] | None = None,
    extra_args: Mapping[str, ArraySpec] | None = None,
) -> Callable:
    """Claim an explicit theorem about ``kernel``, checked with its other properties.

    The decorated function receives the kernel plus every declared argument and
    returns a proposition (optionally ``(hypotheses, conclusion)``)::

        @nth.theorem(fv_step, "flux_bounded")
        def _(fv_step, u, lam):
            out = fv_step(u, lam)
            return nth.forall_idx(out, lambda i: nth.le(nth.at(out, i), jnp.max(u)))

    On a kernel already under ``@prove`` the theorem joins that kernel's properties, and takes
    its shapes and assumptions. Any other function is registered here, with ``shapes`` or its
    ``Real[...]`` annotations, as :func:`prove` would. ``name`` defaults to the decorated
    function's own. It is short for ``Custom`` inside :func:`prove`.
    """
    if not callable(kernel):
        raise SpecError(
            "theorem() takes the kernel it is about first: "
            f"@theorem(kernel, name), not @theorem({kernel!r})"
        )

    def deco(build: Callable) -> Callable:
        title = name or build.__name__
        if not title.strip("_"):
            raise SpecError('theorem() needs a name: @theorem(kernel, "flux_bounded")')
        prop = Custom(build=build, name=title, extra_args=extra_args)
        spec: KernelSpec | None = getattr(kernel, "__noether__", None)
        if spec is None:
            prove(kernel, prop, shapes=shapes)
            return build
        if shapes is not None:
            raise SpecError(
                f"theorem {title!r}: {spec.name} already has its shapes; drop shapes="
            )
        if any(isinstance(p, Custom) and p.name == title for p in spec.properties):
            raise SpecError(f"{spec.name} already has a theorem named {title!r}")
        # `prove` gives every property of a kernel the same assumptions.
        prop.assume = spec.properties[0].assume
        spec.properties = (*spec.properties, prop)
        return build

    return deco


def properties_of(fn: Callable) -> tuple[Property, ...]:
    spec = getattr(fn, "__noether__", None)
    return spec.properties if spec is not None else ()

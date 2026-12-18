"""The property library.

Each property is a small combinator that expands into a proof obligation.  The
library is therefore just a lookup table, and a user-defined property is an
object with the same two methods -- no privileged status for the built-ins.

Naming note: the properties are organised the way Noether's theorem organises
mechanics.  `Equivariant` states a symmetry; `Conserves` states the invariant
that symmetry implies.  For a periodic finite-volume scheme they are two views
of the same fact, and both are proved by the same lemma (`Tensor.sum_roll`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import jax
import jax.numpy as jnp

from ..errors import SpecError
from ..typing import ArraySpec, Real, SpecTree
from . import prop as P
from .trace import Obligation, build_obligation, opaque


def shift(k: int = 1) -> Callable[[Any], Any]:
    """The cyclic-shift symmetry ``g(x) = roll(x, k)``.

    Use with ``Equivariant(under=shift(1))``.  A symmetry must be a function of
    one argument, so the shift amount is baked in here rather than passed at the
    call site.
    """
    from ..numpy import roll as _roll

    def g(x):
        return _roll(x, k)

    g.__name__ = f"shift{k:+d}"
    return g


def reverse() -> Callable[[Any], Any]:
    """The reflection symmetry ``g(x) = x[::-1]``."""

    def g(x):
        return jnp.flip(x, axis=0)

    g.__name__ = "reverse"
    return g


class Property:
    """Base class.  Subclasses expand a kernel into one or more obligations."""

    #: short name used in reports and generated theorem names
    key: str = "property"

    #: predicates the user declared via ``@prove(..., assume=[...])``.  They
    #: become hypotheses on every theorem this property generates, and are
    #: listed in the trust ledger -- an assumption you forgot you made is the
    #: quickest way to be fooled by a green checkmark.
    assume: tuple = ()

    def describe(self) -> str:
        return self.key

    def obligations(
        self, fn: Callable, specs: Mapping[str, ArraySpec], source: str | None
    ) -> list[Obligation]:
        raise NotImplementedError

    # -- helpers ---------------------------------------------------------

    def _apply(
        self, fn, specs: Mapping[str, ArraySpec], kw: Mapping[str, Any], **overrides
    ) -> Any:
        """Call the kernel through a ``jit`` boundary, positionally.

        Positional order matters: it is what makes the generated Lean ``def``
        carry the user's parameter order rather than whatever order JAX happens
        to flatten keyword arguments into.
        """
        args = [overrides.get(k, kw[k]) for k in specs]
        return opaque(fn)(*args)

    def _obligation(
        self, name, build, specs, source, description=None, aliases=None, **kwargs
    ) -> Obligation:
        """Build an obligation, prefixing the user's declared assumptions.

        ``aliases`` maps a kernel parameter the obligation does not quantify over to the one
        that stands in for it, so an assumption about the first is stated about the second.
        """
        assumptions = self.assume
        aliases = dict(aliases or {})

        def with_assumptions(**kw):
            hyps, concl = build(**kw)
            seen = {**kw, **{a: kw[b] for a, b in aliases.items()}}
            extra = [_eval_assumption(a, seen, self.key) for a in assumptions]
            return [*extra, *hyps], concl

        return build_obligation(
            name, description or self.describe(), with_assumptions, specs, source=source, **kwargs
        )

    def _check_arg(self, name: str | None, specs: Mapping[str, SpecTree]) -> str:
        if name is None:
            arrays = [
                k for k, s in specs.items()
                if isinstance(s, ArraySpec) and s.shape
            ]
            if len(arrays) != 1:
                raise SpecError(
                    f"{self.key}: which argument? the kernel has array "
                    f"arguments {arrays}; pass e.g. {self.key}(..., of='u')"
                )
            return arrays[0]
        if "." in name:
            self._lookup_path(name, specs)
            return name
        if name not in specs:
            raise SpecError(
                f"{self.key}: {name!r} is not a parameter of the kernel "
                f"(parameters: {list(specs)})"
            )
        return name

    def _lookup_path(self, path: str, mapping: Mapping[str, Any]) -> Any:
        cur: Any = mapping
        for part in path.split("."):
            if isinstance(cur, Mapping) and part in cur:
                cur = cur[part]
            elif hasattr(cur, part):
                cur = getattr(cur, part)
            else:
                raise SpecError(
                    f"{self.key}: {path!r} not found (missing key/attr {part!r})"
                )
        return cur

    def _extract_out(self, out: Any, arg: str) -> Any:
        """Select the matching field from a dict-returning kernel when ``arg`` is a dotted path."""
        if "." not in arg or not isinstance(out, Mapping):
            return out
        cur = out
        for part in arg.split(".")[1:]:
            if not isinstance(cur, Mapping) or part not in cur:
                return out
            cur = cur[part]
        return cur


# --------------------------------------------------------------------------


@dataclass
class Conserves(Property):
    """``R(f(x)) = R(x)`` -- the reduction ``R`` is invariant under the kernel.

    The canonical use is mass/energy conservation of a finite-volume update
    with ``R = noether.sum``.
    """

    reduce: Callable[[Any], Any] = jnp.sum
    of: str | None = None
    key: str = "conserves"

    def describe(self):
        rname = getattr(self.reduce, "__name__", str(self.reduce))
        return f"conserves {rname}({self.of or 'state'})"

    def obligations(self, fn, specs, source):
        arg = self._check_arg(self.of, specs)
        name = f"{fn.__name__}_conserves_{arg.replace('.', '_')}"

        def build(**kw):
            out = self._apply(fn, specs, kw)
            inp = self._lookup_path(arg, kw) if "." in arg else kw[arg]
            res = self._extract_out(out, arg)
            return [], P.eq(self.reduce(res), self.reduce(inp))

        return [
            self._obligation(
                name,
                build,
                specs,
                source,
                note="proved by telescoping (Tensor.sum_roll)",
            )
        ]


@dataclass
class Equivariant(Property):
    """``f(g x) = g (f x)`` -- the kernel commutes with a symmetry ``g``.

    With ``g = roll`` this is discrete translation equivariance, which for a
    periodic scheme is the symmetry behind conservation.

    ``in_`` may name several fields, as a tuple: ``g`` then takes those fields and returns
    them transformed, and the kernel returns the same fields, transformed the same way. A
    mirror of the Euler equations reflects density, momentum and energy, and negates the
    momentum: ``g = lambda rho, m, e: (flip(rho), -flip(m), flip(e))``.
    """

    under: Callable[[Any], Any] | None = None
    in_: str | tuple[str, ...] | None = None
    key: str = "equivariant"

    def describe(self):
        gname = getattr(self.under, "__name__", "g")
        if isinstance(self.in_, (tuple, list)):
            return f"equivariant under {gname}({', '.join(self.in_)})"
        return f"equivariant under {gname}({self.in_ or 'state'})"

    def obligations(self, fn, specs, source):
        if self.under is None:
            raise SpecError("Equivariant needs `under=` (e.g. under=nth.shift(1))")
        if isinstance(self.in_, (tuple, list)):
            return self._fields_obligations(fn, specs, source)
        _require_unary(self.under)
        arg = self._check_arg(self.in_, specs)
        g = self.under
        name = f"{fn.__name__}_equivariant_{arg}"

        def build(**kw):
            lhs = self._apply(fn, specs, kw, **{arg: g(kw[arg])})
            rhs = g(self._apply(fn, specs, kw))
            return [], P.eq(lhs, rhs)

        return [self._obligation(name, build, specs, source)]

    def _fields_obligations(self, fn, specs, source):
        from .structure import _call, _check_names, _eq_all, _fields

        fields = tuple(self.in_)
        _check_names(self.key, fields, specs)
        g = self.under

        def moved(values):
            out = _fields(g(*values))
            if len(out) != len(fields):
                raise SpecError(
                    f"Equivariant: under= returns {len(out)} field(s) for the {len(fields)} "
                    f"of in_={fields}"
                )
            return out

        def build(**kw):
            lhs = _call(fn, specs, kw, **dict(zip(fields, moved([kw[a] for a in fields]))))
            out = _fields(_call(fn, specs, kw))
            if len(out) != len(fields):
                raise SpecError(
                    f"Equivariant: the kernel returns {len(out)} field(s) but in_= names "
                    f"{len(fields)}"
                )
            return [], _eq_all(lhs, moved(out), self.key)

        name = f"{fn.__name__}_equivariant_{'_'.join(fields)}"
        return [self._obligation(name, build, specs, source)]


def mirror_signs(g: Callable, fields: Sequence[str], specs) -> tuple[tuple[str, bool], ...]:
    """How ``g`` acts on each field, when it reflects them: ``(name, keeps_sign)``.

    Found by running ``g`` on distinct data. Float mirror claims cover reflections that may
    negate a field; anything else (a shift, a swap of two fields) is refused.
    """
    import numpy as np

    rng = np.random.default_rng(0)
    for a in fields:
        if len(specs[a].shape) != 1:
            raise SpecError(
                f"Rounded(Equivariant): {a!r} has shape {specs[a].shape}; float mirror claims "
                "reflect vectors"
            )
    xs = [rng.standard_normal(7) for _ in fields]
    out = g(*[jnp.asarray(x) for x in xs])
    out = tuple(out) if isinstance(out, (tuple, list)) else (out,)
    signs = []
    for a, x, y in zip(fields, xs, out):
        y = np.asarray(y)
        if np.allclose(y, x[::-1]):
            signs.append((a, True))
        elif np.allclose(y, -x[::-1]):
            signs.append((a, False))
        else:
            raise SpecError(
                f"Rounded(Equivariant): under= must reflect each field, possibly negating it; "
                f"it does something else to {a!r}"
            )
    return tuple(signs)


@dataclass
class Linear(Property):
    """``f(a·x + b·y) = a·f(x) + b·f(y)`` in the chosen argument.

    Quantifies over a second array and two scalars, so the obligation's
    signature is wider than the kernel's.
    """

    in_: str | None = None
    key: str = "linear"

    def describe(self):
        return f"linear in {self.in_ or 'state'}"

    def obligations(self, fn, specs, source):
        arg = self._check_arg(self.in_, specs)
        spec = specs[arg]
        extra = {
            f"{arg}2": spec,
            "_alpha": Real[()],
            "_beta": Real[()],
        }
        for k in extra:
            if k in specs:
                raise SpecError(
                    f"Linear needs to introduce a parameter named {k!r}, which "
                    "already exists; rename the kernel parameter"
                )
        wide = {**specs, **extra}
        name = f"{fn.__name__}_linear_{arg}"

        def build(**kw):
            a, b = kw["_alpha"], kw["_beta"]
            x, y = kw[arg], kw[f"{arg}2"]
            lhs = self._apply(fn, specs, kw, **{arg: a * x + b * y})
            fx = self._apply(fn, specs, kw, **{arg: x})
            fy = self._apply(fn, specs, kw, **{arg: y})
            return [], P.eq(lhs, a * fx + b * fy)

        return [self._obligation(name, build, wide, source)]


@dataclass
class Preserves(Property):
    """``P(x) → P(f(x))`` for a pointwise predicate on the state.

    ``kind`` is ``"nonneg"`` or ``"positive"``; positivity preservation is the
    standard sanity property for density and pressure updates.
    """

    kind: str = "nonneg"
    of: str | None = None
    key: str = "preserves"

    def describe(self):
        return f"preserves {self.kind}({self.of or 'state'})"

    def obligations(self, fn, specs, source):
        arg = self._check_arg(self.of, specs)
        pred = {"nonneg": P.nonneg, "positive": P.positive}.get(self.kind)
        if pred is None:
            raise SpecError(
                f"Preserves(kind={self.kind!r}) -- expected 'nonneg' or 'positive'"
            )
        name = f"{fn.__name__}_preserves_{self.kind}_{arg}"

        def build(**kw):
            out = self._apply(fn, specs, kw)
            return [pred(kw[arg])], pred(out)

        return [self._obligation(name, build, specs, source)]


@dataclass
class MaximumPrinciple(Property):
    """``min x ≤ f(x)ᵢ ≤ max x`` -- no new extrema, the discrete maximum
    principle that TVD schemes are designed to satisfy."""

    of: str | None = None
    key: str = "maximum_principle"

    def describe(self):
        return f"maximum principle on {self.of or 'state'}"

    def obligations(self, fn, specs, source):
        arg = self._check_arg(self.of, specs)
        name = f"{fn.__name__}_maximum_principle_{arg}"

        def build(**kw):
            x = kw[arg]
            out = self._apply(fn, specs, kw)
            lo, hi = jnp.min(x), jnp.max(x)
            concl = P.forall_idx(
                out,
                lambda i: P.and_(
                    P.le(P.at(out, i), hi),
                    P.ge(P.at(out, i), lo),
                ),
            )
            return [], concl

        return [self._obligation(name, build, specs, source)]


@dataclass
class Idempotent(Property):
    """``f(f(x)) = f(x)`` -- limiters, clamps, projections."""

    of: str | None = None
    key: str = "idempotent"

    def describe(self):
        return f"idempotent in {self.of or 'state'}"

    def obligations(self, fn, specs, source):
        arg = self._check_arg(self.of, specs)
        name = f"{fn.__name__}_idempotent_{arg}"

        def build(**kw):
            once = self._apply(fn, specs, kw)
            twice = self._apply(fn, specs, kw, **{arg: once})
            return [], P.eq(twice, once)

        return [self._obligation(name, build, specs, source)]


@dataclass
class Custom(Property):
    """An explicit obligation written with the Prop combinators.

    This is the escape hatch that keeps the library from being a closed set:
    anything the named properties cannot say, you say directly.
    """

    build: Callable[..., Any] = None
    name: str = "property"
    extra_args: Mapping[str, ArraySpec] | None = None
    key: str = "custom"

    def describe(self):
        return self.name

    def obligations(self, fn, specs, source):
        if self.build is None:
            raise SpecError("Custom needs build=")
        wide = {**specs, **(self.extra_args or {})}

        def build(**kw):
            result = self.build(fn, **kw)
            if isinstance(result, tuple):
                return result
            return [], result

        return [self._obligation(f"{fn.__name__}_{self.name}", build, wide, source)]


@dataclass
class ThermoConsistent(Property):
    """An equation of state's fields agree as thermodynamics requires.

    The kernel takes a density ``rho`` and a temperature ``t``, both rank 0, and returns fields
    that ``energy``, ``pressure``, ``capacity`` and ``sound_speed_sq`` pick out of its output:
    the energy and the heat capacity per unit volume, the pressure and the adiabatic c_s^2.
    The obligations, each over the reals:

    * ``capacity``: c = ∂e/∂T at fixed rho;
    * ``dp_dt``, ``dp_drho``: JAX's forward-mode derivatives of p are its derivatives, so the
      obligations below may use them;
    * ``energy_equation``: rho^2 ∂(e/rho)/∂rho = p - T ∂p/∂T at fixed T, which holds exactly
      when T dS = d(e/rho) + p d(1/rho) has an exact entropy S;
    * ``sound_speed``: c_s^2 = ∂p/∂rho + T (∂p/∂T)^2 / (rho c).

    A field left as None drops the obligations that need it. Hypotheses such as rho > 0 come
    from ``prove(..., assume=[...])``.
    """

    energy: Callable[[Any], Any] = None
    pressure: Callable[[Any], Any] = None
    capacity: Callable[[Any], Any] | None = None
    sound_speed_sq: Callable[[Any], Any] | None = None
    rho: str = "rho"
    t: str = "t"
    key: str = "thermo"

    def describe(self):
        return f"thermodynamically consistent in ({self.rho}, {self.t})"

    def obligations(self, fn, specs, source):
        if self.energy is None or self.pressure is None:
            raise SpecError("ThermoConsistent needs energy= and pressure=")
        for name in (self.rho, self.t):
            self._check_arg(name, specs)
            if specs[name].shape:
                raise SpecError(f"ThermoConsistent: {name!r} must be rank 0, got {specs[name].shape}")
        rho, t = self.rho, self.t

        def field(pick, kw, **at):
            # Inline, not through `_apply`'s jit: a kernel returning several fields would need
            # a tuple-valued Lean def, which the emitter does not write.
            return pick(fn(*[at.get(k, kw[k]) for k in specs]))

        def slope(pick, kw, wrt):
            def along(x):
                return field(pick, kw, **{wrt: x})

            return jax.jvp(along, (kw[wrt],), (jnp.ones_like(kw[wrt]),))[1]

        def capacity(**kw):
            return [], P.has_deriv(field(self.energy, kw), t, field(self.capacity, kw))

        def dp_dt(**kw):
            return [], P.has_deriv(field(self.pressure, kw), t, slope(self.pressure, kw, t))

        def dp_drho(**kw):
            return [], P.has_deriv(field(self.pressure, kw), rho, slope(self.pressure, kw, rho))

        def energy_equation(**kw):
            e, p = field(self.energy, kw), field(self.pressure, kw)
            heat = (p - kw[t] * slope(self.pressure, kw, t)) / kw[rho] ** 2
            return [], P.has_deriv(e / kw[rho], rho, heat)

        def sound_speed(**kw):
            dp_t = slope(self.pressure, kw, t)
            adiabatic = slope(self.pressure, kw, rho) + kw[t] * dp_t**2 / (
                kw[rho] * field(self.capacity, kw)
            )
            return [], P.eq(field(self.sound_speed_sq, kw), adiabatic)

        r, T = rho, t
        build = [
            ("dp_dt", dp_dt, f"∂p/∂{T} is jax.jvp's"),
            ("energy_equation", energy_equation, f"{r}² ∂(e/{r})/∂{r} = p - {T} ∂p/∂{T}"),
        ]
        if self.capacity is not None:
            build.insert(0, ("capacity", capacity, f"c = ∂e/∂{T}"))
        if self.capacity is not None and self.sound_speed_sq is not None:
            build += [
                ("dp_drho", dp_drho, f"∂p/∂{r} is jax.jvp's"),
                ("sound_speed", sound_speed, f"c_s² = ∂p/∂{r} + {T} (∂p/∂{T})² / ({r} c)"),
            ]
        return [
            self._obligation(f"{fn.__name__}_{name}", b, specs, source, description=d)
            for name, b, d in build
        ]


def _require_unary(g: Callable) -> None:
    """A symmetry must be callable with exactly one argument."""
    import inspect

    try:
        sig = inspect.signature(g)
    except (TypeError, ValueError):  # builtins without introspectable signatures
        return
    required = [
        p
        for p in sig.parameters.values()
        if p.default is inspect.Parameter.empty
        and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    if len(required) > 1:
        name = getattr(g, "__name__", repr(g))
        raise SpecError(
            f"Equivariant(under={name}) needs a function of one argument, but "
            f"{name} requires {len(required)}. For a cyclic shift use "
            "`noether.shift(1)`; otherwise wrap it, e.g. "
            "`under=lambda x: jnp.flip(x, 0)`."
        )


_ORDINAL = {1: "1st", 2: "2nd", 3: "3rd"}


@dataclass
class Accurate(Property):
    """A finite-difference stencil approximates a derivative to a given order in its step.

    The kernel's parameters are rank-0 samples of a function and the step. ``at`` gives each
    sample's offset in steps, so ``at={"um": -1, "u": 0, "up": 1}`` reads ``um`` as
    ``f(x - h)``. The theorem holds for every ``f`` whose derivative of degree
    ``derivative + order`` is bounded by some ``M``, every ``x`` and every ``h > 0``::

        |kernel(f(x + s_j h), h) - f^(derivative)(x)| <= C * M * h^order

    with the constant ``C`` written out. ``Noether.Library.Accuracy`` proves the bound from
    Taylor's theorem once for every stencil, so each kernel's proof is arithmetic on its
    weights.
    """

    derivative: int = 1
    order: int = 1
    at: Mapping[str, Any] | None = None
    step: str = "h"
    key: str = "accurate"

    def describe(self):
        d = _ORDINAL.get(self.derivative, f"{self.derivative}th")
        return f"{d} derivative to O({self.step}^{self.order})"

    def obligations(self, fn, specs, source):
        from fractions import Fraction
        from math import factorial

        if not self.at:
            raise SpecError(
                "Accurate needs at=, each sample's offset in steps, e.g. "
                "at={'um': -1, 'u': 0, 'up': 1}"
            )
        if self.derivative < 1 or self.order < 1:
            raise SpecError("Accurate: derivative and order must be at least 1")
        if self.step in self.at:
            raise SpecError(f"Accurate: the step {self.step!r} cannot also be a sample")
        for name in (*self.at, self.step):
            self._check_arg(name, specs)
            if specs[name].shape:
                raise SpecError(
                    f"Accurate: {name!r} must be rank 0, got shape {specs[name].shape}"
                )
        others = [k for k in specs if k not in self.at and k != self.step]
        if others:
            raise SpecError(
                f"Accurate: the kernel's parameters must be its samples and the step; "
                f"{others} are neither"
            )
        offsets = {k: Fraction(v).limit_denominator(10_000) for k, v in self.at.items()}
        # The kernel at step 1 with one sample set to 1 gives that sample's weight. A kernel
        # that is not a stencil gets weights its proof then rejects: they are a hint, and the
        # claim only depends on them through the constant, which the proof checks.
        weights = []
        for name in offsets:
            args = [1.0 if k in (name, self.step) else 0.0 for k in specs]
            weights.append(Fraction(float(fn(*args))).limit_denominator(10_000))
        degree = self.order + self.derivative - 1
        constant = sum(
            abs(w) * abs(s) ** (degree + 1) for w, s in zip(weights, offsets.values())
        ) / factorial(degree + 1)
        samples = tuple((k, P.exact(v)) for k, v in offsets.items())
        claim = (
            samples, self.step, self.derivative, self.order, degree, P.exact(constant),
            tuple(P.exact(w) for w in weights),
        )

        def build(**kw):
            return [], P.Accuracy(self._apply(fn, specs, kw), *claim)

        return [self._obligation(f"{fn.__name__}_order{self.order}", build, specs, source)]


def _eval_assumption(fn: Callable, kw: Mapping[str, Any], key: str) -> P.Prop:
    """Evaluate one declared assumption against the traced arguments."""
    import inspect

    try:
        params = list(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        params = list(kw)
    missing = [p for p in params if p not in kw]
    if missing:
        raise SpecError(
            f"{key}: assumption {getattr(fn, '__name__', fn)!r} asks for "
            f"{missing}, which the kernel does not declare (available: "
            f"{sorted(kw)})"
        )
    result = fn(**{p: kw[p] for p in params})
    if not isinstance(result, P.Prop):
        raise SpecError(
            f"{key}: an assumption must return a Noether proposition, got "
            f"{type(result).__name__}. Python's `>=` on JAX arrays builds an "
            "array, not a proposition -- use nth.ge(k, 0.0)."
        )
    return result


#: Claims whose float statement is the real one, read pointwise: rounding is monotone, so an
#: order between floats can survive it.
_ORDER_KEYS = ("preserves", "bounded", "custom", "monotone", "invariant_region")


@dataclass
class Rounded(Property):
    """The claim of ``inner``, about the kernel as it runs in floats.

    The theorem is about the kernel's float semantics: every add, subtract, multiply, divide
    and square root rounded to the nearest float, ties to even, in any binary format
    (``Noether.Float.Format``; ``NoetherFloat`` instantiates binary32, binary64, binary16
    and bfloat16). Its real inputs are assumed to be floats of the format.

    * ``Rounded(Conserves(sum))`` cannot hold exactly. It becomes a bound on the drift,
      ``|sum(f(x)) - sum(x)| <= k_fl_roundoff(x)``, which Noether computes from the kernel:
      a rounding the sum cancels costs nothing.
    * ``Rounded(Preserves(...))``, ``Rounded(Bounded(...))`` and other pointwise orders keep
      their statement. Whether they still hold is a real question: positivity of an upwind
      step does, its lower box bound does not.
    * ``Rounded(Equivariant(...))`` keeps its statement, an equation between floats. A
      symmetry survives rounding exactly when the program does the same operations, in the
      same order, on the mirrored data: ``(a + b) - 2u`` is mirror-symmetric in floats,
      ``(a - 2u) + b`` is not.
    * ``Rounded(Equivariant(under=g, in_=(...)))``, a mirror of several fields that may negate
      some (momentum), states ``k_fl fmt (g x) = g (k_fl fmt x)`` for every input, proved one
      binding at a time; where the scheme is lopsided Lean is told which binding.

    The program is the one run an operation at a time, each rounded once, as NumPy and eager
    JAX run it. XLA's optimized CPU code fuses some multiply-adds into one rounding, and not
    the same way in every cell. Not modelled either: overflow (results are assumed finite),
    flush-to-zero, and the order XLA sums in (no reductions in float kernels yet).
    """

    inner: Property = field(default_factory=Property)
    key: str = "rounded"

    def describe(self):
        return f"in floats: {self.inner.describe()}"

    def obligations(self, fn, specs, source):
        if isinstance(self.inner, Equivariant) and isinstance(self.inner.in_, (tuple, list)):
            return self._mirror_obligations(fn, specs, source)
        if isinstance(self.inner, Conserves):
            kind = "drift"
        elif isinstance(self.inner, Equivariant):
            kind = "equation"
        elif getattr(self.inner, "key", "") in _ORDER_KEYS:
            kind = "order"
        else:
            raise SpecError(
                f"Rounded({type(self.inner).__name__}): float claims cover Conserves (as a "
                "drift bound), Equivariant, and pointwise orders (Preserves, Bounded, Custom) "
                "so far"
            )
        self.inner.assume = self.assume
        out = []
        for o in self.inner.obligations(fn, specs, source):
            base = fn.__name__
            name = (
                f"{base}_fl{o.name[len(base):]}" if o.name.startswith(base) else f"{o.name}_fl"
            )
            out.append(
                replace(
                    o,
                    name=name,
                    property_name=f"in floats: {o.property_name}",
                    rounding=kind,
                )
            )
        return out

    def _mirror_obligations(self, fn, specs, source):
        """A mirror of several fields: the theorem is stated about the kernel's float
        definition itself, ``k_fl fmt (g x) = g (k_fl fmt x)``, so it needs the kernel alone
        rather than the inlined real-number claim."""
        from ..tracing import trace

        if self.inner.under is None:
            raise SpecError("Equivariant needs `under=`")
        signs = mirror_signs(self.inner.under, tuple(self.inner.in_), specs)
        (o,) = self.inner.obligations(fn, specs, source)
        kernel = trace(fn, specs)
        base = fn.__name__
        return [
            replace(
                o,
                name=f"{base}_fl{o.name[len(base):]}",
                property_name=f"in floats: {o.property_name}",
                func=kernel,
                hypotheses=(),
                rounding="mirror",
                symmetry=signs,
            )
        ]


@dataclass
class ErrorBound(Property):
    """The kernel's float result is close to its exact result, with a bound Noether computes.

    The theorem compares the kernel's float semantics with its real-number semantics, entry by
    entry, for every binary format and every input::

        |k_fl(x)[i] - k(x)[i]| <= k_fl_err(x)[i]

    ``k_fl_err`` is a *running* error bound: the float computation again, with every inexact
    value followed by a radius. Each rounding adds ``u |y| + eta`` at its exact result ``y``;
    errors already in the operands are carried through: added by ``+`` and ``-``, scaled by
    the other operand by ``*``, divided by what is left of the denominator by ``/``.
    ``noether.error_bound(kernel)`` evaluates it at given inputs.

    No input needs to be a float, and the claim needs no assumption, with one exception: a
    division by a value the two runs may disagree on needs that value further from zero than
    its radius. The theorem then has the hypothesis ``k_fl_safe fmt x``, which the evaluator
    checks too. A condition on inexact values (``where(v > 0, ...)``) may pick different
    branches in the two runs; the radius then pays for the gap between the branches.

    Covered: ``+``, ``-``, ``*``, ``/``, ``sqrt`` and squares, which round; ``neg``, ``abs``,
    ``max``, ``min`` and ``select``; and roll, flip, broadcast and transpose, which move
    entries. Not modelled, as for every float claim: overflow, fused multiply-adds and
    flush-to-zero; and no loops or reductions yet.
    """

    key: str = "error_bound"

    def describe(self):
        return "in floats: within its error bound"

    def obligations(self, fn, specs, source):
        from ..tracing import trace
        from ..typing import flatten_specs

        kernel = trace(fn, specs)
        return [
            Obligation(
                name=f"{fn.__name__}_fl_error_bound",
                property_name=self.describe(),
                func=kernel,
                hypotheses=(),
                conclusion=P.Conj(()),
                specs=flatten_specs(specs),
                source=source,
                rounding="error",
            )
        ]

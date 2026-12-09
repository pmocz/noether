"""Where a kernel applies a partial operation, and the condition that makes it defined there.

A division inside a ``lax.scan`` body divides by something only the loop knows: the carry at
step ``k``, or row ``k`` of an ``xs``. Such a site keeps the loops around it, each with fresh
variables standing for that step's body arguments, so the condition can be stated for every
step. A site whose argument depends on loop constants alone is hoisted out of the loop.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from .core import Expr, Prim, Scan, Var, free_vars, subst, walk
from .inline import inline
from .registry import Guard, lookup


@dataclass(frozen=True)
class Loop:
    """A scan whose every step reaches a guarded operation. ``binders`` stand for the body's
    per-step arguments (the carry, then the ``xs`` rows) at that step."""

    scan: Scan
    binders: tuple[Var, ...]


@dataclass(frozen=True)
class Site:
    arg: Expr
    guard: Guard
    op: str
    loops: tuple[Loop, ...] = ()

    def describe(self) -> str:
        text = self.guard.describe(self.op)
        return f"{text} at every step of a scan" if self.loops else text

    @property
    def key(self) -> str:
        return repr((self.arg, self.guard.kind, tuple(lp.scan for lp in self.loops)))


def sites(root: Expr) -> list[Site]:
    """Every guarded operation reachable from ``root`` (an inlined expression), deduplicated."""
    out: dict[str, Site] = {}
    for site in _sites(root, [0]):
        out.setdefault(site.key, site)
    return list(out.values())


def _sites(root: Expr, fresh: list[int]) -> Iterator[Site]:
    for node in walk(root):
        if isinstance(node, Prim):
            for guard in lookup(node.op).guards:
                yield Site(node.args[guard.argno], guard, node.op)
        elif isinstance(node, Scan):
            yield from _lift(node, fresh)


def _lift(scan: Scan, fresh: list[int]) -> Iterator[Site]:
    """The body's sites, restated in the scope that holds ``scan``."""
    body = scan.body
    nc = len(scan.consts)
    env: dict[str, Expr] = {p.name: c for p, c in zip(body.params[:nc], scan.consts)}
    binders = []
    for p in body.params[nc:]:
        v = Var(f"s{fresh[0]}", p.ty)
        fresh[0] += 1
        env[p.name] = v
        binders.append(v)
    names = {v.name for v in binders}
    for site in _sites(inline(body, expand_calls=True), fresh):
        arg = subst(site.arg, env)
        inner = tuple(Loop(subst(lp.scan, env), lp.binders) for lp in site.loops)
        used = free_vars(arg).union(*(free_vars(lp.scan) for lp in inner))
        loops = ((Loop(scan, tuple(binders)),) if used & names else ()) + inner
        yield Site(arg, site.guard, site.op, loops)

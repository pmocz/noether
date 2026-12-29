"""Where a kernel applies a partial operation, and the condition that makes it defined there.

A division inside a ``lax.scan`` body divides by something only the loop knows: the carry at
step ``k``, or row ``k`` of an ``xs``. Such a site keeps the loops around it, each with fresh
variables standing for that step's body arguments, so the condition can be stated for every
step. A site whose argument depends on loop constants alone is hoisted out of the loop.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from .core import Call, Expr, Func, Prim, Scan, Var, While, free_vars, subst, walk
from .inline import inline
from .registry import Guard, lookup


@dataclass(frozen=True)
class Loop:
    """A scan or while_loop whose every step reaches a guarded operation. ``binders`` stand for
    the body's per-step arguments (the carry, then the ``xs`` rows for a scan) at that step."""

    scan: Scan | While
    binders: tuple[Var, ...]


@dataclass(frozen=True)
class Site:
    arg: Expr
    guard: Guard
    op: str
    loops: tuple[Loop, ...] = ()

    def describe(self) -> str:
        text = self.guard.describe(self.op)
        if not self.loops:
            return text
        kind = "while_loop" if isinstance(self.loops[0].scan, While) else "scan"
        return f"{text} at every step of a {kind}"

    @property
    def key(self) -> str:
        return repr((self.arg, self.guard.kind, tuple(lp.scan for lp in self.loops)))


def sites(root: Expr) -> list[Site]:
    """Every guarded operation reachable from ``root`` (an inlined expression), deduplicated."""
    out: dict[str, Site] = {}
    for site in _sites(root, [0]):
        out.setdefault(site.key, site)
    return list(out.values())


def is_guarded(func: Func) -> bool:
    """Whether ``func``, or a function it calls, applies a partial operation to reach its result.

    The same as asking for one of ``sites``, without writing every call out: a solver that
    applies one step eight times has a body exponentially longer than its code.
    """
    values = {b.var.name: b.value for b in func.body}
    todo, seen = [func.result], set()
    while todo:
        for node in walk(todo.pop()):
            if isinstance(node, Var) and node.name in values and node.name not in seen:
                seen.add(node.name)
                todo.append(values[node.name])
            elif isinstance(node, Prim) and lookup(node.op).guards:
                return True
            elif isinstance(node, Call) and is_guarded(node.func):
                return True
            elif isinstance(node, Scan) and is_guarded(node.body):
                return True
            elif isinstance(node, While) and (is_guarded(node.cond) or is_guarded(node.body)):
                return True
    return False


def _sites(root: Expr, fresh: list[int]) -> Iterator[Site]:
    for node in walk(root):
        if isinstance(node, Prim):
            for guard in lookup(node.op).guards:
                yield Site(node.args[guard.argno], guard, node.op)
        elif isinstance(node, Scan):
            yield from _lift(node, fresh)
        elif isinstance(node, While):
            yield from _lift_while(node, fresh)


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


def _lift_while(wl: While, fresh: list[int]) -> Iterator[Site]:
    """The cond and body's guarded sites, restated for every iteration ``k : ℕ``."""
    for sub, consts in ((wl.cond, wl.cond_consts), (wl.body, wl.body_consts)):
        nc = len(consts)
        env: dict[str, Expr] = {p.name: c for p, c in zip(sub.params[:nc], consts)}
        binders = []
        for p in sub.params[nc:]:
            v = Var(f"w{fresh[0]}", p.ty)
            fresh[0] += 1
            env[p.name] = v
            binders.append(v)
        names = {v.name for v in binders}
        for site in _sites(inline(sub, expand_calls=True), fresh):
            arg = subst(site.arg, env)
            inner = tuple(Loop(subst(lp.scan, env), lp.binders) for lp in site.loops)
            used = free_vars(arg).union(*(free_vars(lp.scan) for lp in inner))
            loops = ((Loop(wl, tuple(binders)),) if used & names else ()) + inner
            yield Site(arg, site.guard, site.op, loops)

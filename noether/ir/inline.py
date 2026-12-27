"""Let-inlining.

Theorem statements read better without a ``let`` prelude, and ``simp`` handles a
flat term more predictably.  This is an IR-to-IR transform rather than part of
the emitter because the propositional layer needs it too, when it resolves
traced values back to expressions.
"""

from __future__ import annotations

from ..errors import NoetherError
from .core import Call, Const, Expr, Func, Lit, Prim, Proj, Root, Scan, Tup, Var, While, subst


def inline(func: Func, *, expand_calls: bool = False) -> Expr:
    """Substitute the let-chain into the result expression.

    ``expand_calls`` additionally inlines callee bodies.  That is used only for
    collecting side conditions, never for rendering: expanding calls destroys
    the ``fv_step u lam`` surface syntax that lets a reader check by eye that
    the theorem says what they meant.
    """
    env: dict[str, Expr] = {}
    for b in func.body:
        env[b.var.name] = _go(b.value, env, expand_calls)
    return _go(func.result, env, expand_calls)


def _go(e: Expr, env: dict[str, Expr], expand_calls: bool) -> Expr:
    if isinstance(e, Var):
        return env.get(e.name, e)
    if isinstance(e, (Lit, Const)):
        return e
    if isinstance(e, Call):
        args = tuple(_go(a, env, expand_calls) for a in e.args)
        if not expand_calls:
            return Call(e.func, args, e.ty)
        inner = inline(e.func, expand_calls=True)
        return subst(inner, dict(zip([p.name for p in e.func.params], args)))
    if isinstance(e, Prim):
        return Prim(
            e.op, tuple(_go(a, env, expand_calls) for a in e.args), e.params, e.ty
        )
    if isinstance(e, Tup):
        return Tup(tuple(_go(a, env, expand_calls) for a in e.elts), e.ty)
    if isinstance(e, Proj):
        return Proj(_go(e.src, env, expand_calls), e.index, e.ty, e.arity)
    if isinstance(e, Scan):
        return Scan(
            e.body,
            tuple(_go(a, env, expand_calls) for a in e.consts),
            tuple(_go(a, env, expand_calls) for a in e.init),
            tuple(_go(a, env, expand_calls) for a in e.xs),
            e.length,
            e.num_carry,
            e.ty,
        )
    if isinstance(e, While):
        return While(
            e.cond,
            e.body,
            tuple(_go(a, env, expand_calls) for a in e.cond_consts),
            tuple(_go(a, env, expand_calls) for a in e.body_consts),
            tuple(_go(a, env, expand_calls) for a in e.init),
            e.num_carry,
            e.ty,
        )
    if isinstance(e, Root):
        return Root(
            tuple(_go(a, env, expand_calls) for a in e.params),
            tuple(_go(a, env, expand_calls) for a in e.init),
            e.ty,
            e.solver,
            e.solve_jaxpr,
            tuple(_go(a, env, expand_calls) for a in e.solve_args),
        )
    raise NoetherError(f"cannot inline {type(e).__name__}")

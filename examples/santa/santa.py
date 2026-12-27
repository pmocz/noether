"""Santa's fairness guarantee: the Santa Claus Problem, in JAX, proved in Lean.

Santa hands out presents that cannot be split, and wants the least happy child as happy as
possible. Finding the best allocation is NP-hard. His shortcut is to give each present to
whichever child is least happy so far. Every child values a present the same.

Proved for every number of children and presents, in every order:

* no presents are lost: the children's joy adds up to the worth of all the presents;
* no two children end up further apart than the biggest present;
* the least happy child is within one present, the biggest, of what any allocation could give
  them, even one that cuts presents into pieces.
"""

import jax
import jax.numpy as jnp

import noether
from noether import Custom, eq, ge, le


def give(joy, gift):
    """Give one present to the least happy child, the first of them if several tie."""
    child = jnp.arange(joy.shape[0], dtype=float)
    saddest = jnp.min(jnp.where(joy <= jnp.min(joy), child, 1.0 * joy.shape[0]))
    return joy + jnp.where(child == saddest, gift, 0.0)


def fair(f, children, gifts):
    joy = f(children, gifts)
    return [ge(gifts, 0.0)], le(jnp.max(joy) - jnp.min(joy), jnp.max(gifts))


def near_optimal(f, children, gifts, share):
    # share[i, j] is how much of present j child i gets, in any other allocation
    anyone_else = share @ gifts
    hyps = [ge(gifts, 0.0), eq(jnp.sum(share, axis=0), jnp.ones(gifts.shape))]
    return hyps, le(jnp.min(anyone_else), jnp.min(f(children, gifts)) + jnp.max(gifts))


def no_gifts_lost(f, children, gifts):
    return [], eq(jnp.sum(f(children, gifts)), jnp.sum(gifts))


@noether.prove(
    Custom(build=fair, name="fair"),
    Custom(build=near_optimal, name="near_optimal",
           extra_args={"share": noether.Real["n + 1", "m + 1"]}),
    Custom(build=no_gifts_lost, name="no_gifts_lost"),
    shapes={"children": "n + 1", "gifts": "m + 1"},
)
def santa(children, gifts):
    """How happy each child ends up when every present is handed out in turn.

    Only the length of `children` matters: everyone starts with nothing."""
    return jax.lax.scan(lambda j, g: (give(j, g), None), 0.0 * children, gifts)[0]

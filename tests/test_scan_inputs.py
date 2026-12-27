"""A `lax.scan` over per-step inputs reaches Lean as `Noether.scan`.

The loop that reads the inputs reused the name of the step's bound variable, so every such scan
crashed the emitter; the only examples with one need flax, which CI does not install.
"""

import jax

from noether.lean.emit import emit_defs
from noether.tracing import trace


def _lean(fn, shapes) -> str:
    return "\n".join(emit_defs(trace(fn, name=fn.__name__, shapes=shapes)))


def test_scan_over_one_vector():
    def total(start, xs):
        return jax.lax.scan(lambda c, x: (c + x, None), start, xs)[0]

    text = _lean(total, {"start": (), "xs": "m"})
    assert "Noether.scan (fun c x => " in text and "Tensor.elem xs k" in text


def test_scan_over_rows_and_a_vector():
    def weighted(start, rows, w):
        return jax.lax.scan(lambda c, s: (c + s[1] * s[0], None), start, (rows, w))[0]

    text = _lean(weighted, {"start": "n", "rows": ("m", "n"), "w": "m"})
    assert "x.1 x.2)" in text
    assert "(Tensor.row rows k, Tensor.elem w k)" in text

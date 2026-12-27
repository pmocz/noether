"""`eq(tensor, number)` says the tensor is that number at every index. The number was ascribed a tensor
type, `((1 : ℝ) : Tensor [n])`, which has no coercion in Lean and elaborates to `sorry`, so no such
statement could be proved. It is now `Tensor.replicate` of the number. `ne` is left as it was."""

import jax

import noether
from noether.lean.theorem import _emit_compare
from noether.spec.prop import Compare, Exact

jax.config.update("jax_enable_x64", True)


def _square(s):
    return s * s


def test_number_on_the_right_is_replicated():
    fn = noether.trace(_square, shapes={"s": "n"})
    text = _emit_compare(Compare("=", fn.result, Exact(1)))
    assert "((Tensor.replicate (1 : ℝ)) : Tensor [n])" in text
    assert "((1 : ℝ) : Tensor [n])" not in text


def test_number_on_the_left_is_replicated():
    fn = noether.trace(_square, shapes={"s": "n"})
    text = _emit_compare(Compare("=", Exact(0), fn.result))
    assert text.startswith("((Tensor.replicate (0 : ℝ)) : Tensor [n]) = ")


def test_ne_with_a_number_is_not_replicated():
    """Replicated, `ne(t, 0.0)` would be the weak "t is not identically 0", not "t is nowhere 0"."""
    fn = noether.trace(_square, shapes={"s": "n"})
    assert "replicate" not in _emit_compare(Compare("≠", fn.result, Exact(0)))


def test_tensor_equality_unchanged():
    fn = noether.trace(_square, shapes={"s": "n"})
    text = _emit_compare(Compare("=", fn.result, fn.result))
    assert "replicate" not in text

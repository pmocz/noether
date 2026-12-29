"""Symmetries of a diffusion model of handwritten digits that fits in 398 bytes, proved in Lean.

The model is https://github.com/Adamdad/curve398_latent_diffusion. It has no neural network: six
denoising steps turn 21 Gaussian numbers into the offsets of nine knots, a slant, a width and a
thickness; a cubic spline through the digit's knots then gives a stroke, and a pixel is as dark as
the stroke is near. Proved here, for any number of coordinates, any digit and any image size:

* the sampler has no preferred sign or coordinate: flip the sign of any of the inputs, and the
  same outputs flip; shift or reverse them, and the outputs follow;
* the noise picks the mode: no coordinate ever changes sign, so each ends on the side of the
  prior's two modes, near -1 and 1, that it started on;
* no coordinate grows, and larger inputs never give smaller outputs;
* turn the knots by 180 degrees and the image turns with them; draw the stroke backwards, for an
  interpolation that treats both ends alike, and the image is the same; move it, and the image
  moves; a thicker stroke removes no ink, and the ink stays in [0, 1];
* the image's mirror needs more than a mirrored stroke and slant: the model leans every digit by
  0.1. `mirror` puts that right, and `naive_mirror`, which does not, fails.

The sampler commutes with a change of sign and with reversal, so the half turn and the backward
stroke hold of the whole model, with the noise in place of the sampler's output. That last step is
not stated in Lean. Nor does anything here say that the digits look right.

`tests/test_curve398_example.py` checks that these kernels compute what NumPy and SciPy do.
"""

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import noether
from noether import Bounded, Custom, Equivariant, Monotone, Real, eq, ge, le, reverse, shift
from noether.spec.trace import opaque

NOISE = (64.0, 16.0, 4.0, 1.0, 0.25, 0.0625)


def _claim(build, **extra_args):
    """A claim about `kernel(...)`, whose own arguments `build` takes in order."""

    def stated(f, **args):
        extra = {k: args.pop(k) for k in extra_args}
        return build(opaque(f), *args.values(), **extra)

    return Custom(name=build.__name__, build=stated, extra_args=extra_args)


# --- the sampler ---------------------------------------------------------------


def flips_signs(f, X, *kw, signs):
    """Flip the sign of any of the coordinates: the same ones flip in the output."""
    return [eq(signs * signs, 1.0 + 0.0 * signs)], eq(f(signs * X, *kw), signs * f(X, *kw))


def keeps_signs(f, X, *kw):
    return ge(X * f(X, *kw), 0.0)


def shrinks(f, X, *kw):
    return le(jnp.abs(f(X, *kw)), jnp.abs(X))


def sign_flip(X):
    return -X


SAMPLER = (
    Equivariant(under=shift(1), in_="X"),
    Equivariant(under=reverse(), in_="X"),
    Equivariant(under=sign_flip, in_="X"),
    _claim(flips_signs, signs=Real["n"]),
    _claim(keeps_signs),
    _claim(shrinks),
    Monotone(in_="X"),
)


@noether.prove(*SAMPLER, shapes={"X": "n", "s": ()}, assume=[lambda s: ge(s, 0.0)])
def denoise(X, s):
    """One step, at noise variance `s`."""
    return X - s / (2.0 * s + 2.0) * (X - jnp.tanh(X / (s + 1.0)))


@noether.prove(*SAMPLER, shapes={"X": "n"})
def sample(X):
    """The six steps."""
    for s in NOISE:
        X = denoise(X, s)
    return X


# --- the decoder ---------------------------------------------------------------


def half_turn(f, x, y, qx, qy, *kw):
    return eq(f(-x, -y, -qx, -qy, *kw), f(x, y, qx, qy, *kw))


def mirror(f, x, y, qx, qy, a, *kw):
    """The slant changes by more than its sign, as the model leans every digit by 0.1."""
    other = (-(0.17 * a) - 0.1 - 0.1) / 0.17
    return eq(f(-x, y, -qx, qy, other, *kw), f(x, y, qx, qy, a, *kw))


def naive_mirror(f, x, y, qx, qy, a, *kw):
    return eq(f(-x, y, -qx, qy, -a, *kw), f(x, y, qx, qy, a, *kw))


def pan(f, x, y, qx, qy, a, h, w, *, right, down):
    """Move the stroke and the page together."""
    sx = (right + down * (a * 0.17 + 0.1)) * (1.0 + h * 0.08)
    return eq(f(x + right, y + down, qx + sx, qy + down, a, h, w), f(x, y, qx, qy, a, h, w))


def drawn_backwards(f, x, y, qx, qy, *kw):
    return eq(f(x, y, jnp.flip(qx), jnp.flip(qy), *kw), f(x, y, qx, qy, *kw))


INK = {"x": (), "y": (), "qx": "k + 1", "qy": "k + 1", "a": (), "h": (), "w": ()}


@noether.prove(
    Bounded(lo=0.0, hi=1.0),
    Monotone(in_="w"),
    _claim(half_turn),
    _claim(mirror),
    _claim(naive_mirror),
    _claim(pan, right=Real[()], down=Real[()]),
    _claim(drawn_backwards),
    shapes=INK,
    expect_fail=["naive_mirror"],
)
def ink(x, y, qx, qy, a, h, w):
    """How dark the image is at the point `(x, y)`, for a stroke through the points `q`. The image
    is this at every pixel, so what holds here holds of an image of any size."""
    dx = (x + y * (a * 0.17 + 0.1)) * (1.0 + h * 0.08) - qx
    dy = y - qy
    distance = jnp.min(jnp.sqrt(dx * dx + dy * dy))
    return jnp.clip(2.0 + w / 4.0 - distance, 0.0, 1.0)


# --- from the sampler's output to the image ----------------------------------------


def turned_digit(f, x, y, zoom, px, py, ux, uy, a, h, w):
    """Turn the digit's knots and their offsets by 180 degrees: the image turns with them."""
    return eq(f(-x, -y, zoom, -px, -py, -ux, -uy, a, h, w), f(x, y, zoom, px, py, ux, uy, a, h, w))


def digit_drawn_backwards(f, x, y, zoom, px, py, ux, uy, a, h, w):
    """For an interpolation that treats both ends of a stroke alike, as SciPy's `zoom` does."""
    swapped = [jnp.flip(v) for v in (px, py, ux, uy)]
    same = eq(jnp.flip(zoom, 0), jnp.flip(zoom.T, 0).T)
    return [same], eq(f(x, y, zoom, *swapped, a, h, w), f(x, y, zoom, px, py, ux, uy, a, h, w))


KNOTS = {"zoom": ("k + 1", "m"), "px": "m", "py": "m", "ux": "m", "uy": "m"}


@noether.prove(
    Bounded(lo=0.0, hi=1.0),
    Monotone(in_="w"),
    _claim(turned_digit),
    _claim(digit_drawn_backwards),
    shapes={"x": (), "y": (), **KNOTS, "a": (), "h": (), "w": ()},
)
def decode(x, y, zoom, px, py, ux, uy, a, h, w):
    """The image at `(x, y)` of a digit with knots `p`, whose 21 numbers `ux, uy, a, h, w` come
    from `sample`. `zoom` is the spline interpolation, as a matrix.

    `sample` commutes with a change of sign and with reversal, so the claims above hold of the
    whole model too, with the noise in place of `u`."""
    qx = zoom @ (2.1 * px + 0.42 * ux)
    qy = zoom @ (2.1 * py + 0.42 * uy)
    return ink(x, y, qx, qy, a, h, w)

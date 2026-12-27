"""What a 154-byte MNIST classifier can and cannot see, proved in Lean.

Miles Cranmer's classifier, weights included (he reports 95% accuracy)::

    from numpy import*
    d=gradient
    p=argmin([*b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"]**c_[11:21]@
    fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])

It multiplies the image by its own second derivatives, keeps 57 low frequencies, and takes the
digit with the lowest score. Proved here, for square images of any size and any number of digits:

* contrast does not matter: the answer is the same for `c * X`, for any `c > 0`;
* nor does the sign: it is the same for `-X`. That is not the photo negative `1 - X`, which also
  shifts the brightness and can change the answer;
* a blank image, of any brightness, is a 0;
* with `X-X.mean()` in place of the first `X`, brightness does not matter either, so the photo
  negative gets the same answer. The posted weights still do: 94.9% of MNIST's test images, where
  the posted code gets 95.1%, and on their photo negatives 94.9% against 39.7% (measured);
* only four of the six images in `X*d(d(X))` differ. NumPy's second `d` also differentiates across
  the two components of the first, which gives one image twice, and mixed derivatives commute;
* so in each frequency's six features, three always sum to zero;
* on an image with a blank border, as MNIST's have, the doubled image sums to zero.

The first four hold for all weights `A`, and for any linear transform `F` in place of the FFT. That
matters because the real weights are powers such as `101**20`, which overflow int64 and wrap;
Noether reads integers as exact, so it could not say what they are. Brightness does matter: the
claim that it does not, which `centered_mnist` proves, fails for `tiny_mnist`.

The last two make 12 of the 57 features redundant on MNIST-like images. That count, and that these
kernels compute what the code above does, are checked numerically in `tests/test_mnist_example.py`.
"""

import jax.numpy as jnp
from jax.lax import slice_in_dim

import noether
from noether import Custom, Homogeneous, Invariant, Real, eq
from noether.spec.trace import opaque


def d(u):
    """`numpy.gradient` of an image: its derivatives down the rows and along the columns."""
    return jnp.gradient(u, axis=0), jnp.gradient(u, axis=1)


def fields(X):
    """`X*d(d(X))`: NumPy's array of shape (3, 2, n, n), as its six images in order."""
    down, along = d(X)
    across = along - down  # `d` along the axis that holds the two components
    (down_down, down_along), (along_down, along_along) = d(down), d(along)
    second = (across, across, down_down, along_down, down_along, along_along)
    return tuple(X * s for s in second)


def centered_fields(X):
    """`(X-X.mean())*d(d(X))`. The derivatives do not see the constant that is taken away."""
    return fields(X - jnp.mean(X))


def fft(F, images):
    """`irfftn(images).T[:,:3].flat[:57]`, or any linear map of the six images to `k` features.

    `F` holds it as a matrix: for each image, the weight of every pixel in every feature."""
    return sum(
        jnp.sum(f * jnp.broadcast_to(g, f.shape), axis=(1, 2)) for f, g in zip(F.values(), images)
    )


def argmin(scores):
    """`jnp.argmin`, which Noether has no model of, in operations it does: the first lowest."""
    index = jnp.arange(scores.shape[0], dtype=float)
    return jnp.min(jnp.where(scores <= jnp.min(scores), index, 1.0 * scores.shape[0]))


SIDE = "n + 2"
IMAGE = (SIDE, SIDE)
TRANSFORM = {f"image{i}": ("k", *IMAGE) for i in range(6)}


def _claim(build, **extra_args):
    """A claim that says `tiny_mnist(...)` and not the kernel's body."""
    return Custom(
        name=build.__name__, build=lambda f, **args: build(opaque(f), **args), extra_args=extra_args
    )


def sign_flip(X):
    return -X


def blank_is_0(f, A, F, X, b):
    """Every score of a blank image is zero, whatever its brightness, and the first one wins."""
    return eq(f(A, F, 0.0 * X + b), 0.0)


def ignores_brightness(f, A, F, X, b):
    return eq(f(A, F, X + b), f(A, F, X))


@noether.prove(
    Homogeneous(degree=0, in_="X", scale="positive"),
    Invariant(under=sign_flip, in_="X"),
    _claim(blank_is_0, b=Real[()]),
    _claim(ignores_brightness, b=Real[()]),
    shapes={"A": ("digits + 1", "k"), "F": TRANSFORM, "X": IMAGE},
    expect_fail=["ignores_brightness"],
)
def tiny_mnist(A, F, X):
    """The digit the classifier answers, with its line above in the same order.

    `A` is the weights, `[*b"+0GZe1h..."]**c_[11:21]`, and `F` the FFT."""
    return argmin(A @ fft(F, fields(X)))


def photo_negative(X):
    return 1.0 - X


def ignores_sign(f, A, F, X):
    return eq(f(A, F, sign_flip(X)), f(A, F, X))


@noether.prove(
    Homogeneous(degree=0, in_="X", scale="positive"),
    Invariant(under=photo_negative, in_="X"),
    _claim(ignores_sign),
    _claim(ignores_brightness, b=Real[()]),
    shapes={"A": ("digits + 1", "k"), "F": TRANSFORM, "X": IMAGE},
)
def centered_mnist(A, F, X):
    """Not the posted classifier, but it with the image's mean taken away first: `X-X.mean()` in
    place of the first `X`. Brightness does not matter then, nor the photo negative `1 - X`, and
    contrast and sign still do not."""
    return argmin(A @ fft(F, centered_fields(X)))


@noether.prove(
    Custom(name="commutes", build=lambda f, X: eq(f(X)[0], f(X)[1])), shapes={"X": IMAGE}
)
def mixed(X):
    """The two mixed second derivatives, from the six images."""
    _, _, _, along_down, down_along, _ = fields(X)
    return along_down, down_along


def _sum_to_zero(f, X, cos, sin, r):
    first, second, third = f(X, cos, sin, r)
    return eq(first + second + third, 0.0)


@noether.prove(
    Custom(name="sum_to_zero", build=_sum_to_zero),
    shapes={"X": IMAGE, "cos": IMAGE, "sin": IMAGE, "r": ()},
)
def odd_features(X, cos, sin, r):
    """Three of the six features at the image frequency whose waves are `cos` and `sin`.

    The FFT also runs over the six images, 3 by 2. These have frequency 1 along the 2, and along
    the 3 the cube roots of one: 1 and -1/2 ± r i, with r = sqrt(3)/2, though any r will do."""
    a, b, c, e, g, h = (jnp.sum(cos * u) for u in fields(X))
    _, _, cs, es, gs, hs = (jnp.sum(sin * u) for u in fields(X))
    real, imag = (c - e) + (g - h), (cs - es) - (gs - hs)
    return (a - b) + real, (a - b) - 0.5 * real - r * imag, (a - b) - 0.5 * real + r * imag


def blank_border(f, X):
    n = X.shape[0]
    edges = [slice_in_dim(X, k, k + 1, axis=a) for a in (0, 1) for k in (0, n - 1)]
    return [eq(e, jnp.zeros(e.shape)) for e in edges], eq(f(X), 0.0)


@noether.prove(_claim(blank_border), shapes={"X": IMAGE})
def doubled(X):
    """The sum of the image that `X*d(d(X))` contains twice."""
    return jnp.sum(fields(X)[0])

"""AlphaEvolve's way to multiply 4x4 complex matrices with 48 multiplications, proved in Lean.

Strassen's method, used twice, needs 49. AlphaEvolve, an AI system, found 48 in 2025. The theorem
here is about 4x4 matrices whose entries are matrices themselves, of any size `n x m` and `m x p`:
the output is the matrix product, block by block. That is what lets the method be applied to
its own 48 products, and so to large matrices. For plain numbers fewer are enough, as 46 were known
in 1970, but by a method that needs `a * b = b * a`, which matrices do not have.

A complex block is held as its real and imaginary parts, so each multiplication is four real ones.
The Lean proof checks the table's 4096 coefficients exactly, as Gaussian integers, and compares the
traced program with the table. It is about exact arithmetic, not rounding.

`ALGORITHM` is `decomposition_444` of https://github.com/google-deepmind/alphaevolve_results
(Copyright 2025 Google LLC, Apache License 2.0), doubled so that its entries are whole, and written
as text, with the output's rows and columns swapped to give the product and not its transpose.
"""

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import noether
from noether import Custom, eq
from noether.spec.prop import and_
from noether.spec.trace import opaque

COEFFICIENTS = {
    ".": 0, "+": 1, "-": -1, "i": 1j, "j": -1j, "a": 1 + 1j, "b": 1 - 1j, "c": -1 + 1j, "d": -1 - 1j
}  # fmt: skip

# A line is a multiplication: the combination of A's 16 blocks, that of B's, and the coefficient of
# the result in each of the output's 16 blocks. All are twice their value, hence the 8 below.
ALGORITHM = """
    aa..bb..bb..bb.. -...-...+...j... ij.i-+.-ji.jji.j
    a..ca..cd..bb..a .i.i.i.i.i.i.+.+ j..j-..-i..ij..j
    .-+..ji..ij..ji. .a...d...a...b.. .+-..-+..ij..-+.
    j-+-i-++j-+--jii j.i..jj..ii.+.-. .d+i.b-i.d+i.di+
    ad..cb..cb..bc.. -.+++.--+.--i.jj ...j...-...j...i
    ..bd..bd..ca..dc .+.+.+.+.+.+.i.i -+-.-+-.iji.+-+.
    i..+-..i+..j-..i .d...a...a...b.. .+.-.+.-.i.j.+.-
    ad..da..da..cb.. -..++..--..+i..j ...+...-...i...-
    jj-j++j+--j+++i- +.--+.--.+...j.. +-j+ji-jji+jij-i
    c..da..cd..bd..b .iii.iii.jjj.+++ i..ij..j+..+i..i
    cb..cb..bc..ad.. .i.i.j.j.j.j.-.- ...-...-...j...-
    ++j---i+++i+jj+j j..ij..i.ii..--. cbi-bcj+adi+cb-i
    .ad..cb..cb..bc. -.++-.+++.--i.jj .-+..+-..ij..-+.
    .bc..bc..bc..ad. i.j.j.i.i.j.-.+. .ij..-+..ij..ij.
    i-+-+jii+iji+jii .-..-...+....i.. +ij+j-+ji-+ij-+j
    ..ca..bd..bd..dc i..ji..jj..i+..- jij.iji.-+-.jij.
    -iij-jjj-iijj+++ .++.+.-.+.-..jj. d.-jc.-id.-ja.i+
    aa..aa..aa..cc.. j.i.j.i.j.i.+.-. ij.iij.i+-.+ji.j
    ii-iii-iii+j--i+ .j.j.j.jj.i.+.-. da-jda-jcb-iadi+
    ..ba..ba..ba..ac j.i.i.j.i.j.+.-. ..i...i...-...i.
    .ad..ad..da..bc. .j.j.j.j.i.i.+.+ .+-..ij..-+..-+.
    ij-jji+iji-j-+i- .--..++.-..+i..j ..i-..j+..j-..+j
    d..cb..db..dc..a j.iij.iij.ii+.-- .-.+.-.+.i.j.+.-
    ..db..ba..ba..cd -.++-.++-.++i.jj ..-...i...+...-.
    -+j-ji+jji-iij+j .i...j..j.ii+.-- jij+-+-j-+-i+-+j
    ..ba..db..ac..ac .iii.iii.jjj.--- ..-...j...+...+.
    .aa..dd..aa..bb. .++..--..--..jj. i.i.+.+.i.i.j.j.
    jj+i--j+--i---i- .iii.iiij...-... ij+i-+i-+-i++-i+
    cc..dd..aa..dd.. .+...+...+...j.. +-.+ji.j-+.-+-.+
    a..bd..ca..bb..d .ii..jj..ii..--. .j.i.+.-.j.i.j.i
    .aa..dd..dd..cc. -..+-..+-..+i..j i.i.+.+.j.j.i.i.
    +-j++-j+-+j+ji+i +.-.-.+..-.-.i.i ..-j..-j..+j..j-
    ..ab..ca..bd..ca .i...j...j...+.. jij.-+-.jij.iji.
    +ijj-iji-jiii+-+ .-.-+..--..+.j.j .d+i.b-i.a-j.aj-
    ji-i-+i++-i++-i+ i...j....iii.--- +-+iiji-jij-jij-
    ..ba..cd..ba..db .jj..ii..jj..--. ..i...j...-...j.
    .dd..cc..bb..bb. .---.---.---.jjj +.+.+.+.j.j.-.-.
    +jjji--+i+++j++- .iiij.iij.ii.--- j-j+-j-i-i-j+i+j
    .bb..dd..dd..dd. i...j...j...-... -.-.-.-.j.j.-.-.
    -jjj-iij+iiii++- j..i.i.i.i.i-..+ b.j+d.j-c.i-b.+j
    dd..aa..dd..cc.. .ii..ii..jj..++. ji.jij.i-+.-ji.j
    b..dc..ac..aa..b +..-+..--..+i..j .i.j.-.+.j.i.j.i
    a..cb..ab..ab..a i...j...i...+... -..-+..+j..j+..+
    i+--+iji-ijj-jij +.--.---.+++j.ii -ji-i+-ii-+ij-+j
    ..bd..dc..dc..dc j...i...j...+... -+-.jij.-+-.-+-.
    cb..ad..da..da.. .jjj.iii.jjj.+++ ...j...+...j...j
    b..ab..ab..aa..c -.+.+.-.+.-.i.j. j..j-..-j..ji..i
    +iiji+++j++-i+++ +....+...+..i... +j+ij+j-i+i-j+j-
"""

PRODUCTS = [
    [[complex(COEFFICIENTS[c]) for c in word] for word in line.split()]
    for line in ALGORITHM.strip().splitlines()
]


def plus(x, y, sign):
    """`x + sign * y`, for a sign of 1, 0 or -1, and `None` for nothing yet."""
    if sign == 0:
        return x
    if x is None:
        return y if sign > 0 else -y
    return x + y if sign > 0 else x - y


def combine(coefficients, blocks):
    """The sum of `c * block`, for blocks held as (real, imaginary)."""
    re = im = None
    for c, (x, y) in zip(coefficients, blocks):
        re = plus(plus(re, x, c.real), y, -c.imag)
        im = plus(plus(im, y, c.real), x, c.imag)
    return re, im


def times(a, b):
    """One multiplication of complex blocks."""
    return a[0] @ b[0] - a[1] @ b[1], a[0] @ b[1] + a[1] @ b[0]


def is_the_product(f, **args):
    """Every block of the output is a row of `A` times a column of `B`."""
    Ar, Ai, Br, Bi = args.values()
    C, claims = opaque(f)(Ar, Ai, Br, Bi), []
    for i in range(4):
        for k in range(4):
            re = sum(Ar[i][j] @ Br[j][k] - Ai[i][j] @ Bi[j][k] for j in range(4))
            im = sum(Ar[i][j] @ Bi[j][k] + Ai[i][j] @ Br[j][k] for j in range(4))
            claims += [eq(C[4 * i + k], re), eq(C[16 + 4 * i + k], im)]
    return and_(*claims)


A, B = (4, 4, "n", "m"), (4, 4, "m", "p")


@noether.prove(
    Custom(name="is_the_product", build=is_the_product),
    shapes={"Ar": A, "Ai": A, "Br": B, "Bi": B},
)
def multiply_4x4(Ar, Ai, Br, Bi):
    """`A @ B` for 4x4 matrices of complex blocks: the 16 real parts, then the 16 imaginary ones."""
    a = [(Ar[i][j], Ai[i][j]) for i in range(4) for j in range(4)]
    b = [(Br[i][j], Bi[i][j]) for i in range(4) for j in range(4)]
    m = [times(combine(u, a), combine(v, b)) for u, v, _ in PRODUCTS]
    out = [combine([w[k] for _, _, w in PRODUCTS], m) for k in range(16)]
    return jnp.concatenate([re[None] for re, _ in out] + [im[None] for _, im in out]) / 8.0

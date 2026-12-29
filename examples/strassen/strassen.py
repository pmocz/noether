"""Strassen's 1969 way to multiply 2x2 matrices with 7 multiplications instead of 8.

The theorem says that it gives the same answer as ordinary matrix multiplication, when the entries
are themselves matrices of any size. So the method can be used on its own 7 products: twice makes
49 multiplications for a 4x4 matrix, the count that `examples/alphaevolve` improves on by one, for
complex matrices.
"""

import noether
from noether import Custom, eq
from noether.spec.prop import and_


def same_as_matmul(f, A, B):
    """Every block of the output is a row of `A` times a column of `B`."""
    C = f(A, B)
    return and_(
        *[
            eq(C[2 * i + k], sum(A[i][j] @ B[j][k] for j in range(2)))
            for i in range(2)
            for k in range(2)
        ]
    )


@noether.prove(
    Custom(name="same_as_matmul", build=same_as_matmul),
    shapes={"A": (2, 2, "n", "m"), "B": (2, 2, "m", "p")},
)
def strassen(A, B):
    """The four blocks of `A @ B`, row by row."""
    a, b, c, d = A[0][0], A[0][1], A[1][0], A[1][1]
    e, f, g, h = B[0][0], B[0][1], B[1][0], B[1][1]

    m1 = (a + d) @ (e + h)
    m2 = (c + d) @ e
    m3 = a @ (f - h)
    m4 = d @ (g - e)
    m5 = (a + b) @ h
    m6 = (c - a) @ (e + f)
    m7 = (b - d) @ (g + h)

    return m1 + m4 - m5 + m7, m3 + m5, m2 + m4, m1 - m2 + m3 + m6

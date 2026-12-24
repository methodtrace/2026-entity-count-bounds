"""Exact checks of the partial histogram theorem. Run without -O.

A positive entry denotes a marked fragment. A negative entry denotes an
unmarked one. The first check constructs the enlarged rows themselves. The
second tests containment of the entire row hull by a separate facet calculation
using the full set of configurations. Both checks use the standard library.
"""

from fractions import Fraction as F
from check_hull import facets


def configurations(n):
    if not n:
        yield ()
    for s in range(1, n + 1):
        for rest in configurations(n - s):
            yield (s,) + rest
            yield (-s,) + rest


def point(row):
    x = sum(s for s in row if s > 0)
    S = sum(s * s - abs(s) for s in row)
    y = sum(s > 0 for s in row)
    return x, S, y


def transport(t, row):
    """Turn t identical size-t rows into t-1 larger rows and a singleton."""
    x, S, y = point(row)
    singleton = int(x == t)
    added = []
    if x > y:
        smallest = min(s for s in row if s > 0)
        i = row.index(smallest)
        enlarged = row[:i] + (smallest + 1,) + row[i + 1:]
        added += [enlarged] * (x - y)
    added += [row + (1,)] * (y - singleton)
    added += [row + (-1,)] * (t - 1 - len(added))
    assert len(added) == t - 1
    assert all(sum(map(abs, r)) == t + 1 for r in added)
    # The inputs have aggregate normalized excess t*S/t = S.
    X, cost, Y = map(sum, zip(*(point(r) for r in added)))
    assert X + singleton == t * x and Y + singleton == t * y
    assert cost <= (t + 1) * S


def containment(t, M, p, planes):
    """Replace M-1 size-t rows by A singletons and B size-M rows.

    Check that x, excess and y can all be preserved exactly. By linearity
    the result adds over arbitrary free size frequencies, leaving any fixed
    frequencies unchanged. The singleton mark mass z is the only unknown.
    """
    x, S, y = p
    A, B = M - t, t - 1
    assert A + B == M - 1 and A + M * B == t * (M - 1)
    X, U, Y = (M - 1) * x, F(M * (M - 1) * S, t), (M - 1) * y
    # (X-z,U,Y-z)/B must lie in the size-M hull, in coordinates (x,S,y).
    # Its projection is the rectangle from the intact and split corner rows.
    lo, hi = max(0, X - M * B), min(A, X)
    assert 0 <= U <= B * M * (M - 1)
    for a, b, c, h in planes:
        rhs = a * X + b * U + c * Y - B * h
        if a + c > 0:
            hi = min(hi, rhs / (a + c))
        elif a + c < 0:
            lo = max(lo, rhs / (a + c))
        else:
            assert rhs >= 0
    assert lo <= hi, (t, M, p, lo, hi)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    points = {}
    count = 0
    for t in range(2, 11):
        points[t] = set()
        for row in configurations(t):
            transport(t, row)
            points[t].add(point(row))
            count += 1
    assert count == sum(2 * 3 ** (t - 1) for t in points)
    print("Checked one-step transport on", count, "marked compositions for sizes 2 to 10.")
    checked = 0
    for M in range(3, 8):
        vertices = points[M]
        corners = {(x, S) for x in (0, M) for S in (0, M * (M - 1))}
        assert corners <= {(x, S) for x, S, _ in vertices}
        planes, lower, upper = facets(vertices, M)
        assert lower and upper
        for t in range(2, M):
            for p in points[t]:
                containment(t, M, p, planes)
                checked += 1
    print("Checked", checked, "row points against full completion hulls for maxima 3 to 7.")

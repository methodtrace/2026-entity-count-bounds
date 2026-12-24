"""Independent rational check of the B-cubed row hull. Python 3, standard library only.

An ordered composition of t with a binary label on every part is one row.
Permuting the records within its parts does not affect any coordinates.
Use integer coordinates (x,S,y): marked mass, sum s(s-1) over *all* parts,
and number of marks. At a common size d these become Q=x/d, R=(S+d)/d²,
and K/N=y after averaging. No LP solver or code used for the tables is imported.

The compressed hull projects onto a rectangle. For d>=2 it has dimension 3.
Each nonvertical facet thus passes through a triple whose projections are
noncollinear. We recover every such plane by determinants, orient it against
all compressed points, and test every labeled composition against that system.
Vertical facets are covered by checking membership in the projection rectangle.
We check the other inclusion by observing every compressed point in the enumeration.
"""

from fractions import Fraction as F
from itertools import combinations


def rows(n):
    """Every ordered positive partition of n, with every binary marking."""
    if not n:
        yield 0, 0, 0
    for s in range(1, n + 1):
        for x, S, y in rows(n - s):
            S += s * (s - 1)
            yield x, S, y
            yield x + s, S, y + 1


def small(d):
    # Neither an intact row nor a shattered one has a mark in the first two points.
    pts = {(0, 0, 0), (0, d * (d - 1), 0)}
    for k in range(1, d + 1):
        m, r = divmod(d, k)
        pts.add((k * m, m * k * (k - 1), m))  # m marked k's, rest single
        pts.add((d, (k - r) * m * (m - 1) + r * (m + 1) * m, k))  # k balanced, all marked
    return pts


def facets(pts, d):
    """Integer normals (a,b,c,h) for a*x + b*S + c*y >= h."""
    planes = set()
    for (x, S, y), (v, T, z), (w, U, u) in combinations(sorted(pts), 3):
        a = (T - S) * (u - y) - (z - y) * (U - S)
        b = (z - y) * (w - x) - (v - x) * (u - y)
        c = (v - x) * (U - S) - (T - S) * (w - x)
        if not c:
            continue
        h = a * x + b * S + c * y
        gaps = [a * X + b * V + c * Y - h for X, V, Y in pts]
        assert max(gaps) > min(gaps)  # full dimension
        if min(gaps) == 0:
            planes.add((a, b, c, h))
        if max(gaps) == 0:
            planes.add((-a, -b, -c, -h))

    def in_scores(sign):
        # Substitute x=dQ, S=d²R-d, solve for y.
        return {
            (F(h + b * d, c), F(-a * d, c), F(-b * d * d, c))
            for a, b, c, h in planes
            if sign * c > 0
        }

    return planes, in_scores(1), in_scores(-1)


def formula(d):
    """Predicted lower planes, expressed as a + bQ + cR."""
    predicted = {(F(0), F(1), F(0))}
    for k in range(1, d):
        m, rem = divmod(d, k)
        h = k * (k + 1)
        predicted.add((F(d, h), F(2 * k * d, h), F(-d * d, h)))
        if rem:
            q, r = divmod(d, m + 1)
            L = (m + 1 - r) * (k - q) * (k + 1 - q) + r * (k - q - 1) * (k - q)
            assert 0 < L < h
            predicted.add((F(d - m * L, h - L), F(2 * k * d, h - L), F(-d * d, h - L)))
    assert len(predicted) == 2 * d - sum(d % k == 0 for k in range(1, d + 1))
    return predicted


def check(d):
    pts = small(d)
    top = d * (d - 1)
    assert len(pts) <= 2 * d + 2
    assert {(x, S) for x in (0, d) for S in (0, top)} <= {(x, S) for x, S, y in pts}
    planes, lower, upper = facets(pts, d)
    if d >= 2:
        assert upper == {(0, d, 0), (d, 1, -d)}
        assert lower == formula(d)
    raw, samples = set(), 0
    for x, S, y in rows(d):
        samples += 1
        raw.add((x, S, y))
        assert 0 <= x <= d and 0 <= S <= top
        assert all(a * x + b * S + c * y >= h for a, b, c, h in planes)
    assert samples == 2 * 3 ** (d - 1)
    assert pts <= raw
    if d == 1:
        assert raw == pts == {(0, 0, 0), (1, 0, 1)}
    print(
        f"d={d:2}  labeled rows={samples:5}  distinct points={len(raw):3}  "
        f"compressed={len(pts):2}  lower={len(lower):2}  upper={len(upper)}"
    )
    if 2 <= d <= 5:
        for a, b, c in sorted(lower, key=lambda p: (p[1], -p[2])):
            print(f"    {a!s:>5}  {b!s:>5}  {c!s:>6}")
    return samples


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions are required. Run Python without -O.")
    print("Lower planes for d=2..5 are listed as a, b, c for y >= a + bQ + cR.")
    print("At d=1 the hull is a segment, y=Q with R=1.")
    total = sum(check(d) for d in range(1, 11))
    print(f"Verified both hull inclusions on {total} labeled rows across ten sizes.")
    for d in range(11, 31):
        assert facets(small(d), d)[1] == formula(d)
    print("The closed formula matches every lower facet of the compressed hull for d=2..30.")

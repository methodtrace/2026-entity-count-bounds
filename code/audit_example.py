"""Certificates for two matched per-tail comparisons in the audit projection.

Run python3 code/audit_example.py with just Python's standard library. Add
--compare to check the numerical routines too. Uniform entity sampling with
replacement and L=2. Match every tail at .05/8, then also check the direct
procedure at .05/4 per tail so both procedures spend .05 overall.
The endpoints apply to the real-valued projected set in the audit, which uses
L for the supports and structural count bound. The row hull can still include
parts larger than L. The certificates concern projected confidence limits.

An observation is (size T, credit W, precision loss A, recall loss B) with
a separate number of occurrences in the sample. The first case isolates
a gain from the loss band using totals alone. The second isolates a gain
from frequencies when the largest reported size M is already available.
"""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as F
from math import prod

from check_hull import rows


def bracket(observations, endpoint, orientation, inverse_delta=160):
    """Exact inversion for Gamma=1 on a grid. Shift or reflect the support to zero."""
    scale = 6 * 10**10
    counts = Counter()
    for x, n in observations:
        a = (x - endpoint) * orientation * scale
        assert a >= 0 and int(a) == a
        counts[int(a)] += n
    n = sum(counts.values())
    J = (n - 1).bit_length()
    lo, hi = 0, max(counts)

    def reject(m):
        # Multiply the mixture by (J+1)*(2**J*m)**n. All arithmetic is integral.
        numerator = 0
        for j in range(J + 1):
            z = ((1 << j) - 1) * m
            numerator += prod((z + x) ** c for x, c in counts.items()) << ((J - j) * n)
        return numerator >= (J + 1) * inverse_delta * ((1 << J) * m) ** n

    # At the largest observation each factor is at most one. If hi=0 the
    # lower limit is exactly the support endpoint by definition.
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if reject(mid):
            lo = mid
        else:
            hi = mid
    return sorted(endpoint + orientation * F(t, scale) for t in (lo, hi))


def boxes(sample, M, inverse_delta=160):
    """Widen and narrow every feature band to enclose the exact projection."""
    outer, inner = [], []
    for i, (a, b) in enumerate([(1, 2), (F(1, M), 2), (0, 2), (0, 1)]):
        observations = [(x[i], n) for x, n in sample]
        l0, l1 = bracket(observations, a, 1, inverse_delta)
        u0, u1 = bracket(observations, b, -1, inverse_delta)
        assert l0 <= l1 <= u0 <= u1
        outer.append((l0, u1))
        inner.append((l1, u0))
    return outer, inner


def direct(box, D, K):
    (t, T), (w, W) = box[:2]
    return max(F(D, 2), D / T, K / W), min(D, D / t, K / w)


def triples(box):
    """500 blocks. Report ab|c and use truth ac|b. Each entity loses 1/2 in A."""
    D, K = 1500, 1000
    (t, T), _, (a, A), (b, B) = box
    lo, hi = direct(box, D, K)
    assert lo == D / T and hi == D / t
    assert (b, B) == (t - 1, T - 1)
    assert F("0.49271135") < a < F("0.49271136")
    # Total A <= D-K bounds the upper endpoint. Both ends are feasible:
    # split all rows into singletons and mark all of them in a fraction Y/D
    # of rows of each size. Total A=D-K, total B=D-Y and total marks=Y.
    cut = (D - K) / a
    assert (D - K) / A <= lo <= cut <= hi
    assert F(20 * K, 21) <= lo <= K <= cut <= F(20 * K, 19) < hi
    return (lo, hi), (lo, cut)


def histogram(box):
    """499 triples with truth 1+2, plus one size-six cluster with truth 2+2+2."""
    D, K = 1503, 500
    _, _, (a, A), (b, B) = box
    lo, hi = direct(box, D, K)
    assert b == 0
    # Retaining just D,K and the maximum M=6 gives the direct endpoints.
    # At the completion h[1]=1497/5, h[6]=1003/5, mark every part, giving
    # total B=0. To attain either Y, interpolate between two row mixtures:
    # 1 or 6 parts per six (loss Y-K), and 4+1+1 or 3+1+1+1 (loss Y-h[1]).
    # Both give Y marks, and their losses bracket total A=2Y/3.
    h1, h6 = F(1497, 5), F(1003, 5)
    assert h1 + h6 == K and h1 + 6 * h6 == D
    for Y in (lo, hi):
        assert 3 <= (Y - h1) / h6 <= 4
        assert Y - K <= 2 * Y / 3 <= Y - h1 and a <= F(2, 3) <= A

    # Full histogram. Verify the supporting inequality on every labeled row.
    # Summing yields Y >= K + 3*total_A/4 - total_B - 5/4.
    for t, gap in [(3, 0), (6, F(5, 4))]:
        for x, S, y in rows(t):
            loss = t - 1 - F(S, t)
            assert y >= 1 + 3 * loss / 4 - (t - x) - gap
    cut = (K - F(5, 4)) / (1 - 3 * a / 4 + B)
    assert lo < cut < hi
    # Achieve cut by marking 3+3 in the six, splitting p triples as 2+1
    # and leaving the others intact. Unmark a singleton in z of the p rows.
    p, z = 3 * (a * cut - 3) / 4, B * cut
    assert 0 <= z <= p <= 499
    assert 2 + (499 - p) + 2 * p - z == cut
    assert 3 + 4 * p / 3 == a * cut
    # Achieve hi by marking 2+2+2 in the six and 2+1 in each triple,
    # splitting a further u pairs into two marked singletons.
    u = hi - 1001
    assert 0 <= u <= 499
    assert a * hi <= 4 + F(4, 3) * (499 - u) + 2 * u <= A * hi
    return (lo, hi), (cut, hi)


def compare(sample, h, certificates, own_budget):
    """Optional check of the separate floating-point implementation."""
    import numpy as np
    from audit_bounds import _batch
    from audit_histogram import Profile

    D, K, M = sum(t * v for t, v in h.items()), sum(h.values()), max(h)
    x = np.array([r for r, _ in sample], dtype=float)
    c = np.array([[n for _, n in sample]])
    # Index 0 is the T,W interval. Index 1 is the full joint projection.
    # Score and maximum-only projections match index 1 for the first
    # population and index 0 for the second, as established above.
    coarse = 1 if M == 2 else 0
    mass = (D - K) / (M - 1)
    for released, full in [({1: K - mass, M: mass}, coarse), (h, 1)]:
        result = _batch(x, c, D, K, 2, M, 1, 0.05, Profile(released))
        for k, estimate in enumerate(result["direct"]):
            ends = [v[k] for v in own_budget]
            assert min(ends) - 1e-7 <= estimate[0] <= max(ends) + 1e-7
        for key, j in [("without_scores", 0), ("joint", coarse), ("joint_hist", full)]:
            for k, estimate in enumerate(result[key]):
                ends = [v[j][k] for v in certificates]
                assert min(ends) - 1e-7 <= estimate[0] <= max(ends) + 1e-7


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    half, third = F(1, 2), F(1, 3)
    first = [((2, 3 * half, half, 1), 238), ((1, half, half, 0), 262)]
    second = [
        ((1, third, 2 * third, 0), 499),
        ((2, 2 * third, 2 * third, 0), 499),
        ((2, third, 4 * third, 0), 2),
    ]
    for test, sample, h, expected, own in [
        (triples, first, {1: 500, 2: 500},
         ["960.22", "1077.80", "960.22", "1014.79"], ["963.24", "1074.22"]),
        (histogram, second, {3: 499, 6: 1},
         ["962.62", "1042.50", "977.12", "1042.50"], ["964.45", "1040.32"]),
    ]:
        D, K = sum(t * v for t, v in h.items()), sum(h.values())
        own_budget = [direct(box, D, K) for box in boxes(sample, max(h), 80)]
        certificates = [test(box) for box in boxes(sample, max(h))]
        for pair, values in zip(own_budget, certificates, strict=True):
            for q, text in zip(pair + values[0] + values[1], own + expected, strict=True):
                assert abs(q - F(text)) < F(1, 200)
            lo, hi = pair
            left, right = values[1]
            assert right - left < hi - lo
            if test is triples:
                assert left < lo and right <= F(20 * K, 19) < hi
            else:
                assert lo < left and hi < right
        print(test.__name__, "direct at .05/4", *own, "matched direct and joint at .05/8", *expected)
        if args.compare:
            compare(sample, h, certificates, own_budget)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    main()

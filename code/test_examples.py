"""Small complete checks of the motivating examples and confidence procedure."""

from collections import Counter
from fractions import Fraction as F
from itertools import product
import numpy as np
from frontier import solve, baseline
from audit_bounds import interval, _bands
from check_hull import formula
from simplex import Program
from experiment import scores


def examples():
    for labels, n in [("AABBCCDEDEDE", 5), ("AAAAAABCDEFG", 7)]:
        assert len(labels) == 12 and len(set(labels)) == n
        c = Counter((i // 2, x) for i, x in enumerate(labels))
        rows = [[1, [(v, 2) for (j, w), v in c.items() if x == w]] for x in set(labels)]
        assert scores({"clusters": {2: 6}, "patterns": rows}) == (F(3, 4), F(2, 3))
    assert solve({1: 3, 2: 1}, 1, "3/5")[:2] == (2, 3)
    assert solve({1: 2, 3: 1}, 1, "4/5")[1] == F(8, 3)
    assert baseline(5, 3, 1, "4/5")[1] == 3
    assert solve({2: 6}, F(3, 4), F(2, 3))[:2] == (5, 7)
    assert solve({1: 598, 2: 109, 3: 8, 4: 2, 7: 1, 9: 1}, F(52001, 54432), F(863, 864))[:2] == (
        F(46957, 63), F(15907, 21)
    )
    assert baseline(6, 2, F(1, 3), F(1, 2)) == (3, 3)
    assert solve({1: 23}, 1, 1)[:2] == (23, 23)
    assert solve({3: 10}, 1, 1)[:2] == (10, 10)
    assert solve({3: 10}, F(1, 3), F(1, 2))[:2] == (15, 15)
    for d in range(2, 11):
        planes = formula(d)
        for i, j in product(range(1, 6), range(6)):
            q, r = F(i, 5), F(1, d) + F(j, 5) * F(d - 1, d)
            a, b, _ = solve({d: 1}, q, r, inverse=False)
            assert a == max(u + v * q + w * r for u, v, w in planes)
            assert b == min(d * q, q + d * (1 - r))
    print("Opening, Restaurant, boundary cases and 270 equal-size LP comparisons passed.")


def inference():
    lo, hi = interval([[2, 1, 0, 0]] * 100, 2000, 1000, 8, 2, hist={2: 1000}, method="joint_hist")
    assert lo < 1000 < hi
    # Exact binomial probabilities, numerical inversion. Check both extreme tilts.
    from math import comb

    failures = []
    for n in (5, 20, 100):
        counts = np.array([[n - j, j] for j in range(n + 1)])
        for G in (1, 2, 5):
            l, u = _bands(np.array([0.0, 1.0]), counts, 0, 1, G, [0.025])[0]
            for k in range(1, 20):
                mu = F(k, 20)
                for w in (F(1, G), F(1), F(G)):
                    q = mu * w / (1 - mu + mu * w)
                    err = sum(
                        comb(n, j) * q**j * (1 - q) ** (n - j)
                        for j in range(n + 1)
                        if l[j] > float(mu) + 1.0e-10 or u[j] < float(mu) - 1.0e-10
                    )
                    failures.append(err)
    assert max(failures) <= F(1, 20)
    print(
        "Unit credit and",
        len(failures),
        "binary sampling checks passed. Maximum noncoverage",
        float(max(failures)),
    )


def ambiguity():
    for L in range(2, 21):
        # Two probability vectors with the same mean size seen by a record.
        s = np.arange(1.0, L + 1)
        lp = Program(2, 1, [1, 1, 0])
        lp.add([0] * L + [1] * L, np.r_[-1 / s, 1 / s], [np.r_[s, -s]])
        lp.optimize()
        gap = -sum(float(lp.cost[j] * w) for j, w in zip(lp.basis, lp.x) if j >= 0)
        assert abs(gap - max((x - 1) * (L - x) / (L * x) for x in s)) < 1e-8
    print("Worst pairwise ambiguity verified against linear programs for 2 through 20.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    examples()
    inference()
    ambiguity()

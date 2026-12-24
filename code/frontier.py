"""Sharp record-weighted B-cubed count intervals. Only a size histogram and two
scores enter solve(). Frequencies may be absolute counts or relative weights.
simplex.py proposes a basis and finishes it in rational arithmetic. Rational
primal and dual witnesses must close exactly before a result is returned. Prefer Fractions or decimal strings.
"""

from fractions import Fraction as F
from functools import lru_cache
from math import lcm
import numpy as np
from simplex import Program, finish


def types(t):
    """Return (marked mass x, unnormalized excess S, marks y) for the lower hull."""
    yield (0, 0, 0)
    for k in range(1, t + 1):
        m, r = divmod(t, k)
        yield (m * k, m * k * (k - 1), m)
        if r:
            yield (t, k * m * (m - 1) + 2 * r * m, k)


def as_fraction(x):
    return x if isinstance(x, F) else F(str(x))


@lru_cache(None)
def table(t):
    """Integer arrays of the points for one size."""
    return tuple(np.array(v, dtype=np.int64) for v in zip(*types(t)))


def lower(h, X, E):
    """Minimize marks at marked mass X and excess at most E. All output is exact."""
    order = list(h)
    parts = [table(t) for t in order]
    block = np.repeat(np.arange(len(order)), [len(p[0]) for p in parts])
    x, s, y = (np.concatenate([p[i] for p in parts]) for i in range(3))
    size = np.array(order, dtype=np.int64)[block]
    n = len(x)
    start = np.cumsum([0] + [len(p[0]) for p in parts])
    rhs = [*h.values(), X, E]
    scale = float(sum(h.values()))
    # The last column is the slack in the excess constraint.
    lp = Program(len(order), 2, [float(v) / scale for v in rhs])
    lp.add(np.r_[block, -1], np.r_[y, 0], [np.r_[x, 0], np.r_[s / size, 1.0]])
    lp.optimize()

    def column(j):
        if j == n:
            return -1, 0, [0, 1]
        t = order[block[j]]
        return int(block[j]), int(y[j]), [int(x[j]), F(int(s[j]), t)]

    def improve(lead, ab):
        """Exact pricing in integers. Return the first column with a negative cost."""
        a, b = ab
        if b > 0:
            return n
        den = lcm(a.denominator, b.denominator)
        A, B = int(a * den), int(b * den)
        for i, t in enumerate(order):
            c = lead[i] * den * t
            xs, ss, ys = parts[i]
            if max(abs(A), abs(B), den) * t < 2**31 and t < 2**15:
                v = (den * ys - A * xs) * t - B * ss
                j = int(v.argmin())
                low = int(v[j])
            else:
                v = [(den * q - A * p) * t - B * r for p, r, q in zip(*map(np.ndarray.tolist, parts[i]))]
                low = min(v)
                j = v.index(low)
            if low < c:
                return int(start[i]) + j
        return None

    basis, weights, lead, (a, b) = finish(lp.basis, column, rhs, len(order), improve)
    value = a * X + b * E + sum(h[t] * c for t, c in zip(order, lead))
    rows, x0, e0, y0 = [], F(0), F(0), F(0)
    for j, w in zip(basis, weights):
        if w and j != n:
            t, p, q, r = order[block[j]], int(x[j]), int(s[j]), int(y[j])
            rows.append([t, p, q, r, w])
            x0, e0, y0 = x0 + p * w, e0 + F(q, t) * w, y0 + r * w
    if not (x0 == X and e0 <= E and y0 == value):
        raise ArithmeticError("Exact primal and dual failed to meet")
    rows = [[*r[:4], str(r[4])] for r in sorted(rows)]
    return value, dict(a=str(a), b=str(b), excess=str(e0), value=str(value), rows=rows)


def solve(hist, precision, recall, *, inverse=True):
    """Counts on the histogram's scale, plus exact lower certificate.
    inverse=True: predicted size frequencies in, interval for N out.
    inverse=False: true size frequencies in, interval for K out.
    The result refers to the closure under common replication, not an
    integer optimization on one particular file.
    """
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    h = {int(t): as_fraction(v) for t, v in sorted(hist.items(), key=lambda e: int(e[0]))}
    if not h or min(h) < 1 or min(h.values()) <= 0:
        raise ValueError("Use positive integer sizes with positive weights")
    D = sum(t * v for t, v in h.items())
    H = sum(h.values())
    q, r = map(as_fraction, (precision, recall))
    if not inverse:
        q, r = r, q
    if not (0 < r <= 1 and H / D <= q <= 1):
        raise ValueError("Scores are outside the feasible rectangle")
    X, E = D * r, D * q - H
    lo, cert = lower(h, X, E)
    left, B = X, F(0)
    for t, w in h.items():
        take = min(left, t * w)
        B += take / t
        left -= take
    hi = min(X, B + D * (1 - q))
    assert lo <= hi and left == 0
    return lo, hi, cert


def baseline(D, K, Q, R):
    """Sharp endpoints per file scale for K,D and the scores alone."""
    Q, R = map(as_fraction, (Q, R))
    if not (0 < K <= D and K <= D * Q <= D and 0 < R <= 1):
        raise ValueError("inconsistent counts or scores")
    if D * Q == K:
        return D * R, D * R
    return max(F(0), K - D * (1 - R)), min(D * R, K + D * (1 - Q))


if __name__ == "__main__":
    print("Three-record clusters, Q=.95 and R=.94. Interval for N/K:")
    print(solve({3: 1}, ".95", ".94")[:2])

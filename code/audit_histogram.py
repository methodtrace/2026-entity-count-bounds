"""Project simultaneous confidence bands through the predicted-size hull.

For a fixed histogram the attainable totals (N, sum A, sum B) form a convex
polytope. Its vertices come from choosing the cheapest row type separately for
each size. We keep the vertices found so far and solve every projection over
them, adding a vertex when the prices call for one. The value returned is the
dual bound, so stopping at a tolerance can only widen an interval.
"""

from math import fsum

import numpy as np
from frontier import types
from simplex import Infeasible, Program

TOL = 1e-10


class Profile:
    def __init__(self, hist):
        h = {int(t): v for t, v in sorted(hist.items(), key=lambda e: int(e[0]))}
        self.D = sum(t * v for t, v in h.items())
        self.K = sum(h.values())
        self.sizes = list(h.items())
        rows, self.start = [], []
        for t in h:
            self.start.append(len(rows))
            rows += [(x, s, y) for x, s, y in types(t)]
            rows.append((0, t * (t - 1), 0))  # unmarked intact
        self.rows = rows
        x, s, y = np.array(rows, dtype=float).T
        self.block = np.repeat(np.arange(len(h)), np.diff(self.start + [len(rows)]))
        size = np.array(list(h), dtype=float)[self.block]
        self.weight = np.array([float(v) for v in h.values()])[self.block]
        self.y, self.A, self.B = y, size - 1 - s / size, size - x
        self.pool = np.zeros((0, 3))
        for u in np.vstack((np.eye(3), -np.eye(3))):
            self.vertex(u)

    def vertex(self, u, keep=True):
        """Least value of u.(N, sum A, sum B)/D. Optionally store where it occurs."""
        v = u[0] * self.y
        v = v + u[1] * self.A
        v = v + u[2] * self.B
        low = np.minimum.reduceat(v, self.start)
        value = fsum((low * self.weight[self.start]).tolist()) / self.D
        if keep:
            hit = np.flatnonzero(v == low[self.block])
            first = hit[np.searchsorted(hit, self.start)].tolist()
            n = a = b = 0
            shares = []
            for i, (t, w) in zip(first, self.sizes):
                x, s, y = self.rows[i]
                n, a, b = n + w * y, a + w * (t - 1), b + w * (t - x)
                shares.append(float(w * s) / t)
            total = [float(n), fsum([float(a)] + [-z for z in shares]), float(b)]
            self.pool = np.vstack((self.pool, np.array(total) / self.D))
        return value

    def limits(self, bands, L):
        out = [self._pair(*ends, L) for ends in zip(*bands["A"], *bands["B"])]
        return np.array(out).T

    def _pair(self, a1, a2, b1, b2, L):
        try:
            return [sign * self.D * self._solve(sign, a1, a2, b1, b2, L) for sign in (1.0, -1.0)]
        except Infeasible:
            return [np.inf, -np.inf]

    def _solve(self, sign, a1, a2, b1, b2, L):
        """Minimize sign*N/D subject to a1 N <= A <= a2 N, b1 N <= B <= b2 N, N >= D/L."""
        lp = Program(1, 5, [1, 0, 0, 0, 0, 1 / L])
        eye = [[float(i == j) for j in range(5)] for i in range(5)]
        eye[4][4] = -1.0
        lp.add([-1] * 5, [0.0] * 5, eye)

        def include(points):
            n, a, b = points.T
            lp.add(np.zeros(len(n)), sign * n,
                   [a1 * n - a, a - a2 * n, b1 * n - b, b - b2 * n, n])

        def direction(y, cost):
            u = cost - (y[1] * a1 - y[2] * a2 + y[3] * b1 - y[4] * b2 + y[5])
            return u, y[1] - y[2], y[3] - y[4]

        def more(y, phase_one):
            size = len(self.pool)
            value = self.vertex(direction(y, 0.0 if phase_one else sign))
            if value >= y[0] - TOL:
                self.pool = self.pool[:size]
                return False
            include(self.pool[size:])
            return True

        include(self.pool)
        y = lp.optimize(tol=TOL, feasible=1e-9, more=more)
        # Slack prices of the wrong sign are rounding noise. Remove them, then bound.
        y[1:5] = np.minimum(y[1:5], 0.0)
        y[5] = max(y[5], 0.0)
        return self.vertex(direction(y, sign), keep=False) + y[5] * (1 / L)

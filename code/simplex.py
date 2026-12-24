"""A small linear programming solver that takes the same path on every machine.

The programs in this project share one shape. Minimize cost over x >= 0 where
each column belongs to at most one block, the weights in a block add to a given
number, and a few further equations couple the blocks. optimize() runs the
revised simplex method with single elementwise IEEE operations (no BLAS, no
library sums, ties to the lowest index). finish() then takes the final basis,
solves it in rational arithmetic, checks every reduced cost exactly and pivots
on until none is negative. A floating-point error can only cost extra pivots.
"""

from fractions import Fraction as F

import numpy as np


class Infeasible(ValueError):
    pass


class Program:
    """Columns can be added between calls. Blocks are numbered from zero.

    block[j] is -1 for a column outside every block. coef[i][j] is its entry in
    coupling equation i. rhs lists the block totals and then the couplings.
    """

    def __init__(self, nblock, ncoup, rhs):
        self.nb, self.k = nblock, ncoup
        self.rhs = np.array([float(v) for v in rhs])
        assert len(self.rhs) == nblock + ncoup
        self.sign = np.where(self.rhs < 0, -1.0, 1.0)
        self.block = np.zeros(0, dtype=np.int64)
        self.cost = np.zeros(0)
        self.coef = [np.zeros(0) for _ in range(ncoup)]
        self.restart()

    def restart(self):
        """Artificial basis. Artificial j has number -1-j."""
        m = self.nb + self.k
        self.inv = np.diag(self.sign)
        self.x = self.rhs * self.sign
        self.basis = [-1 - i for i in range(m)]

    def add(self, block, cost, coef):
        """Append columns. All arguments are arrays of equal length."""
        self.block = np.concatenate([self.block, np.asarray(block, dtype=np.int64)])
        self.cost = np.concatenate([self.cost, np.asarray(cost, dtype=float)])
        self.coef = [np.concatenate([a, np.asarray(b, dtype=float)])
                     for a, b in zip(self.coef, coef, strict=True)]

    def prices(self, cost, artificial):
        y = np.zeros(self.nb + self.k)
        for i, j in enumerate(self.basis):
            c = artificial if j < 0 else cost[j]
            if c:
                y = y + self.inv[i] * float(c)
        return y

    def reduced(self, y, cost):
        padded = np.concatenate([y[: self.nb], [0.0]])  # block -1 reads the final zero
        d = cost - padded[self.block]
        for i in range(self.k):
            d = d - self.coef[i] * y[self.nb + i]
        return d

    def direction(self, j):
        b = self.block[j]
        w = self.inv[:, b] if b >= 0 else np.zeros(self.nb + self.k)
        for i in range(self.k):
            a = self.coef[i][j]
            if a:
                w = w + self.inv[:, self.nb + i] * a
        return w

    def pivot(self, j, w, r):
        step = self.x[r] / w[r]
        row = self.inv[r] / w[r]
        self.inv = self.inv - np.multiply.outer(w, row)
        self.inv[r] = row
        self.x = self.x - w * step
        self.x = np.where(self.x < 0.0, 0.0, self.x)
        self.x[r] = step
        self.basis[r] = j

    def _run(self, cost, artificial, tol, more):
        stalled = 0
        for _ in range(20000):
            y = self.prices(cost, artificial)
            d = self.reduced(y, cost)
            # After a long degenerate stretch use the first eligible column.
            j = int(np.argmax(d < -tol)) if stalled > 200 else int(np.argmin(d))
            if d[j] >= -tol:
                if more is None or not more(y, bool(artificial)):
                    return y
                cost = self.cost if not artificial else np.zeros(len(self.cost))
                continue
            w = self.direction(j)
            ok = w > 1e-9
            if not artificial:
                # A leftover artificial stays at zero, so it leaves first.
                dead = [i for i, b in enumerate(self.basis) if b < 0 and abs(w[i]) > 1e-9]
                if dead:
                    self.pivot(j, w, dead[0])
                    continue
            if not ok.any():
                raise ArithmeticError("Unbounded program")
            ratio = np.where(ok, self.x / np.where(ok, w, 1.0), np.inf)
            low = ratio.min()
            near = ratio <= low + 1e-12
            r = int(np.argmax(np.where(near, w, -1.0)))
            stalled = stalled + 1 if low <= 1e-12 else 0
            self.pivot(j, w, r)
        raise ArithmeticError("Pivot limit reached")

    def optimize(self, tol=1e-9, feasible=1e-7, more=None):
        """Return the prices. more(y, phase_one) can add columns and return True."""
        if any(j < 0 and self.x[i] > feasible for i, j in enumerate(self.basis)):
            self._run(np.zeros(len(self.cost)), 1.0, tol, more)
            if max((float(self.x[i]) for i, j in enumerate(self.basis) if j < 0), default=0) > feasible:
                raise Infeasible("No feasible weights")
        return self._run(self.cost, 0.0, tol, more)


def _solve(a, b):
    """Exact square system by Gauss-Jordan elimination. Entries are Fractions."""
    n = len(a)
    a = [list(row) + list(rhs) for row, rhs in zip(a, b, strict=True)]
    for c in range(n):
        p = next((r for r in range(c, n) if a[r][c]), None)
        if p is None:
            raise ArithmeticError("Singular basis")
        a[c], a[p] = a[p], a[c]
        if a[c][c] != 1:
            v = a[c][c]
            a[c] = [z / v if z else z for z in a[c]]
        for r in range(n):
            v = a[r][c]
            if r != c and v:
                a[r] = [z - v * t if t else z for z, t in zip(a[r], a[c])]
    return [row[n:] for row in a]


def finish(basis, column, rhs, nblock, improve):
    """Exact optimum from a starting basis.

    column(j) returns (block, cost, couplings) in exact numbers. improve(y)
    receives exact prices and returns an entering column number or None.
    Return the basis, its exact weights and the exact prices.
    """
    k = len(rhs) - nblock

    def get(j):
        if j >= 0:
            return column(j)
        i = -1 - j
        return (i, 0, [0] * k) if i < nblock else (-1, 0, [int(i - nblock == c) for c in range(k)])

    basis = list(basis)
    for _ in range(1000):
        cols = [get(j) for j in basis]
        lead = {}
        for i, (b, _, _) in enumerate(cols):
            if b >= 0:
                lead.setdefault(b, i)
        assert len(lead) == nblock
        rest = [i for i in range(len(basis)) if lead.get(cols[i][0]) != i]
        assert len(rest) == k

        def relative(col):
            b, c, a = col
            if b < 0:
                return F(c), [F(v) for v in a]
            _, c0, a0 = cols[lead[b]]
            return F(c - c0), [F(u - v) for u, v in zip(a, a0)]

        rel = [relative(cols[i]) for i in rest]
        left = [F(v) for v in rhs[nblock:]]
        for b, i in lead.items():
            left = [u - rhs[b] * v for u, v in zip(left, cols[i][2])]
        square = [[r[1][i] for r in rel] for i in range(k)]
        eye = [[F(int(i == j)) for j in range(k)] for i in range(k)]
        inverse = _solve(square, eye)

        def spread(vector, start):
            """Weights of all basic columns from the values of the k free ones."""
            z = [sum((u * v for u, v in zip(row, vector) if u and v), F(0)) for row in inverse]
            out = [F(0)] * len(basis)
            for b, i in lead.items():
                out[i] = F(start.get(b, 0))
            for i, v in zip(rest, z):
                out[i] = v
                if cols[i][0] >= 0:
                    out[lead[cols[i][0]]] -= v
            return out

        x = spread(left, {b: rhs[b] for b in lead})
        if min(x) < 0:
            raise ArithmeticError("Starting basis is not feasible")
        y = [sum((r[0] * row[i] for r, row in zip(rel, inverse) if r[0]), F(0)) for i in range(k)]
        lead_price = [None] * nblock
        for b, i in lead.items():
            lead_price[b] = cols[i][1] - sum((u * v for u, v in zip(y, cols[i][2])), F(0))
        j = improve(lead_price, y)
        if j is None:
            if any(v and b < 0 for v, b in zip(x, basis)):
                raise Infeasible("No feasible weights")
            return basis, x, lead_price, y
        new = get(j)
        move = relative(new)[1]
        w = spread(move, {})
        if new[0] >= 0:
            w[lead[new[0]]] += 1
        limit = [(x[i] / w[i], basis[i], i) for i in range(len(basis)) if w[i] > 0]
        limit += [(F(0), basis[i], i) for i in range(len(basis)) if w[i] < 0 and basis[i] < 0]
        if not limit:
            raise ArithmeticError("Unbounded program")
        basis[min(limit)[2]] = j
    raise ArithmeticError("Exact pivot limit reached")

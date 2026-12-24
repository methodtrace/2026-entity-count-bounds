"""Cap on true sizes. Column generation with pricing over all integer partitions.
Inputs are the *reported* histogram and two B3 scores. The hidden distribution
is never needed. Return the exact optimum with a primal plan and dual prices.
"""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from experiment import scores
from outputs import ROOT, load, write
from simplex import Program, finish


def best(t, weights):
    # Maximum additive score partition of t, with a backpointer per total.
    opt = [0] * (t + 1)
    how = [0] * (t + 1)
    smax = len(weights)
    for j in range(1, t + 1):
        q = max(range(min(j, smax)), key=lambda k: weights[k] + opt[j - 1 - k])
        opt[j] = weights[q] + opt[j - 1 - q]
        how[j] = q + 1
    parts = []
    j = t
    while j:
        parts.append(how[j])
        j -= how[j]
    return opt[t], tuple(sorted(parts))


def bounded(hist, Q, R, L):
    """Extremize the number of true entities at exact rational scores.

    Columns are whole rows of a partition of size t into parts. side=1 describes
    a reported cluster, side=-1 a hidden entity. Couplings balance the parts of
    each size and fix the two scores. The returned extremes are exact, with a
    primal plan and prices that meet.
    """
    H = {int(k): int(v) for k, v in sorted(hist.items(), key=lambda e: int(e[0]))}
    D = sum(t * w for t, w in H.items())
    d = min(max(H), L)
    T = list(H)
    b = len(T)
    ix = dict(zip(T, range(b)))
    rhs = [*H.values(), *([0] * d), D * Q, D * R]
    # The floating stage divides all weights by D. The exact stage does not.
    lp = Program(b, d + 2, [float(F(v) / D) for v in rhs])
    cols, known = [], set()

    def add(side, t, parts):
        key = (side, t, parts)
        if key in known:
            return False
        known.add(key)
        cols.append(key)
        block, cost, coef = describe(key)
        lp.add([block], [sign * float(cost)], [[float(v)] for v in coef])
        return True

    def describe(key):
        side, t, parts = key
        coef = [0] * (d + 2)
        for s, f in Counter(parts).items():
            coef[s - 1] = side * f
        coef[d if side == 1 else d + 1] = F(sum(s * s for s in parts), t)
        return (ix[t], 0, coef) if side == 1 else (-1, 1, coef)

    def pricing(lead, y, unit):
        """For every row size return its best partition and its reduced cost."""
        for side, sizes in [(1, T), (-1, range(1, L + 1))]:
            z = y[d] if side == 1 else y[d + 1]
            for t in sizes:
                v, parts = best(t, [side * y[s - 1] + z * (F(s * s, t) if isinstance(z, F) else s * s / t)
                                    for s in range(1, min(d, t) + 1)])
                yield (side, t, parts), (-v - lead[ix[t]] if side == 1 else unit - v)

    def more(y, phase_one):
        y = [float(v) for v in y]
        fresh = [key for key, gap in pricing(y[:b], y[b:], 0.0 if phase_one else float(sign))
                 if gap < -1e-9]
        return any([add(*key) for key in fresh])

    results = []
    for sign in [1, -1]:
        cols.clear()
        known.clear()
        lp = Program(b, d + 2, [float(F(v) / D) for v in rhs])
        for side, sizes in [(1, T), (-1, range(1, L + 1))]:
            for t in sizes:
                for j in sorted({1, min(d, t), min(2, t, d), min(3, t, d), min(5, t, d)}):
                    add(side, t, tuple(sorted((j,) * (t // j) + (1,) * (t % j))))
        lp.optimize(more=more)

        def column(j):
            block, cost, coef = describe(cols[j])
            return block, sign * cost, coef

        def improve(lead, y):
            for key, gap in pricing(lead, y, F(sign)):
                if gap < 0:
                    if key not in known:
                        known.add(key)
                        cols.append(key)
                    return cols.index(key)
            return None

        basis, weights, lead, y = finish(lp.basis, column, rhs, b, improve)
        plan = sorted([[side, t, list(parts), w] for (side, t, parts), w in
                       ((cols[j], w) for j, w in zip(basis, weights) if w)], key=lambda r: r[:3])
        primal = sum((r[3] for r in plan if r[0] < 0), F(0))
        dual = y[d] * D * Q + y[d + 1] * D * R + sum(H[t] * lead[ix[t]] for t in T)
        assert sign * primal == dual
        results.append(dict(sign=sign, plan=[[*r[:3], str(r[3])] for r in plan],
                            primal=str(primal), outer=str(sign * dual), prices=[str(v) for v in y]))
    return results


def one(task):
    from audit_simulation import CAPS

    name, group = task

    def quality(g):
        q, r = scores(g)
        return 2 * q * r / (q + r)

    g = max(group["graphs"], key=quality)
    Q, R = scores(g)
    h, L = g["clusters"], CAPS[name]
    result = bounded(h, Q, R, L)
    ref = sum(group["truth"].values())
    low, high = [F(z["outer"]) for z in result]
    assert 0 < low <= ref <= high
    line = f"{name} {g['method']} {g['cut']} L={L} {float(low)} {ref} {float(high)}"
    return line, dict(data=name, method=g["method"], cut=g["cut"], L=L, reported=sum(h.values()),
                      reference=ref, h=h, Q=str(Q), R=str(R), results=result)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    with ProcessPoolExecutor() as pool:
        done = list(pool.map(one, load("histograms.json").items()))
    for line, _ in done:
        print(line)
    write(ROOT / "capped.json", json.dumps([run for _, run in done], indent=1) + "\n")

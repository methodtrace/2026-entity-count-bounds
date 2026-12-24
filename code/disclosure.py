"""Exact replication bounds from totals, maximum and fixed interior frequencies."""
from fractions import Fraction as F
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import json
from experiment import scores, quant
from frontier import solve
from outputs import ROOT, load, write


def complete(D, K, M, cells):
    """Counts can be per copy. A missing key below M means undisclosed."""
    if not (0 < K <= D and M >= 1) or any(
        t < 2 or n < 0 or (t > M and n) for t, n in cells.items()
    ):
        raise ValueError("Check totals, maximum and frequencies")
    top, cells = cells.get(M), {t: n for t, n in cells.items() if t < M}
    if M == 1:
        if D != K:
            raise ValueError("All rows must be singletons")
        return {1: K}
    k = K - sum(cells.values())
    d = D - sum(t*n for t, n in cells.items())
    nM = F(d-k, M-1)
    if not 0 < nM <= k or top not in (None, nM):
        raise ValueError("Inconsistent residual totals or missing maximum")
    h = {**cells, 1: k-nM, M: nM}
    return {t: n for t, n in h.items() if n}


@lru_cache(None)
def release(items, q, r):
    h = dict(items)
    K = sum(h.values())
    D = sum(t*n for t, n in items)
    q0, q1 = quant(q)
    r0, r1 = quant(r)
    q0 = max(q0, F(K, D))
    _, hi, cert = solve(h, q, r)
    _, _, rc = solve(h, q1, r0)
    _, rh, _ = solve(h, q0, r1)
    return dict(exact=cert, upper=str(hi), rounded_lower=rc, rounded_upper=str(rh))


def one(g):
    h = {int(t): n for t, n in g['clusters'].items()}
    D = sum(t*n for t, n in h.items())
    K, M = sum(h.values()), max(h)
    q, r = scores(g)
    row = {}
    for key, limit in [('maximum', 1), ('compact', 10)]:
        cells = {t: h.get(t, 0) for t in range(2, min(limit+1, M))}
        hist = complete(D, K, M, cells)
        row[key] = release(tuple(sorted(hist.items())), q, r)
    return row


def run():
    graphs = [g for group in load('histograms.json').values() for g in group['graphs']]
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(one, graphs, chunksize=4))
    write(ROOT / 'disclosures.jsonl',
          ''.join(json.dumps(dict(row=i, **row)) + '\n' for i, row in enumerate(rows, 1)))
    print('Solved', len(rows), 'settings at two disclosure levels.')


if __name__ == '__main__':
    run()

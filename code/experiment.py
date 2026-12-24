"""Recompute two rational B3 scores from fragment totals. Hide truth from solve()."""

from fractions import Fraction as F
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from frontier import solve, baseline
from outputs import ROOT, load, table, write


def scores(g):
    qty = Counter()
    den = Counter()
    for freq, pattern in g["patterns"]:
        t = sum(s for s, k in pattern)
        for s, k in pattern:
            qty[k] += freq * s * s
            den[t] += freq * s * s
    D = sum(int(t) * c for t, c in g["clusters"].items())
    return tuple(sum(F(f, t * D) for t, f in v.items()) for v in [qty, den])


def quant(x, b=1000):
    a = int(b * x + F(1, 2))
    return max(0, F(2 * a - 1, 2 * b)), min(1, F(2 * a + 1, 2 * b))


def one(task):
    name, truth, g = task
    h = g["clusters"]
    K = sum(h.values())
    D = sum(int(t) * c for t, c in h.items())
    Q, R = scores(g)
    lo, hi = baseline(D, K, Q, R)
    a, b, c = solve(h, Q, R)
    assert lo <= a <= b <= hi
    q0, q1 = quant(Q)
    r0, r1 = quant(R)
    q0 = max(q0, F(K, D))
    assert r0 > 0
    ra, _, ca = solve(h, q1, r0)
    _, rb, cb = solve(h, q0, r1)
    assert ra <= a <= b <= rb
    # Only here use the actual entity count and the oracle size law.
    N = sum(truth.values())
    assert a <= N <= b
    lowK, highK, ck = solve(truth, Q, R, inverse=False)
    assert lowK <= K <= highK
    rec = dict(
        data=name,
        method=g["method"],
        cut=g["cut"],
        D=D,
        K=K,
        N=N,
        M=max(map(int, h)),
        Q=float(Q),
        R=float(R),
        F1=float(2 * Q * R / (Q + R)),
        base_lo=float(lo),
        base_hi=float(hi),
        lo=float(a),
        hi=float(b),
        rounded_lo=float(ra),
        rounded_hi=float(rb),
        base_sign=int(lo > K) - int(hi < K),
        sign=int(a > K) - int(b < K),
        rounded_sign=int(ra > K) - int(rb < K),
        reduction=float(1 - (b - a) / (hi - lo)) if hi > lo else None,
        ratio=float(F(K, N)),
        forward_lo=float(lowK / N),
        forward_hi=float(highK / N),
    )
    cert = dict(Q=str(Q), R=str(R), exact=c, upper=str(b), rounded_lower=ca,
                rounded_upper=str(rb), forward=ck, forward_upper=str(highK))
    return rec, cert


def run():
    archive = load("histograms.json")
    tasks = [(name, group["truth"], g) for name, group in archive.items() for g in group["graphs"]]
    with ProcessPoolExecutor() as pool:
        done = list(pool.map(one, tasks, chunksize=4))
    write(ROOT / "certificates.jsonl",
          "".join(json.dumps(dict(row=i, **cert)) + "\n" for i, (_, cert) in enumerate(done, 1)))
    write(ROOT / "intervals.csv", table([rec for rec, _ in done]))
    print("Verified", len(done), "settings, including rounding and forward bounds.")


if __name__ == "__main__":
    run()

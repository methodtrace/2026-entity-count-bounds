"""A conservative count certificate using rational arithmetic, without an LP.

Run "python3 code/quick_bound.py" from the project root for the two checks.
Use bound(D,K,M,cells,Q,R) for other exact reports. M is the observed maximum.
Give every disclosed size as a key in cells, including disclosed zeros. Cells at
or above M are checked against the totals and may be left out.
For an entire histogram include every nonzero interior frequency. The residual
totals then force the frequencies at 1 and M. Use rational or decimal strings.
Scores rounded to the nearest .001 require radius=".0005". We use closed cells.
The output is an outer bound assuming compatible input, not a feasibility test.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import json


@lru_cache(None)
def penalty(t):
    """Minimum y-x+e. Mark every fragment and balance j parts."""
    best = 0
    for j in range(1, t+1):
        q, r = divmod(t, j)
        best = min(best, t*(j-t) + j*q*(q-1) + 2*q*r)
    return F(best, t)


def bound(D, K, M, cells, Q, R, radius=0):
    if not (all(isinstance(v, int) for v in (D,K,M)) and 1 <= M <= D and 1 <= K <= D):
        raise ValueError("Require positive integer record count, cluster count and observed maximum.")
    if any(not isinstance(t, int) or t < 2 or not isinstance(v, int) or v < 0
           for t, v in cells.items()):
        raise ValueError("Use nonnegative integer frequencies for sizes of at least 2.")
    if any(v for t, v in cells.items() if t > M):
        raise ValueError("A released size exceeds the maximum.")
    top, cells = cells.get(M), {t: v for t, v in cells.items() if t < M}
    k = K - sum(cells.values())
    d = D - sum(t*v for t,v in cells.items())
    if M == 1:
        if K != D:
            raise ValueError("Only singletons allowed.")
        hist = {1: K}
    else:
        big = F(d-k, M-1)
        if not 1 <= big <= k or top not in (None, big):
            raise ValueError("Released sizes conflict with the totals or maximum.")
        hist = {**cells, M: big, 1: k-big}
    q, r, eps = (F(str(v)) for v in (Q,R,radius))
    q0, q1 = max(F(K,D), q-eps), min(1, q+eps)
    r0, r1 = max(0, r-eps), min(1, r+eps)
    if eps < 0 or q0 > q1 or r0 > r1 or r1 <= 0:
        raise ValueError("Incompatible scores.")
    lower = max(0, K-D*(1-r0), K+D*(r0-q1)+sum(n*penalty(t) for t,n in hist.items() if n))
    if D*q1 == K:
        lower = D*r0
    remaining, marks = D*r1, F(0)
    for t in sorted(hist):
        amount = min(remaining, t*hist[t])
        marks += F(amount, t)
        remaining -= amount
    upper = min(D*r1, marks+D*(1-q0))
    if remaining or lower > upper:
        raise ValueError("Empty interval.")
    return lower, upper


def check():
    from verify import raw
    root = Path("data/results")
    data = json.loads((root / "histograms.json").read_text(encoding="utf-8"))
    graphs = [g for v in data.values() for g in v["graphs"]]
    full, partial = ([json.loads(x) for x in (root / name).read_text(encoding="utf-8").splitlines()]
                     for name in ("certificates.jsonl","disclosures.jsonl"))
    for t in range(1, 101):
        assert penalty(t) == min(y-x+F(s,t) for x,s,y in raw(t))
    assert bound(5,4,2,{},1,"3/5") == (2,3)
    assert bound(12,6,2,{},"3/4","2/3") == (5,7)
    assert bound(4,2,2,{},"1/2","3/4") == (3,3)
    # Five records reported as 1, 1 and 3. Only N=2 is possible, see cross_check.py.
    assert bound(5,3,3,{2:0},"11/15","3/5") == (2,3)
    # Mutual nearest neighbors on Abt-Buy at .30, all groups at most pairs.
    assert 21*bound(2161,1266,2,{},".990",".899",".0005")[1] < 20*1266
    # All nine cells of the reporting rule, for a maximum of 3.
    nine = {2:1, 3:2, **{t:0 for t in range(4,11)}}
    assert bound(9,4,3,nine,".9",".9") == bound(9,4,3,{2:1},".9",".9")
    for wrong in ({**nine, 3:1}, {**nine, 5:1}):
        try:
            bound(9,4,3,wrong,".9",".9")
        except ValueError:
            continue
        raise AssertionError("Inconsistent cells accepted")
    short = dict(zip(range(2,8),(386,87,15,12,17,9)))
    low, high = bound(9763,8772,46,short,".923",".999",".0005")
    assert low == F(178490107,19320) and 19*low > 20*8772
    print("CDDB six sizes with rounded scores",low,high)
    counts = Counter()
    for g,v,d in zip(graphs,full,partial,strict=True):
        h = {int(t): n for t,n in g["clusters"].items()}
        D,K,M = sum(t*n for t,n in h.items()),sum(h.values()),max(h)
        for tier,stop,cert in (("Max",1,d["maximum"]),("Short",10,d["compact"]),("Full",M-1,v)):
            cells = ({t:h.get(t,0) for t in range(2,min(11,M))} if tier == "Short"
                     else {t:n for t,n in h.items() if 1<t<M and t<=stop})
            lo,hi = bound(D,K,M,cells,v["Q"],v["R"])
            assert lo <= F(cert["exact"]["value"]) <= hi == F(cert["upper"])
            counts[tier,"under"] += 19*lo > 20*K
            counts[tier,"over"] += 21*hi < 20*K
            counts[tier] += 19*lo > 20*K or 21*hi < 20*K
    assert len(graphs)==312 and [counts[t] for t in ("Max","Short","Full")] == [97,139,147]
    print("Fixed-price decisions",dict(counts))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    check()

"""How often does a uniform record audit settle what the full histogram leaves open?

Take every distinct output whose verdict stays open with the full histogram.
Draw 1,000 records uniformly with replacement, resolve their entities, and form
the two record intervals of audit_records.py. Repeat 1,000 times. Count samples
that prove a failure of the 5% tolerance, and samples that prove compliance.
"""

from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F

import numpy as np

from audit_records import N_DRAWS, N_REPS, RECORD, _record_batch
from draws import sample_counts
from outputs import ROOT, lines, load, rows, table, write
from winning_credits import compress

SEED = 500000


def one(job):
    index, setting, patterns = job
    dist = sorted(compress(patterns).items())
    T, W, counts = np.array([[float(t), float(w), c] for (t, w, a, b), c in dist]).T
    D, K, N = (setting[k] for k in "DKN")
    draws = sample_counts(SEED + index, counts * T, N_DRAWS, N_REPS)
    out = []
    for method in RECORD:
        lo, hi = _record_batch(T, W, draws, D, K, method, 0.025)
        assert min(np.abs(lo - N).min(), np.abs(hi - N).min()) > 1e-6
        lo, hi = np.maximum(1, lo), np.minimum(D, hi)
        margins = 19*lo - 20*K, 21*hi - 20*K, 21*lo - 20*K, 19*hi - 20*K
        # No verdict may rest on the last digits of a floating-point number.
        assert min(np.abs(m).min() for m in margins) > 1e-6
        fails = (margins[0] > 0) | (margins[1] < 0)
        complies = (margins[2] >= 0) & (margins[3] <= 0)
        out.append(dict(setting, method=method, proves_failure=int(fails.sum()),
                        proves_compliance=int(complies.sum()),
                        covers=int(((lo <= N) & (N <= hi)).sum())))
    return out


def jobs():
    digests, seen = load("partitions.json"), set()
    graphs = [(name, g, digests[name][j]) for name, group in load("histograms.json").items()
              for j, g in enumerate(group["graphs"])]
    for (name, g, digest), r, c in zip(graphs, rows("intervals.csv"), lines("certificates.jsonl"), strict=True):
        D, K, N = (int(r[k]) for k in "DKN")
        lo, hi = F(c["exact"]["value"]), F(c["upper"])
        settled = 19*lo > 20*K or 21*hi < 20*K or (21*lo >= 20*K and 19*hi <= 20*K)
        if settled or (name, digest) in seen:
            continue
        seen.add((name, digest))
        yield len(seen), dict(data=name, clustering=g["method"], cut=g["cut"], D=D, K=K, N=N), g["patterns"]


def main():
    with ProcessPoolExecutor() as pool:
        result = [r for part in pool.map(one, list(jobs())) for r in part]
    write(ROOT / "audit_yield.csv", table(result))
    for method in RECORD:
        for label, low, high in (("within", -1, F(1, 20)), ("5 to 10%", F(1, 20), F(1, 10)),
                                 ("above 10%", F(1, 10), 10**9)):
            g = [r for r in result if r["method"] == method and low < F(abs(r["K"]-r["N"]), r["N"]) <= high]
            print(method, label, len(g), "outputs", *(sum(r[k] for r in g)
                  for k in ("proves_failure", "proves_compliance", "covers")))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    main()

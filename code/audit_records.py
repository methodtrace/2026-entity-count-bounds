"""Compare two uniform-record audits with direct uniform-entity audits.

Run python3 code/audit_records.py to check the released data and table using
only the standard library. With --rebuild, repeat the simulations and replace
both outputs. Run from the package root after audit_simulation.py.

All draws are independent with replacement. Repeated entities count every time.
The fourth through ninth table entries are median interval lengths as percentages
of the true count. CSV widths and coverage are fractions. Each procedure has its
own 5% error budget. Fix the method before sampling. The record_interval()
function takes one observed sample and does not need the reference count.
"""

from argparse import ArgumentParser
from csv import DictReader
from fractions import Fraction as F
import json
from math import comb, expm1, fsum, isclose, log1p
from pathlib import Path

from outputs import ROOT, six, table, write
from winning_credits import compress

RESULT = ROOT / "audit_records.csv"
TABLE = Path("data/tables/records.tex")
N_DRAWS = N_REPS = 1000
RECORD_OFFSET = 100000
DIRECT = ("direct_L", "direct_2L", "direct_128", "direct_D")
RECORD = ("record_1_over_T", "record_Z")


def read_rows(path):
    with path.open(newline="", encoding="utf8") as src:
        return list(DictReader(src))


def designs():
    """Match the output, uniform-entity seed and scenario cap in the main run."""
    rows = read_rows(ROOT / "winner_credits.csv")
    simulations = read_rows(ROOT / "audit_simulation.csv")
    hist = json.loads((ROOT / "histograms.json").read_text(encoding="utf-8"))
    certs = [json.loads(line) for line in (ROOT / "certificates.jsonl").read_text(encoding="utf-8").splitlines()]
    cases = [(name, g) for name, d in hist.items() for g in d["graphs"]]
    assert len(cases) == len(certs)
    for name in hist:
        group = [r for r in rows if r["data"] == name]
        ref, = [x for x in simulations if x["data"] == name and x["method"] == "direct"
                and int(x["n"]) == N_DRAWS and int(x["gamma"]) == 1]
        assert int(ref["reps"]) == N_REPS
        first = group[0]
        D, N, K, M = (int(first[k]) for k in ("D", "N", "K", "M"))
        i, = [i for i, (nm, g) in enumerate(cases) if nm == name
              and (g["method"], g["cut"]) == (first["method"], float(first["cut"]))]
        # Check the record expectations by summing over entities in exact arithmetic.
        dist = compress(cases[i][1]["patterns"])
        assert len(group) == len(dist)
        for row, ((t, w, a, b), count) in zip(group, sorted(dist.items()), strict=True):
            assert 1 <= t <= int(ref["L"]) and 0 < w <= t and 0 <= a <= t and 0 <= b <= t
            assert all(row[k] == first[k] for k in ("method", "cut", "D", "N", "K", "L", "M"))
            assert (int(row["count"]), int(row["T"])) == (count, t)
            assert [float(row[k]) for k in ("W", "A", "B")] == list(map(float, (w, a, b)))
        assert max(v[0] for v in dist) == int(first["L"])
        assert sum(t * c for (t, w, a, b), c in dist.items()) == D
        expect = [F(0)] * 5
        for (t, w, a, b), count in dist.items():
            mass = F(count * t, D)
            for j, value in enumerate((F(1, t), w/t, a/t, b/t, (1-w)/t)):
                expect[j] += mass * value
        assert expect == [F(N, D), F(K, D), 1-F(certs[i]["Q"]), 1-F(certs[i]["R"]), F(N-K, D)]
        assert max(map(int, cases[i][1]["clusters"])) == M
        yield group, ref


def scenarios(group, ref):
    """Expected distinct resolutions if an entity can be resolved once and cached."""
    first = group[0]
    D, N, L, seed = int(first["D"]), int(first["N"]), int(ref["L"]), int(ref["seed"])

    def seen(p):
        return -expm1(N_DRAWS * log1p(-p)) if p < 1 else 1.0

    entity_cost = N * seen(1/N)
    record_cost = fsum(int(x["count"]) * seen(int(x["T"])/D) for x in group)
    assert 1 <= record_cost <= entity_cost + 1e-9 <= min(N, N_DRAWS) + 1e-8
    for method, cap in zip(DIRECT+RECORD, (L, 2*L, 128, D, "", ""), strict=True):
        record = method in RECORD
        cost = record_cost if record else entity_cost
        yield dict(data=first["data"], clustering=first["method"], cut=first["cut"],
                   D=D, N=N, K=first["K"], M=first["M"], true_max=first["L"],
                   n=N_DRAWS, reps=N_REPS, sampling="record" if record else "entity",
                   seed=seed + (RECORD_OFFSET if record else 0), method=method, L=cap,
                   delta=0.05/(2 if record else 4), expected_distinct=f"{cost:.6f}")


def _band(x, draws, a, b, delta):
    """Bound the mean of one feature at Gamma=1."""
    import numpy as np
    from audit_bounds import _bands

    return np.hstack([_bands(x, draws[s:s+64], a, b, 1, [delta])[0]
                      for s in range(0, len(draws), 64)])


def _record_batch(T, W, draws, D, K, method, delta):
    if method == "record_1_over_T":
        return D * _band(1/T, draws, 0, 1, delta)
    if method == "record_Z":
        return K + D * _band((1-W)/T, draws, -1, 1, delta)
    raise ValueError("Choose record_1_over_T or record_Z before the audit")


def record_interval(sample, D, K, method="record_1_over_T", alpha=0.05):
    """Count interval for iid uniform records sampled with replacement.

    Supply one (entity size T, cluster credit W) row per record drawn.
    Keep repeats. For record_1_over_T a list of sizes suffices. Credit is the sum over
    fragments of (fragment size / reported cluster size). A lower endpoint
    above the upper endpoint denotes an empty interval.
    """
    import numpy as np

    data = np.asarray(sample, dtype=float)
    if data.ndim == 1 and method == "record_1_over_T":
        T, counts = np.unique(data, return_counts=True)
        W = None
    elif data.ndim == 2 and data.shape[1] == 2:
        values, counts = np.unique(data, axis=0, return_counts=True)
        T, W = values.T
    else:
        raise ValueError("Supply (T, W) rows or sizes for record_1_over_T")
    if (len(data) < 2 or not 1 <= K <= D or not 0 < alpha < 1 or not np.isfinite(data).all()
            or np.any((T < 1) | (T > D) | (T != np.floor(T)))
            or (W is not None and np.any((W <= 0) | (W > T)))):
        raise ValueError("Invalid record audit inputs")
    lo, hi = _record_batch(T, W, counts[None, :], D, K, method, alpha/2)
    return max(1., float(lo[0])), min(float(D), float(hi[0]))


def simulate(group, ref):
    """One sample stream per design. All methods within a design use the same draws."""
    import numpy as np
    from audit_bounds import project
    from draws import sample_counts

    T, W, counts = np.array([[float(r[k]) for k in ("T","W","count")] for r in group]).T
    seed = int(ref["seed"])
    D, N, K, M = (int(group[0][k]) for k in ("D","N","K","M"))
    entities = sample_counts(seed, counts, N_DRAWS, N_REPS)
    records = sample_counts(seed+RECORD_OFFSET, counts*T, N_DRAWS, N_REPS)
    for row in scenarios(group, ref):
        delta = row["delta"]
        if row["method"] in DIRECT:
            L = row["L"]
            lo, hi = project(D, K, L, {"T": _band(T, entities, 1, L, delta),
                                        "W": _band(W, entities, 1/M, L, delta)})
        else:
            lo, hi = _record_batch(T, W, records, D, K, row["method"], delta)
        lo, hi = np.maximum(1, lo), np.minimum(D, hi)
        assert np.isfinite(lo).all() and np.isfinite(hi).all()
        if row["method"] in RECORD:
            sample = np.repeat(np.column_stack((T, W)), records[0], axis=0)
            actual = record_interval(sample, D, K, row["method"])
            assert np.allclose(actual, (lo[0], hi[0]), rtol=0, atol=1e-7)
        widths = np.maximum(0, hi-lo)/N
        yield dict(row, coverage=six(np.mean((lo <= N+1e-8) & (hi >= N-1e-8))),
                   empty=six(np.mean(hi < lo-1e-8)), width_mean=six(np.mean(widths)),
                   width_median=six(np.median(widths)), width_p95=six(np.quantile(widths, 0.95)))


def table_text(rows):
    lines = []
    for name in dict.fromkeys(r["data"] for r in rows):
        sample = [r for r in rows if r["data"] == name]
        first = sample[0]
        assert tuple(x["method"] for x in sample) == DIRECT + RECORD
        values = [name, str(first["true_max"]), str(first["L"])]
        values.extend(f'{100*float(x["width_median"]):.2f}' for x in sample)
        lines.append(" & ".join(values) + r"\\")
    return "\n".join(lines) + "\n"


def gamma_check():
    """One-sided test for the mean of T-1 on equal numbers of sizes one and two.

    The allowance is 2. Compare sampling odds 2 and 3 at the true mean 1/2.
    """
    # H(k) is strictly increasing. The rejection threshold falls between k=80 and 81.
    def mixture(k):
        return sum((1 + F(1,2**(j+1)))**k * (1 - F(1,2**j))**(100-k)
                   for j in range(8))/8

    assert mixture(80) < 20 < mixture(81)
    for odds in (2, 3):
        miss = F(sum(comb(100, k) * odds**k for k in range(81, 101)), (1+odds)**100)
        assert (miss > F(1,20)) == (odds == 3)
        print(f"Selection ratio {odds}, assumed 2, one-sided miss {float(miss):.8%}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    cases = list(designs())
    if args.rebuild:
        rows = []
        for group, ref in cases:
            rows.extend(simulate(group, ref))
            print("Rebuilt", ref["data"], flush=True)
        write(RESULT, table(rows))
        write(TABLE, table_text(rows))

    rows = read_rows(RESULT)
    expected = [(r, ref) for group, ref in cases for r in scenarios(group, ref)]
    assert len(rows) == len(expected) == 36
    for row, (spec, ref) in zip(rows, expected, strict=True):
        assert all(row[k] == str(v) for k, v in spec.items())
        assert 0.95 <= float(row["coverage"]) <= 1
        assert 0 <= float(row["empty"]) <= 1 - float(row["coverage"]) + 1e-9
        assert 0 <= float(row["width_median"]) <= float(row["width_p95"]) <= spec["D"]/spec["N"]
        if spec["method"] == "direct_L":
            for key in ("width_mean", "width_median", "width_p95", "coverage", "empty"):
                assert isclose(float(row[key]), float(ref[key]), abs_tol=2e-6)
    assert TABLE.read_text(encoding="utf8") == table_text(rows)
    print("Verified record identities, expected distinct resolutions, baseline and all six table rows.")
    gamma_check()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    main()

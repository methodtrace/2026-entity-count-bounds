"""Paired Monte Carlo comparisons of confidence intervals for the entity count.

Run from the package root with python3 code/audit_simulation.py
Requires data/results/winner_credits.csv. No graph tuning on audit draws.
"""

import argparse
import os
from audit_histogram import Profile
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F

import numpy as np

from audit_bounds import _batch, FIELDS
from draws import sample_counts
from outputs import ROOT, load, rows as read_rows, six, table, write

# Scenario assumptions for the experiment. The interval code is not given
# the sample maximum or a benchmark's true maximum as an input.
CAPS = {"Cora": 64, "CDDB": 8, "Abt-Buy": 8, "Restaurant": 8, "Febrl 3": 8, "Historical people": 32}
SEED = 23081


def compare(task):
    name, rows, size, tilt, seed, repeats = task
    D, K, L, M = int(rows[0]["D"]), int(rows[0]["K"]), CAPS[name], int(rows[0]["M"])
    x = np.array([[float(r[key]) for key in FIELDS] for r in rows])
    c = np.array([int(r["count"]) for r in rows])
    N = int(c.sum())
    assert N == int(rows[0]["N"])
    assert abs(sum(F(v) * int(n) for v, n in zip(x[:, 0], c)) - D) < F(1, 10**6)
    assert abs(sum(F(v) * int(n) for v, n in zip(x[:, 1], c)) - K) < F(1, 10**6)
    assert 1 <= x[:, 0].min() <= x[:, 0].max() <= L
    # A cluster can contain other entities even if all of this one's records
    # occur in that cluster. "Intact" here means unsplit, not perfectly matched.
    w = c * np.where(x[:, 3] < 1e-10, tilt, 1)
    draws = sample_counts(seed, w, size, repeats)
    archive = load("histograms.json")
    h = next(
        g["clusters"]
        for g in archive[name]["graphs"]
        if g["method"] == rows[0]["method"] and g["cut"] == float(rows[0]["cut"])
    )
    profile = Profile(h)
    vals = []
    for start in range(0, repeats, 64):
        part = draws[start : start + 64]
        vals.append(_batch(x, part, D, K, L, M, tilt, 0.05, profile))
    estimates = {k: np.hstack([v[k] for v in vals]) for k in vals[0]}
    W = x[:, 1]
    mw = (draws * W).sum(axis=1) / size
    se = np.sqrt((draws * (W - mw[:, None]) ** 2).sum(axis=1) / (size * (size - 1)))
    # Conventional unweighted benchmark. A nonpositive lower mean gives
    # an infinite upper count before clipping to the structural range.
    low = K / (mw + 1.96 * se)
    high = np.divide(K, mw - 1.96 * se, out=np.full_like(mw, np.inf), where=mw > 1.96 * se)
    estimates["wald"] = np.vstack((np.maximum(D / L, low), np.minimum(D, high)))
    out = []
    for method, (lo, hi) in estimates.items():
        assert np.all((np.isfinite(lo) & np.isfinite(hi)) | (np.isposinf(lo) & np.isneginf(hi)))
        widths = np.maximum(hi - lo, 0) / N
        out.append(
            dict(
                data=name,
                n=size,
                gamma=tilt,
                L=L,
                M=M,
                reps=repeats,
                seed=seed,
                all_credit_one=six(np.mean((draws[:, np.abs(W - 1) > 1.0e-10]).sum(axis=1) == 0)),
                method=method,
                coverage=six(np.mean((lo <= N + 1e-8) & (hi >= N - 1e-8))),
                empty=six(np.mean(hi < lo - 1e-8)),
                width_mean=six(np.mean(widths)),
                width_median=six(np.median(widths)),
                width_p95=six(np.quantile(widths, 0.95)),
            )
        )
    # Nested projections, all at the same 0.05/8 per-tail budget.
    def tightened(new, old):
        lo, hi = estimates[new]
        a, b = estimates[old]
        assert np.all(lo >= a - 1e-5) and np.all(hi <= b + 1e-5)
        return six(np.mean((lo > a + 1e-5) | (hi < b - 1e-5)))

    for r in out:
        r["scores_bind"] = tightened("joint", "without_scores")
        r["hist_incremental"] = tightened("joint_hist", "joint")
        r["hist_bind"] = tightened("joint_hist", "without_scores")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(ROOT / "audit_simulation.csv"))
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    records = read_rows("winner_credits.csv")
    tasks = []
    for name in CAPS:
        rows = [r for r in records if r["data"] == name]
        if not rows:
            raise ValueError("No records for " + name)
        for n in (100, 1000):
            for tilt in (1, 2):
                tasks.append((name, rows, n, tilt, SEED + len(tasks), args.repeats))
    # Every task has its own seed, so the output does not depend on the worker
    # count. The longest tasks come last in the list and start first.
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        groups = list(pool.map(compare, tasks[::-1]))[::-1]
    for group in groups:
        r = group[0]
        print(r["data"], r["n"], r["gamma"],
              " ".join("%s %.3f/%.3f" % (q["method"], q["coverage"], q["width_median"]) for q in group),
              "scores bind %.3f" % r["scores_bind"])
    write(args.output, table([row for group in groups for row in group]))


if __name__ == "__main__":
    main()

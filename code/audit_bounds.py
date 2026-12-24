"""Finite-sample intervals from an entity sample drawn with replacement.

Each observation is (T,W,A,B). T counts records, W is fractional cluster credit,
and A and B are the entity's *totals* of record-level B-cubed losses.
D and K are population totals of records and clusters. M is the known maximum
cluster size, L an externally assumed entity-size upper bound. No true N is
used by interval() or project(). Repeated draws of one entity stay in the sample.
"""

import numpy as np

FIELDS = ("T", "W", "A", "B")


def _lower(x, counts, a, b, gamma, deltas):
    """Invert one-sided tests H: uniform mean <= m in batches of samples.

    counts[r,j] = number of draws of value x[j] in sample r; all row sums are n.
    Equal mixture over fractions 1,1/2,...,2**(-ceil(log2(n))). Return the
    outward side of each bisection bracket. No evaluation at m=a is needed.
    """
    n = int(counts[0].sum())
    f = np.exp2(-np.arange(int(np.ceil(np.log2(n))) + 1, dtype=float))
    target = np.log(len(f) / np.asarray(deltas))[None, :]
    lo = np.full((len(counts), len(deltas)), float(a))
    hi = np.full_like(lo, float(b))
    if a == b:
        return lo
    keep = counts.sum(axis=0) > 0
    x = np.clip(x[keep], a, b)[None, None, :]
    c = counts[:, None, keep]
    for _ in range(42):
        m = (lo + hi) * 0.5
        d = m[:, :, None] - a
        # At full stake, the factor for x <= m is (x-a)/(m-a).
        # Missing support atoms have factor 1, avoiding 0 times log(0).
        full = np.where(x <= m[:, :, None], (x - a) / d, 1 + (x - m[:, :, None]) / (gamma * d))
        full = np.where(c == 0, 1.0, full)
        factors = (1 - f) + full[..., None] * f
        with np.errstate(divide="ignore"):
            logs = np.log(factors)
        log_products = np.einsum("rdjf,rj->rdf", logs, c[:, 0, :])
        reject = np.logaddexp.reduce(log_products, axis=-1) >= target
        lo = np.where(reject, m, lo)
        hi = np.where(reject, hi, m)
    return lo


def _bands(x, counts, a, b, gamma, deltas):
    """Two-sided bands, each with error <= 2*delta."""
    if np.min(x) < a - 1e-9 or np.max(x) > b + 1e-9:
        raise ValueError("Observation outside the declared support")
    x, inv = np.unique(x, return_inverse=True)
    hist = np.zeros((len(counts), len(x)), dtype=np.int64)
    for j, idx in enumerate(inv):
        hist[:, idx] += counts[:, j]
    lower = _lower(x, hist, a, b, gamma, deltas)
    upper = -_lower(-x, hist, -b, -a, gamma, deltas)
    return list(zip(lower.T, upper.T))


def _inverse(known, lower):
    return np.divide(known, lower, out=np.full_like(lower, np.inf, dtype=float), where=lower > 0)


def project(D, K, L, bands):
    """Project a subset of the T,W,A,B box onto a continuous count interval.

    The necessary inequalities are N >= K - NB, N <= D - NB, N <= K + NA, NA <= D - K
    with A,B understood as uniform population means. No LP is needed here.
    Return lower > upper for incompatibility rather than hiding an empty set.
    """
    lower, upper = D / L, float(D)
    if "A" in bands:
        upper = np.minimum(upper, _inverse(K, 1 - bands["A"][1]))
        # Q >= K/D even before any histogram frequencies are released.
        upper = np.minimum(upper, _inverse(D - K, bands["A"][0]))
    if "B" in bands:
        lower = np.maximum(lower, K / (1 + bands["B"][1]))
        upper = np.minimum(upper, D / (1 + bands["B"][0]))
    for key, total in [("T", D), ("W", K)]:
        if key in bands:
            lo, hi = bands[key]
            lower = np.maximum(lower, total / hi)
            upper = np.minimum(upper, _inverse(total, lo))
    return lower, upper


def _batch(values, counts, D, K, L, M, gamma, alpha, profile=None):
    """The same observations support all comparisons. Each method has its own budget."""
    n = counts[0].sum()
    if (
        n < 2
        or not np.all(counts.sum(axis=1) == n)
        or np.any(counts < 0)
        or not (1 <= K <= D and 1 <= L and 1 <= M <= D and gamma >= 1 and 0 < alpha < 1)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid inputs")
    bounds = [(1, L), (1 / M, L), (0, L), (0, L - 1)]
    levels = {"T": [8, 4], "W": [8, 2, 4], "A": [8, 4], "B": [8, 4]}
    bands = {}
    for key, x, (a, b) in zip(FIELDS, values.T, bounds):
        ends = _bands(x, counts, a, b, gamma, [alpha / j for j in levels[key]])
        bands[key] = dict(zip(levels[key], ends))

    def interval_for(keys, divisor):
        return project(D, K, L, {k: bands[k][divisor] for k in keys})

    results = {
        "scores": interval_for("AB", 4),
        "credit": interval_for("W", 2),
        "joint": interval_for("TWAB", 8),
        "direct": interval_for("TW", 4),
        "without_scores": interval_for("TW", 8),
    }

    if profile is not None:
        if (profile.D, profile.K) != (D, K):
            raise ValueError("Inconsistent histogram")
        for key, d in [("joint_hist", 8), ("scores_hist", 4)]:
            lo, hi = profile.limits({j: bands[j][d] for j in "AB"}, L)
            lower, upper = results["joint" if d == 8 else "scores"]
            results[key] = np.maximum(lo, lower), np.minimum(hi, upper)
    return results


def interval(sample, D, K, L, M, gamma=1.0, alpha=0.05, method="joint", hist=None):
    """Confidence interval for N. sample is an n-by-4 array in T,W,A,B order.

    Use method="joint" for T,W,A,B, "credit" for W, "scores" for A,B,
    or "direct" for T,W. With hist, also "joint_hist" or "scores_hist". The method must be fixed before looking at results.
    Example: interval([[2,1,0,0]]*100, D=2000, K=1000, L=8, M=2).
    An interval with lower endpoint larger than the upper endpoint is empty.
    """
    data = np.asarray(sample, dtype=float)
    if data.ndim != 2 or data.shape[1] != 4 or len(data) < 2:
        raise ValueError("Supply at least two rows of T,W,A,B")
    x, c = np.unique(data, axis=0, return_counts=True)
    profile = None
    if hist is not None:
        from audit_histogram import Profile

        profile = Profile(hist)
        if max(map(int, hist)) > M:
            raise ValueError("M is smaller than the observed maximum")
    lo, hi = _batch(x, c[None, :], D, K, L, M, gamma, alpha, profile)[method]
    return float(lo[0]), float(hi[0])

"""Finite-file checks at exact scores, with no external packages.

Run from the project root after experiment.py. All inputs used for bounds
are the output sizes, rational B-cubed scores, and LP certificates computed
from those inputs. The reference count is used only to check containment.
"""

import json
from collections import Counter
from fractions import Fraction as F
from math import ceil, floor, gcd, lcm
from pathlib import Path

from finite_examples import evaluate, partitions, truths
from verify import upper, verify_lower


def congruence_gain(t, sizes, excess, a, b):
    """Dual-price improvement for one observed row of a unique size t.

    Let H be the lcm of other sizes. Every actual size-t row has a sum S of
    s(s-1) satisfying H(E-S/t) integral. Solve for S mod m=t/gcd(H,t).
    The least price over markings is additive for a fixed partition.
    Dynamic programming by mass and residue then gives the exact new row
    minimum. The difference from the unrestricted minimum is nonnegative.
    """
    other = lcm(*(i for i in sizes if i != t))
    g = gcd(t, other)
    m = t // g
    if m == 1:
        return 0
    rhs = excess * other * m
    assert rhs.denominator == 1
    target = (int(rhs) * pow(other // g, -1, m)) % m
    scale = lcm(a.denominator, b.denominator * t)
    parts = []
    for s in range(1, t + 1):
        z = s * (s - 1)
        scaled_cost = scale * (min(0, 1 - a * s) - b * F(z, t))
        assert scaled_cost.denominator == 1
        parts.append((s, z % m, int(scaled_cost)))
    dp = [{0: 0}]
    for i in range(1, t + 1):
        costs = {}
        for s, rem, cost in parts[:i]:
            for old, v in dp[i - s].items():
                key = (old + rem) % m
                costs[key] = min(costs.get(key, v + cost), v + cost)
        dp.append(costs)
    # Cross-check against direct partition enumeration for small rows.
    if t <= 12:
        table = {}
        for p in partitions(t):
            rem = sum(parts[s - 1][1] for s in p) % m
            cost = sum(parts[s - 1][2] for s in p)
            table[rem] = min(table.get(rem, cost), cost)
        assert table == dp[t]
    unrestricted = min(dp[t].values())
    if t in (25, 65) and (a, b) == (F(3187, 5384), -F(495, 2692)):
        # Independent primal witnesses for both DP minima in the Cora example.
        base, chosen = ((12, 13), (11, 14)) if t == 25 else ((21, 22, 22), (14, 15, 18, 18))
        if (t, m, target) in ((25, 5, 2), (65, 13, 3)):
            assert sum(parts[s - 1][2] for s in base) == unrestricted
            assert sum(parts[s - 1][2] for s in chosen) == dp[t][target]
            assert sum(s * (s - 1) for s in chosen) % m == target
    return F(dp[t][target] - unrestricted, scale)


def fragment_bounds(d, k, q, r):
    """Single-file outer bounds from the two exact scores and totals alone.

    The number F of nonempty intersections satisfies
        1{q < 1} <= F - K <= floor(D(1-q)),
        1{r < 1} <= F - N <= floor(D(1-r)).
    Subtract to eliminate F. No histogram or reference size is required.
    """
    assert 1 <= k <= d and F(k, d) <= q <= 1 and 0 < r <= 1
    return k + int(q < 1) - floor(d * (1 - r)), k + floor(d * (1 - q)) - int(r < 1)


def integer_intersection(lower, upper, bounds):
    lo, hi = max(1, ceil(lower), bounds[0]), min(floor(upper), bounds[1])
    assert lo <= hi
    return lo, hi


def check_fragments():
    """Use one canonical reported partition per size multiset and enumerate truths."""
    cases = 0
    five_record_counts = set()
    for d in range(1, 8):
        for sizes in partitions(d):
            output = [j for j, size in enumerate(sizes) for _ in range(size)]
            for truth in truths(d):
                q, r, n, _ = evaluate(output, truth)
                lo, hi = fragment_bounds(d, len(sizes), q, r)
                assert lo <= n <= hi
                cases += 1
                if sizes == (1, 1, 1, 2) and q == 1 and r == F(3, 5):
                    five_record_counts.add(n)
    assert cases == 15847 and five_record_counts == {2}
    print("Fragment bounds checked on", cases, "cases through seven records.")


def residue_gains(h, excess, cert):
    """Use the original full-histogram prices and screen unique sizes through 100."""
    a, b = F(cert["a"]), F(cert["b"])
    return {t: congruence_gain(t, h, excess, a, b) for t in h if h[t] == 1 and t <= 100}


def decision(k, lower, upper):
    assert lower <= upper
    if 19 * lower > 20 * k or 21 * upper < 20 * k:
        return "outside"
    if 21 * lower >= 20 * k and 19 * upper <= 20 * k:
        return "within"
    return "unresolved"


def single_loss(h, excess):
    """If D(1-R)=1 and at least two reported singleton clusters exist,
    exactly two unit fragments in distinct clusters share a true entity.
    Every precision-compatible collection of shapes can realize this by
    joining the two singleton clusters. Thus each attainable F gives F-1.
    """
    assert h.get(1, 0) >= 2
    den = lcm(*h)
    e = den * excess
    assert e.denominator == 1
    target = int(e)
    states = {(0, h[1])}
    for t in sorted((x for x in h if x > 2), reverse=True):
        shapes = {(sum(s * (s - 1) for s in p) * (den // t), len(p)) for p in partitions(t)}
        for _ in range(h[t]):
            states = {(v + w, j + k) for v, j in states for w, k in shapes if v + w <= target}
    # Each intact reported pair adds one to excess and one to the fragment
    # count. Each broken pair adds zero to excess and two to the count.
    counts = set()
    for v, j in states:
        intact, rem = divmod(target - v, den)
        if rem == 0 and 0 <= intact <= h.get(2, 0):
            counts.add(j + 2 * h.get(2, 0) - intact - 1)
    return counts


def run():
    check_fragments()
    root = Path("data/results")
    archive = json.loads((root / "histograms.json").read_text(encoding="utf-8"))
    certs = [json.loads(line) for line in (root / "certificates.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [(name, g) for name, ds in archive.items() for g in ds["graphs"]]
    assert len(rows) == len(certs) == 312
    stats = [Counter() for _ in range(4)]
    changes = []
    for idx, ((name, graph), c) in enumerate(zip(rows, certs, strict=True), 1):
        assert c["row"] == idx
        h = {int(t): n for t, n in graph["clusters"].items()}
        d, k = sum(t * n for t, n in h.items()), sum(h.values())
        q, r = F(c["Q"]), F(c["R"])
        E, X = d * q - k, d * r
        A, B = d * (1 - q), d * (1 - r)
        cert = c["exact"]
        lo = verify_lower(h, X, E, cert)
        hi = upper(h, X, A)
        assert hi == F(c["upper"])
        a, b = F(cert["a"]), F(cert["b"])
        bounds = fragment_bounds(d, k, q, r)
        finite = integer_intersection(lo, hi, bounds)
        gains = residue_gains(h, E, cert)
        newlo, newhi = integer_intersection(lo + sum(gains.values()), hi, bounds)
        intervals = [(lo, hi), (ceil(lo), floor(hi)), finite, (newlo, newhi)]
        key = name, graph["method"], graph["cut"]
        if key == ("Restaurant", "merge-center", 0.5):
            assert (d, k, A, B) == (864, 719, F(2431, 63), 1)
            assert h == {1: 598, 2: 109, 3: 8, 4: 2, 7: 1, 9: 1}
            assert bounds == (719, 756) and decision(k, *bounds) == "within"
            assert (lo, hi, newhi) == (F(46957, 63), F(15907, 21), 756)
            assert single_loss(h, E) == set(range(746, 755))
            print("Restaurant merge-center .50. Totals suffice for [719,756]. Exact counts 746 through 754.")
        if key == ("Cora", "merge-center", 0.4):
            assert k == 44 and (a, b) == (F(3187, 5384), -F(495, 2692))
            assert gains[25] == F(99, 3365) and gains[65] == F(334, 8749)
            assert lo == F(436140787669, 9495114720)
            assert lo < 46 < lo + gains[25] + gains[65] == F(436782622261, 9495114720) < 47
            print("Cora merge-center .40. Two residue constraints give", lo + gains[25] + gains[65])
        ref = sum(archive[name]["truth"].values())
        assert newlo <= ref <= newhi
        answers = [decision(k, l, u) for l, u in intervals]
        for counts, answer in zip(stats, answers):
            counts[answer] += 1
        if answers[-1] != answers[0]:
            assert answers[0] == "unresolved"
            changes.append((key, answers[-1]))
        assert answers[-1] in ("unresolved", decision(k, ref, ref))
    assert stats[0] == stats[1] == Counter(outside=149, within=75, unresolved=88)
    assert stats[2] == Counter(outside=149, within=76, unresolved=87)
    assert stats[3] == Counter(outside=150, within=76, unresolved=86)
    assert changes == [
        (("Cora", "merge-center", 0.4), "outside"),
        (("Restaurant", "merge-center", 0.5), "within"),
    ]
    for stage, counts in zip(
        ("Replication", "Integer rounding", "Fragment cut", "Residue cuts"), stats
    ):
        print(stage, dict(counts))
    print("Changed decisions", changes)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    run()

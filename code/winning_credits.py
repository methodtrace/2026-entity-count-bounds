"""Entity-level empirical distributions of credits and losses for six B3 winners.

Run from the replication root after benchmark_histograms.py:
    python code/winning_credits.py
T is entity size, W is entity credit, A and B are precision and recall
losses in record units. L and M are the actual maximum entity and cluster
sizes. Each output row represents "count" entities with these coordinates.
"""

import csv
import io
from collections import Counter
from fractions import Fraction as F

from outputs import ROOT, load, write


def compress(patterns):
    empirical = Counter()
    for count, pairs in patterns:
        t = sum(s for s, k in pairs)
        w = sum(F(s, k) for s, k in pairs)
        a = t - sum(F(s * s, k) for s, k in pairs)
        b = t - sum(F(s * s, t) for s, k in pairs)
        empirical[t, w, a, b] += count
    return empirical


def main():
    from experiment import scores  # needs NumPy, unlike compress()

    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow("data method cut D N K L M count T W A B".split())
    for name, group in load("histograms.json").items():
        def quality(g):
            q, r = scores(g)
            return 2 * q * r / (q + r)

        g = max(group["graphs"], key=quality)
        dist = compress(g["patterns"])
        N, K = sum(group["truth"].values()), sum(g["clusters"].values())
        D = sum(int(t) * v for t, v in group["truth"].items())
        L, M = max(map(int, group["truth"])), max(map(int, g["clusters"]))
        assert sum(dist.values()) == N
        sums = [sum(c * vec[i] for vec, c in dist.items()) for i in range(4)]
        assert sums[:2] == [D, K]
        assert tuple(1 - F(v) / D for v in sums[2:]) == scores(g)
        print(name, g["method"], g["cut"], "maximum sizes", L, M, "distinct rows", len(dist),
              "entities with nonunit credit", sum(c for (t, w, a, b), c in dist.items() if w != 1))
        for (t, w, a, b), c in sorted(dist.items()):
            writer.writerow([name, g["method"], g["cut"], D, N, K, L, M, c, t,
                             float(w), float(a), float(b)])
    write(ROOT / "winner_credits.csv", out.getvalue())


if __name__ == "__main__":
    main()

"""Independent checks on the original file. Standard library only.

Enumerate unlabeled truths for the two-cluster example. For Restaurant, compute
all feasible fragment totals at the given precision, then check actual
partitions attaining all surviving counts at the given recall.
"""

from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import json


def partitions(n, minimum=1):
    if n == 0:
        yield ()
    for s in range(minimum, n + 1):
        for tail in partitions(n - s, s):
            yield (s,) + tail


def truths(n, prefix=(), top=-1):
    if len(prefix) == n:
        yield prefix
    else:
        for v in range(top + 2):
            yield from truths(n, prefix + (v,), max(top, v))


def evaluate(output, truth):
    assert len(output) == len(truth)
    cluster = Counter(output)
    entity = Counter(truth)
    parts = Counter(zip(output, truth))
    q = sum(F(s * s, cluster[j]) for (j, i), s in parts.items()) / len(output)
    r = sum(F(s * s, entity[i]) for (j, i), s in parts.items()) / len(output)
    return q, r, len(entity), len(parts)


def hole():
    results, number = set(), 0
    for v in truths(8):
        number += 1
        q, r, n, f = evaluate([0] * 2 + [1] * 6, v)
        if (q, r) == (F(3, 8), F(5, 6)):
            results.add(n)
    assert number == 4140 and results == {4, 6}
    print("All", number, "truths on eight records checked. Feasible counts", sorted(results))


def restaurant():
    """Build actual files for every asserted count at merge-center .50."""
    h = {1: 598, 2: 109, 3: 8, 4: 2, 7: 1, 9: 1}
    graphs = json.loads(Path("data/results/histograms.json").read_text(encoding="utf-8"))["Restaurant"]["graphs"]
    actual = next(g for g in graphs if g["method"] == "merge-center" and g["cut"] == 0.50)
    assert h == {int(k): n for k, n in actual["clusters"].items()}
    # Retain a witness for each possible (excess, fragments) on the large rows.
    states = {(0, 0): ()}
    for t in (9, 7, 4, 3):
        for _ in range(h[t]):
            states = {
                (e + sum(s*(s-1) for s in row)*(252//t), f + len(row)): path + (row,)
                for (e, f), path in states.items() for row in partitions(t)
            }
    attained = set()
    for (e, f), path in states.items():
        intact, rem = divmod(26816 - e, 252)
        if rem or not 0 <= intact <= h[2]:
            continue
        n = h[1] + 2*h[2] - intact + f - 1
        if n in attained:
            continue
        shapes = ((1,),)*h[1] + ((2,),)*intact + ((1, 1),)*(h[2]-intact) + path
        output, truth = [], []
        entity = 0
        for j, shape in enumerate(shapes):
            for size in shape:
                output.extend([j]*size)
                truth.extend([entity]*size)
                entity += 1
        truth[1] = truth[0]  # Join exactly two reported singleton clusters.
        assert Counter(Counter(output).values()) == h
        assert evaluate(output, truth) == (F(52001, 54432), F(863, 864), n, n+1)
        attained.add(n)
    assert attained == set(range(746, 755))
    print("Restaurant merge-center .50. Explicit partitions checked for", sorted(attained))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    hole()
    restaurant()

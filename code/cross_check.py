"""Recompute the tables and the examples in the text from the fragment patterns.

Standard library only. Nothing here imports the solver or the code that wrote
the tables. Scores, counts and size lists come straight from the patterns.
"""

from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import count
from math import lcm
from pathlib import Path
import json

DATA, TABLES = Path("data/results"), Path("data/tables")
PRICE_SIZES = 60


def load():
    lines = [[json.loads(x) for x in (DATA / name).read_text(encoding="utf-8").splitlines()]
             for name in ("certificates.jsonl", "disclosures.jsonl")]
    digests = json.loads((DATA / "partitions.json").read_text(encoding="utf-8"))
    i = 0
    for name, group in json.loads((DATA / "histograms.json").read_text(encoding="utf-8")).items():
        for j, g in enumerate(group["graphs"]):
            D = N = 0
            K = q = r = F(0)
            for w, pairs in g["patterns"]:
                u = sum(s for s, t in pairs)
                D, N = D + w * u, N + w
                K += sum(F(w * s, t) for s, t in pairs)
                q += sum(F(w * s * s, t) for s, t in pairs)
                r += sum(F(w * s * s, u) for s, t in pairs)
            yield dict(data=name, method=g["method"], cut=g["cut"], D=D, K=int(K), N=N, Q=q/D, R=r/D,
                       h={int(t): n for t, n in g["clusters"].items()}, digest=(name, digests[name][j]),
                       full=lines[0][i], part=lines[1][i])
            i += 1


def spans(g):
    D, K, Q, R = (g[k] for k in "DKQR")
    totals = (D*R, D*R) if D*Q == K else (max(F(0), K - D*(1-R)), min(D*R, K + D*(1-Q)))
    return [(F(g["N"]),) * 2, totals] + [(F(c["exact"]["value"]), F(c["upper"]))
                                         for c in (g["part"]["maximum"], g["part"]["compact"], g["full"])]


def outside(g, percent):
    return [(100-percent) * lo > 100 * g["K"] or (100+percent) * hi < 100 * g["K"] for lo, hi in spans(g)]


def tables(grid):
    def body(name):
        rows = (TABLES / name).read_text(encoding="utf-8").replace("\\\\", "").splitlines()
        return [[int(v) for v in line.split("&")[1:]] for line in rows if "&" in line]

    def line(group):
        return [len(group)] + [sum(v) for v in zip(*(outside(g, 5) for g in group))]

    def f1(g):
        return 2 * g["Q"] * g["R"] / (g["Q"] + g["R"])

    def error(g):
        return F(abs(g["K"] - g["N"]), g["N"])

    bands = [(F(a, 100), F(b, 100)) for a, b in ((0, 80), (80, 90), (90, 95), (95, 101))]
    expected = [line([g for g in grid if a <= f1(g) < b]) for a, b in bands]
    expected += [line(grid), line(list({g["digest"]: g for g in grid}.values()))]
    cuts = [(F(1, 20), F(1, 10)), (F(1, 10), F(1, 4)), (F(1, 4), F(1)), (F(1), F(10**9))]
    expected += [line([g for g in grid if a < error(g) <= b]) for a, b in cuts]
    assert body("strata.tex") == expected
    assert body("tolerance.tex") == [[sum(v) for v in zip(*(outside(g, p) for g in grid))]
                                     for p in (1, 2, 5, 10, 20)]

    high = [g for g in grid if f1(g) >= F(9, 10)]
    bad = [g for g in high if outside(g, 5)[0]]
    assert Counter(g["data"] for g in high) == {"CDDB": 46, "Restaurant": 43, "Febrl 3": 39}
    assert Counter(g["data"] for g in bad) == {"CDDB": 15, "Restaurant": 20, "Febrl 3": 11}
    sweeps = defaultdict(list)
    for g in high:
        sweeps[g["data"], g["method"]].append(g)
    best = [error(max(s, key=f1)) for s in sweeps.values()]
    assert len(best) == 12 and max(best) == F(3, 200)
    under = [sum(19 * spans(g)[k][0] > 20 * g["K"] for g in grid) for k in range(1, 5)]
    assert under == [0, 13, 41, 47]
    print("Tables rebuilt. High F1 by file, best setting of each sweep within", float(max(best)))


def estimate(grid):
    """K + D(R-Q) and its exact remainder, the difference of two nonnegative slacks."""
    near, plain, high = Counter(), Counter(), Counter()
    for g in grid:
        D, K, N, Q, R = (g[k] for k in "DKNQR")
        guess = K + D * (R - Q)
        ok, reported = 20 * abs(guess - N) <= N, 20 * abs(K - N) <= N
        near[g["data"]] += ok
        plain[g["data"]] += reported
        if 2 * Q * R >= F(9, 10) * (Q + R):
            high.update(n=1, guess=ok, reported=reported, repaired=ok and not reported)
        if (g["data"], g["method"], g["cut"]) == ("CDDB", "center", .45):
            assert abs(guess - F("9519.26")) < F(1, 100)
            assert K + D * (F(".999") - F(".923")) == F("9513.988")
    assert high == Counter(n=128, guess=119, reported=82, repaired=39)
    assert near == Counter({"CDDB": 52, "Restaurant": 49, "Abt-Buy": 32, "Febrl 3": 30, "Cora": 0,
                            "Historical people": 0})
    assert sum(near.values()) == 163 and sum(plain.values()) == 86
    print("Point estimate within 5%", dict(high), dict(near))


def yields():
    """Totals of the record audits quoted in the text."""
    lines = (DATA / "audit_yield.csv").read_text(encoding="utf-8").splitlines()
    head = lines[0].split(",")
    total = Counter()
    for line in lines[1:]:
        r = dict(zip(head, line.split(",")))
        K, N = int(r["K"]), int(r["N"])
        band = "complies" if 20*abs(K-N) <= N else "near" if 10*abs(K-N) <= N else "far"
        for key in ("proves_failure", "proves_compliance"):
            total[r["method"], band, key] += int(r[key])
        total[r["method"], band] += 1
        assert int(r["proves_compliance"]) == 0 or band == "complies"
    share = {m: [round(100 * total[m, b, k] / (1000 * total[m, b])) for b, k in
                 (("far", "proves_failure"), ("near", "proves_failure"), ("complies", "proves_compliance"))]
             for m in ("record_1_over_T", "record_Z")}
    assert share == {"record_1_over_T": [89, 33, 18], "record_Z": [93, 27, 12]}
    for m in share:
        assert [total[m, b] for b in ("far", "near", "complies")] == [54, 20, 11]
        assert total[m, "complies", "proves_failure"] == 0
    print("Record audits of the open outputs", share)


def slacks():
    """Check the identity behind the estimate on every pair of partitions of six records."""
    def truths(n, prefix=(), top=-1):
        if len(prefix) == n:
            yield prefix
        else:
            for v in range(top + 2):
                yield from truths(n, prefix + (v,), max(top, v))

    def slack(blocks, parts, side):
        shapes = defaultdict(list)
        for key, s in parts.items():
            shapes[key[side]].append(s)
        values = [blocks[k] - F(sum(s*s for s in v), blocks[k]) - len(v) + 1 for k, v in shapes.items()]
        assert min(values) >= 0
        return sum(values)

    files = list(truths(6))
    for a in files:
        for b in files:
            t, u, parts = Counter(a), Counter(b), Counter(zip(a, b))
            dq = sum(F(s*s, t[j]) for (j, i), s in parts.items())
            dr = sum(F(s*s, u[i]) for (j, i), s in parts.items())
            rest = slack(u, parts, 1) - slack(t, parts, 0)
            assert len(u) == len(t) + dr - dq + rest
            if max(*t.values(), *u.values()) <= 2:
                assert rest == 0
    print("Estimate identity checked on", len(files)**2, "pairs of partitions")
    # One file can settle a verdict that every count bound leaves open.
    five = list(truths(5))

    def report(a, b):
        t, u, parts = Counter(a), Counter(b), Counter(zip(a, b))
        return tuple(sum(F(s*s, z[k[side]]) for k, s in parts.items()) / 5 for side, z in ((0, t), (1, u)))

    a, b = (0, 1, 2, 2, 2), (0, 0, 1, 1, 0)
    assert report(a, b) == (F(11, 15), F(3, 5))
    assert {max(v) + 1 for v in five if report(a, v) == (F(11, 15), F(3, 5))} == {2}
    print("Five-record example. Reported count 3, only possible count 2")


def witnesses(grid):
    """Two truths for one CDDB output and score pair, on either side of the 5% line."""
    g, = [g for g in grid if (g["data"], g["method"], g["cut"]) == ("CDDB", "center", .5)]
    for extra in (0, 1):
        plan = {2: (138 + extra, (2,)), 3: (61, (1, 2)), 4: (18 - extra, (2, 2)), 5: (9, (2, 3)),
                6: (11, (1, 1, 4)), 8: (1, (2, 3, 3)), 9: (1, (1, 8))}
        ids, clusters, entities = count(), [], []
        for t in sorted(g["h"]):
            special, shape = plan.get(t, (0, ()))
            for j in range(g["h"][t]):
                row = [next(ids) for _ in range(t)]
                clusters.append(row)
                start = 0
                for s in shape if j < special else (1,) * t:
                    entities.append(row[start:start + s])
                    start += s
        # The first eleven records are singletons. Join ten in pairs, one to an intact pair.
        entities = [list(range(2*i, 2*i + 2)) for i in range(5)] + entities[11:]
        next(e for e in entities[5:] if len(e) == 2).append(10)
        home = {x: j for j, row in enumerate(clusters) for x in row}
        assert sorted(x for e in entities for x in e) == sorted(home) and len(home) == g["D"]
        q = r = F(0)
        for e in entities:
            for j, s in Counter(home[x] for x in e).items():
                q, r = q + F(s*s, len(clusters[j])), r + F(s*s, len(e))
        assert (q / len(home), r / len(home)) == (g["Q"], g["R"])
        assert len(entities) == 9450 + extra and len(clusters) == g["K"] == 8978
        assert (20 * (len(entities) - 8978) <= len(entities)) == (extra == 0)
    print("CDDB center .50. One output and score pair, true counts 9450 and 9451")


def prices(grid):
    """Row prices by dynamic programming over all marked partitions, sizes to PRICE_SIZES."""
    checked, whole = 0, 0
    for g in grid:
        cert = g["full"]["exact"]
        a, b = F(cert["a"]), F(cert["b"])
        listed = [t for t in g["h"] if t <= PRICE_SIZES]
        whole += len(listed) == len(g["h"])
        for t in listed:
            z = lcm(a.denominator, b.denominator) * t
            part = [int(z * (min(F(0), 1 - a*s) - b * F(s*(s-1), t))) for s in range(1, t + 1)]
            best = [0]
            for n in range(1, t + 1):
                best.append(min(part[s-1] + best[n-s] for s in range(1, n + 1)))
            short = [F(0)]
            for k in range(1, t + 1):
                m, (d, e) = t // k, divmod(t, k)
                short.append(m - a*m*k - b * F(m*k*(k-1), t))
                short.append(k - a*t - b * F(e*d*(d+1) + (k-e)*d*(d-1), t))
            short.append(-b * (t-1))
            # An intact unmarked cluster never beats the singletons, since b <= 0.
            assert F(best[t], z) == min(short)
            checked += 1
    print("Prices of", checked, "cluster sizes agree. Settings covered in full", whole)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    grid = list(load())
    assert len(grid) == 312
    tables(grid)
    estimate(grid)
    yields()
    slacks()
    witnesses(grid)
    prices(grid)

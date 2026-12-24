"""Independent standard-library verifier. Does not import the solver that found the bounds."""

from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from math import lcm
import csv, json

data = Path("data/results")


def raw(t):
    yield 0, 0, 0
    for k in range(1, t + 1):
        m = t // k
        yield m * k, m * k * (k - 1), m
        q, r = divmod(t, k)
        yield t, r * q * (q + 1) + (k - r) * q * (q - 1), k


def verify_lower(h, X, E, c):
    a, b = F(c["a"]), F(c["b"])
    assert b <= 0
    z = lcm(a.denominator, b.denominator)
    A, B = int(a * z), int(b * z)
    used = Counter()
    x = e = y = F(0)
    support = {t: set() for t in h}
    for t, i, s, j, v in c["rows"]:
        v = F(v)
        assert t in h and v > 0
        support[t].add((i, s, j))
        x += i * v
        y += j * v
        e += F(s, t) * v
        used[t] += v
    assert used == h and x == X and e == F(c["excess"]) <= E
    dual = a * X + b * E
    for t, count in h.items():
        low = 0
        for p in raw(t):
            support[t].discard(p)
            i, s, j = p
            low = min(low, (z * j - A * i) * t - B * s)
        assert not support[t]
        dual += F(low, t * z) * count
    assert dual == F(c["value"]) == y
    return y


def upper(h, x, loss):
    # Dual form of fractional selection. Each possible threshold t is a price.
    v = min(F(x, t) + sum(n * F(t - s, t) for s, n in h.items() if s < t) for t in h)
    return min(x, v + loss)


def verify_grid():
    runs = json.loads((data / "histograms.json").read_text(encoding="utf-8"))
    certs = [json.loads(s) for s in (data / "certificates.jsonl").read_text(encoding="utf-8").splitlines()]
    table = list(csv.DictReader((data / "intervals.csv").open(encoding="utf-8", newline="")))
    releases = list(map(json.loads, (data / 'disclosures.jsonl').read_text(encoding="utf-8").splitlines()))
    summary = Counter()
    idx = 0
    for name, d in runs.items():
        truth = {int(k): v for k, v in d["truth"].items()}
        for g in d["graphs"]:
            h = {int(k): v for k, v in g["clusters"].items()}
            D = sum(k * v for k, v in h.items())
            K = sum(h.values())
            N = sum(truth.values())
            row, cert = table[idx], certs[idx]
            idx += 1
            assert cert["row"] == idx
            assert (name, g["method"], g["cut"]) == (row["data"], row["method"], float(row["cut"]))
            assert [D, K, N] == list(map(int, [row["D"], row["K"], row["N"]]))
            Q = R = F(0)
            true_counts = Counter()
            reported = Counter()
            for w, p in g["patterns"]:
                t = sum(s for s, k in p)
                true_counts[t] += w
                for s, k in p:
                    Q += F(w * s * s, k * D)
                    R += F(w * s * s, t * D)
                    reported[k] += F(w * s, k)
            assert Q == F(cert["Q"]) and R == F(cert["R"])
            assert true_counts == truth and reported == h
            a = verify_lower(h, D * R, D * Q - K, cert["exact"])
            b = upper(h, D * R, D * (1 - Q))
            assert a <= N <= b == F(cert["upper"])
            r0 = F(int(1000 * R + F(1, 2)), 1000)
            q0 = F(int(1000 * Q + F(1, 2)), 1000)
            rlo, rhi = r0 - F(1, 2000), min(1, r0 + F(1, 2000))
            qlo, qhi = max(F(K, D), q0 - F(1, 2000)), min(1, q0 + F(1, 2000))
            e = verify_lower(h, D * rlo, D * qhi - K, cert["rounded_lower"])
            f = upper(h, D * rhi, D * (1 - qlo))
            assert e <= a <= b <= f == F(cert["rounded_upper"]), (
                idx,
                e,
                a,
                b,
                f,
                cert["rounded_upper"],
            )
            # Complete by redistributing each hidden cluster separately.
            release = releases[idx-1]
            assert release["row"] == idx
            M = max(h)
            inner = a, b, e, f
            for key, limit in (("compact", 10), ("maximum", 1)):
                hist = Counter()
                for t, n in h.items():
                    if t in (1, M) or t <= limit:
                        hist[t] += n
                    else:
                        hist[M] += F(n*(t-1), M-1)
                        hist[1] += F(n*(M-t), M-1)
                assert sum(hist.values()) == K and sum(t*n for t,n in hist.items()) == D
                partial = release[key]
                l = verify_lower(hist, D*R, D*Q-K, partial["exact"])
                u = upper(hist, D*R, D*(1-Q))
                rl = verify_lower(hist, D*rlo, D*qhi-K, partial["rounded_lower"])
                ru = upper(hist, D*rhi, D*(1-qlo))
                assert u == F(partial["upper"]) and ru == F(partial["rounded_upper"])
                assert rl <= l <= inner[0] <= inner[1] <= u <= ru
                assert rl <= inner[2] <= inner[3] <= ru
                inner = l, u, rl, ru
                for label, low, high in [(key,l,u),(key+"_rounded",rl,ru)]:
                    summary[label] += int(19*low > 20*K or 21*high < 20*K)
                    summary[label+"_within"] += int(21*low >= 20*K and 19*high <= 20*K)
                    summary[label+"_sign"] += int(low > K or high < K)
                summary[key+"_equal"] += int(a == l and b == u)
            c = verify_lower(truth, D * Q, D * R - N, cert["forward"])
            d1 = upper(truth, D * Q, D * (1 - R))
            assert c <= K <= d1 == F(cert["forward_upper"])
            for key, y in zip(
                ("lo", "hi", "rounded_lo", "rounded_hi", "forward_lo", "forward_hi"),
                (a, b, e, f, c / N, d1 / N),
            ):
                assert abs(float(row[key]) - float(y)) < 1.0e-8
            for key, l, u in [("sign", a, b), ("rounded_sign", e, f)]:
                assert int(row[key]) == int(l > K) - int(u < K)
    assert idx == len(certs) == len(table) == len(releases) == 312
    print("Disclosure checks", dict(summary))
    assert [summary[key] for key in ("maximum", "compact", "compact_equal",
                                     "maximum_rounded", "compact_rounded")] == [101,141,140,99,141]
    print("Verified 312 rational score pairs and 2,184 endpoint pairs, including partial, rounded and reversed inputs.")


def price(t, w):
    # Unbounded integer knapsack by part size, independent of the solver's recursion.
    values = [0] + [None] * t
    for s, a in enumerate(w, 1):
        for i in range(s, t + 1):
            x = values[i - s] + a
            if values[i] is None or values[i] < x:
                values[i] = x
    return values[-1]


def verify_caps():
    cap = json.loads((data / "capped.json").read_text(encoding="utf-8"))
    assert len(cap) == 6
    maxgap = 0
    for case in cap:
        h = {int(k): v for k, v in case["h"].items()}
        D = sum(k * v for k, v in h.items())
        L = case["L"]
        M = max(h)
        Q, R = F(case["Q"]), F(case["R"])

        assert sum(h.values()) == case["reported"]
        lo, hi = [F(z["outer"]) for z in case["results"]]
        assert lo <= case["reference"] <= hi
        for z in case["results"]:
            mult = z["sign"]
            truth = Counter()
            balance = Counter()
            sums = {1: F(0), -1: F(0)}
            primal = F(0)
            for side, t, parts, v in z["plan"]:
                v = F(v)
                assert v > 0 and sum(parts) == t and 1 <= min(parts) <= max(parts) <= min(L, M)
                if side == 1:
                    truth[t] += v
                else:
                    assert t <= L
                    primal += v
                for s in parts:
                    balance[s] += side * v
                    sums[side] += v * F(s * s, t)
            assert not any(balance.values()) and truth == h
            assert (sums[1], sums[-1]) == (D * Q, D * R)
            assert primal == F(z["primal"])
            w = list(map(F, z["prices"]))
            den = lcm(*(a.denominator for a in w))
            *b, q, r = [int(a * den) for a in w]
            assert len(b) == min(L, M)
            dual = (q * D * Q + r * D * R) / den
            for u in range(1, L + 1):
                cost = price(u, [r * s * s - u * b[s - 1] for s in range(1, min(u, M) + 1)])
                assert cost <= mult * den * u
            for t, n in h.items():
                cost = price(t, [q * s * s + t * b[s - 1] for s in range(1, min(t, L) + 1)])
                dual -= F(n * cost, den * t)
            gap = mult * primal - dual
            assert mult * dual == F(z["outer"]) and 0 <= gap < F(1, 10**6)
            maxgap = max(maxgap, gap)
    print("Verified 12 bounded-side extrema, maximum exact primal-dual gap", float(maxgap))


def verify_comparisons():
    """Check selection, held-out totals, rounded cells and matched audit summaries."""
    from itertools import combinations
    plan = json.loads((data / "selection.json").read_text(encoding="utf-8"))
    candidates = [list(p) for p in combinations(range(2, 13), 9)]
    assert candidates == plan["policies"]
    counts = plan["certified_by_file"]
    selected = 0
    for fold in plan["folds"]:
        name = fold["held_out"]
        training = [sum(y[i] for x, y in counts.items() if x != name) for i in range(55)]
        best = max(training)
        winners = [i for i, n in enumerate(training) if n == best]
        assert candidates[winners[0]] == fold["sizes"] == list(range(2, 11))
        assert best == fold["train_best"] and len(winners) == fold["ties"]
        if name == "Historical people":
            test = [counts[name][i] for i in winners]
            assert (len(test), min(test), max(test)) == (14, 27, 29)
        else:
            assert len(winners) == 1
        assert counts[name][0] == fold["selected"] == fold["fixed"]
        selected += fold["selected"]
    assert selected == 141 and plan["totals"] == {"selected": 141, "fixed": 141}
    large, rounded, by_file = Counter(), Counter(), Counter()
    with (data / "certificates.jsonl").open(encoding="utf-8", newline="") as ca, (data / "disclosures.jsonl").open(encoding="utf-8", newline="") as pa:
        for row, co, po in zip(csv.DictReader((data / "intervals.csv").open(encoding="utf-8", newline="")), ca, pa, strict=True):
            k = int(row["K"])
            full, partial = json.loads(co), json.loads(po)
            large["n"] += int(int(row["M"]) > 11)
            for label, record in [("maximum", partial["maximum"]), ("compact", partial["compact"]), ("full", full)]:
                def fails(lo, hi):
                    return int(19 * F(record[lo]["value"]) > 20*k or 21 * F(record[hi]) < 20*k)
                failure = fails("exact", "upper")
                if int(row["M"]) > 11:
                    large[label] += failure
                if label == "compact":
                    by_file[row["data"]] += failure
                rounded[label] += fails("rounded_lower", "rounded_upper")
    assert large == Counter(n=182, maximum=49, compact=84, full=92)
    assert rounded == Counter(maximum=99, compact=141, full=147)
    assert by_file == {name: v[0] for name, v in counts.items()}
    audits = list(csv.DictReader((data / "audit_simulation.csv").open(encoding="utf-8", newline="")))
    assert len(audits) == 24*8
    assert sum(int(v["reps"]) for v in audits if v["method"] == "joint_hist") == 24000
    assert all(float(r[k]) == 0 for r in audits
               for k in ("scores_bind", "hist_incremental", "hist_bind"))
    print("Verified the six selection folds, large-size subset, rounded decisions and audit summaries.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    verify_grid()
    verify_caps()
    verify_comparisons()

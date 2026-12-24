"""Bounds for two current matchers and the trigram baseline on held-out entities.

Run python3 code/matchers.py from the project root. It recomputes the scores
from the fragment patterns, repeats the choice of thresholds, checks every
stored verdict against the true count and against the bounds that need no
optimizer, and rebuilds the table of the paper. Use --rebuild to solve for the
sharp bounds again and write matchers.csv and the table.

matcher_histograms.json holds one entry per matcher and file. validation_F1 is
the B-cubed F1 of the same setting on the validation entities, and it is the
only thing used to choose a threshold. The extended grid holds six higher
thresholds for the classifier and counts only where the text says so. The
retrained grid is a second training run of the classifier on Restaurant, with
the same entity split. matcher_models.py made the file.

matcher_repeats.json has the same layout for new random entity splits of five
files, 20 for the trigrams and the embedding and two for the classifier, each
with its own training runs. matcher_repeats.csv lists its settings and
matcher_splits.csv sums them up by split. Bounds are solved only for
settings with F1 of at least .90, the only ones the text counts.
"""

import csv
import io
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from pathlib import Path

from quick_bound import bound

ROOT = Path("data/results")
TABLE = Path("data/tables/matchers.tex")
MATCHERS = ("trigram", "embedding", "classifier")
TIERS = ("totals", "max", "short", "full")


def scores(g):
    """Exact B-cubed precision and recall from the fragment patterns."""
    records = sum(int(t) * n for t, n in g["clusters"].items())
    precision = recall = F(0)
    for count, pattern in g["patterns"]:
        size = sum(s for s, _ in pattern)
        for s, cluster in pattern:
            precision += F(count * s * s, cluster)
            recall += F(count * s * s, size)
    return precision / records, recall / records


def verdict(k, lower, upper):
    if 19 * lower > 20 * k or 21 * upper < 20 * k:
        return "outside"
    return "within" if 21 * lower >= 20 * k and 19 * upper <= 20 * k else "unresolved"


def read(group):
    """One row per output, after checking that patterns, clusters and truth agree."""
    n = sum(group["truth"].values())
    for g in group["graphs"]:
        h = {int(t): c for t, c in g["clusters"].items()}
        d, k = sum(t * c for t, c in h.items()), sum(h.values())
        sizes, mass = Counter(), Counter()
        for count, pattern in g["patterns"]:
            sizes[sum(s for s, _ in pattern)] += count
            for s, cluster in pattern:
                mass[cluster] += count * s
        assert sizes == Counter({int(t): c for t, c in group["truth"].items()})
        assert mass == Counter({t: t * c for t, c in h.items()})
        q, r = scores(g)
        yield dict(matcher=group["matcher"], data=group["data"], method=g["method"],
                   cut=g["cut"], D=d, K=k, N=n, F1=2 * q * r / (q + r), validation_F1=F(g["validation_F1"]),
                   digest=g["digest"]), h, q, r


def settings():
    groups = json.loads((ROOT / "matcher_histograms.json").read_text(encoding="utf-8"))
    for group in groups:
        assert len(group["graphs"]) == {"main": 52, "extended": 24, "retrained": 52}[group["grid"]]
        for row, h, q, r in read(group):
            yield dict(matcher=row.pop("matcher"), grid=group["grid"], **row), h, q, r


def repeats():
    """The settings with F1 of at least .90 on each new split. "chosen" marks a tuned threshold."""
    groups = json.loads((ROOT / "matcher_repeats.json").read_text(encoding="utf-8"))
    assert Counter(g["matcher"] for g in groups) == {"trigram": 100, "embedding": 100, "classifier": 10}
    for group in groups:
        assert len(group["graphs"]) == 52
        found = []
        for row, h, q, r in read(group):
            found.append((dict(split=group["split"], **row), h, q, r))
        picked = {(x["method"], x["cut"]) for x in choose([row for row, *_ in found])}
        for row, h, q, r in found:
            if row["F1"] >= F(9, 10):
                yield {**row, "chosen": (row["method"], row["cut"]) in picked}, h, q, r


def solve_one(task):
    """The sharp intervals at the four levels of disclosure. N is not used."""
    from disclosure import complete
    from frontier import baseline, solve
    h, q, r = task
    d, k, top = sum(t * c for t, c in h.items()), sum(h.values()), max(h)
    spans = [baseline(d, k, q, r)]
    for limit in (1, 10):
        cells = {t: h.get(t, 0) for t in range(2, min(limit + 1, top))}
        spans.append(solve(complete(d, k, top, cells), q, r)[:2])
    spans.append(solve(h, q, r)[:2])
    return [(str(lo), str(hi)) for lo, hi in spans]


def finish(row, h, q, r, spans):
    d, k, n = row["D"], row["K"], row["N"]
    row = {**row, "actual": verdict(k, F(n), F(n)), "estimate": k + d * (r - q)}
    previous = None
    for tier, (lo, hi) in zip(TIERS, spans, strict=True):
        lo, hi = F(lo), F(hi)
        assert lo <= n <= hi
        assert previous is None or previous[0] <= lo <= hi <= previous[1]
        previous = lo, hi
        row[tier + "_lo"], row[tier + "_hi"], row[tier] = lo, hi, verdict(k, lo, hi)
        assert row[tier] in ("unresolved", row["actual"])
    # A second route that shares no code with the optimizer.
    assert (row["totals_lo"], row["totals_hi"]) == (
        (d * r, d * r) if d * q == k else (max(F(0), k - d * (1 - r)), min(d * r, k + d * (1 - q))))
    top = max(h)
    released = {"max": {}, "short": {t: h.get(t, 0) for t in range(2, min(11, top))},
                "full": {t: c for t, c in h.items() if 1 < t < top}}
    for tier, cells in released.items():
        lower, upper = bound(d, k, top, cells, q, r)
        assert lower <= row[tier + "_lo"] and upper == row[tier + "_hi"]
    return row


def choose(rows):
    """Best validation F1 for each matcher, file and procedure. Ties go to the lowest threshold."""
    best = {}
    for x in rows:
        key = x["matcher"], x["data"], x["method"]
        if key not in best or (x["validation_F1"], -x["cut"]) > (best[key]["validation_F1"], -best[key]["cut"]):
            best[key] = x
    return list(best.values())


def count(rows, column, value):
    return sum(x[column] == value for x in rows)


def close(x):
    return 20 * abs(x["estimate"] - x["N"]) <= x["N"]


def check(everything):
    rows = [x for x in everything if x["grid"] == "main"]
    assert (len(rows), len(everything)) == (936, 1132)
    high = [x for x in rows if x["F1"] >= F(9, 10)]
    current = [x for x in high if x["matcher"] != "trigram"]
    bad = [x for x in current if x["actual"] == "outside"]
    assert (len(current), len(bad)) == (240, 61)
    assert [count(bad, t, "outside") for t in TIERS] == [0, 4, 28, 29]
    near = [x for x in current if x["F1"] < F(95, 100)]
    assert (len(near), count(near, "actual", "outside")) == (61, 36)
    distinct = {(x["matcher"], x["data"], x["digest"]): x for x in current}.values()
    assert (len(distinct), count(distinct, "actual", "outside")) == (162, 55)
    # The lower score names the direction of the error.
    for x in bad:
        assert (x["estimate"] < x["K"]) == (x["K"] > x["N"])
    learned = [x for x in high if x["matcher"] == "classifier"]
    assert (len(learned), sum(map(close, learned)), count(learned, "actual", "within")) == (178, 140, 144)
    vectors = [x for x in high if x["matcher"] == "embedding"]
    assert (len(vectors), sum(map(close, vectors)), count(vectors, "actual", "within")) == (62, 54, 35)
    picked = [x for x in choose(rows) if x["matcher"] != "trigram"]
    top = [x for x in picked if x["F1"] >= F(9, 10)]
    miss = [x for x in top if x["actual"] == "outside"]
    assert (len(picked), len(top), len(miss)) == (48, 31, 6)
    assert Counter(x["data"] for x in miss) == {"Cora": 4, "Febrl 3": 2}
    assert not any(x[t] != "unresolved" for x in miss for t in TIERS)
    good = [x for x in top if x["actual"] == "within"]
    assert [count(good, t, "within") for t in TIERS] == [19, 20, 20, 20]
    worst, = [x for x in picked if (x["matcher"], x["data"], x["method"]) == ("classifier", "Cora", "merge-center")]
    assert (worst["K"], worst["N"], round(float(worst["F1"]), 3)) == (40, 45, .961)
    largest, = [x for x in picked if (x["matcher"], x["data"], x["method"])
                == ("classifier", "Historical people", "pivot")]
    assert (largest["K"], largest["N"], round(float(largest["F1"]), 3)) == (2909, 2062, .890)
    # The classifier with the extended grid added.
    wide = [x for x in choose([x for x in everything if x["matcher"] == "classifier"
                               and x["grid"] != "retrained"]) if x["F1"] >= F(9, 10)]
    assert (len(wide), count(wide, "actual", "outside")) == (19, 4)
    edge = [x for x in choose(rows) if x["matcher"] == "classifier" and x["cut"] in (.3, .9)]
    assert len(edge) == 18
    # A second training run on Restaurant. The first had no failure among the four chosen outputs.
    again = [x for x in everything if x["grid"] == "retrained"]
    strong = [x for x in again if x["F1"] >= F(9, 10)]
    assert (len(strong), count(strong, "actual", "outside")) == (7, 7)
    picks = choose(again)
    assert all(x["F1"] >= F(9, 10) and x["actual"] == "outside" for x in picks)
    first = [x for x in choose(rows) if (x["matcher"], x["data"]) == ("classifier", "Restaurant")]
    assert all(x["F1"] >= F(9, 10) and x["actual"] == "within" for x in first)
    print("Retrained on Restaurant:", [(x["K"], x["N"], x["short"], x["full"]) for x in picks])
    print("Current matchers:", len(current), "settings at F1 .90 or more,", len(bad), "wrong by over 5%,",
          count(bad, "short", "outside"), "proven by the short report")


def summarize(rows):
    """One row per matcher and split."""
    out = []
    for key in dict.fromkeys((x["matcher"], x["split"]) for x in rows):
        high = [x for x in rows if (x["matcher"], x["split"]) == key]
        top = [x for x in high if x["chosen"]]
        bad, miss = ([x for x in part if x["actual"] == "outside"] for part in (high, top))
        good = [x for x in top if x["actual"] == "within"]
        out.append(dict(matcher=key[0], split=key[1], high=len(high), fail=len(bad),
                        fail_short=count(bad, "short", "outside"), fail_full=count(bad, "full", "outside"),
                        direction=sum((x["estimate"] < x["K"]) == (x["K"] > x["N"]) and x["estimate"] != x["K"]
                                      for x in bad),
                        estimate_close=sum(map(close, high)), count_close=count(high, "actual", "within"),
                        chosen=len(top), chosen_fail=len(miss),
                        chosen_fail_proven=sum(any(x[t] == "outside" for t in TIERS) for x in miss),
                        chosen_good=len(good), chosen_good_short=count(good, "short", "within")))
    return out


def check_repeats(rows):
    names = ("high", "fail", "fail_short", "fail_full", "direction", "estimate_close", "count_close",
             "chosen", "chosen_fail", "chosen_fail_proven", "chosen_good", "chosen_good_short")
    for matcher, splits, wrong, total in (
            ("trigram", 20, 12, (2830, 1005, 446, 448, 976, 2528, 1825, 265, 20, 0, 245, 229)),
            ("embedding", 20, 20, (1250, 559, 217, 218, 546, 1039, 691, 273, 63, 0, 210, 162)),
            ("classifier", 2, 2, (365, 81, 36, 36, 81, 302, 284, 29, 3, 0, 26, 22))):
        part = [x for x in rows if x["matcher"] == matcher]
        assert (len(part), sum(x["chosen_fail"] > 0 for x in part)) == (splits, wrong)
        found = tuple(sum(x[c] for x in part) for c in names)
        print("Repeated splits,", matcher, dict(zip(names, found)))
        assert found == total, (found, total)
    shares = [x["fail"] / x["high"] for x in rows if x["matcher"] == "embedding"]
    assert (round(100 * min(shares)), round(100 * max(shares))) == (38, 52)


def table(everything):
    rows = [x for x in everything if x["grid"] == "main"]
    chosen = choose(rows)
    out = []
    for m in MATCHERS:
        high = [x for x in rows if x["matcher"] == m and x["F1"] >= F(9, 10)]
        bad = [x for x in high if x["actual"] == "outside"]
        good = [x for x in high if x["actual"] == "within"]
        top = [x for x in chosen if x["matcher"] == m and x["F1"] >= F(9, 10)]
        cells = (m.capitalize(), len(high), len(bad), count(bad, "short", "outside"), count(bad, "full", "outside"),
                 len(good), count(good, "short", "within"), len(top), count(top, "actual", "outside"))
        out.append(" & ".join(map(str, cells)) + r"\\" + "\n")
    return "".join(out)


def main():
    if not __debug__:
        raise SystemExit("Enable assertions")
    rebuild = sys.argv[1:] == ["--rebuild"]
    tasks, again = list(settings()), list(repeats())
    if rebuild:
        unique = {(tuple(sorted(h.items())), q, r): (h, q, r) for _, h, q, r in tasks + again}
        with ProcessPoolExecutor() as pool:
            solved = dict(zip(unique, pool.map(solve_one, unique.values(), chunksize=2), strict=True))
        spans, more = ([solved[tuple(sorted(h.items())), q, r] for _, h, q, r in part] for part in (tasks, again))
    else:
        spans, more = ([[(x[t + "_lo"], x[t + "_hi"]) for t in TIERS]
                        for x in csv.DictReader(io.StringIO((ROOT / name).read_text(encoding="utf-8")))]
                       for name in ("matchers.csv", "matcher_repeats.csv"))
    rows = [finish(*task, s) for task, s in zip(tasks, spans, strict=True)]
    new = [finish(*task, s) for task, s in zip(again, more, strict=True)]
    check(rows)
    splits = summarize(new)
    check_repeats(splits)
    for path, content in ((ROOT / "matchers.csv", sheet(rows)), (ROOT / "matcher_repeats.csv", sheet(new)),
                          (ROOT / "matcher_splits.csv", sheet(splits)), (TABLE, table(rows))):
        if rebuild:
            path.write_bytes(content.encode("utf-8"))
        assert path.read_text(encoding="utf-8") == content, path


def sheet(rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue()


if __name__ == "__main__":
    main()

"""Explore nine-size disclosures on held-out files. Run after disclosure.py.

Each of 55 policies releases M and frequencies for its selected sizes below M.
Choose on five files by number of certified failures of the 5% tolerance,
breaking ties lexicographically. Use rational population scores throughout.
"""

from fractions import Fraction as F
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json

from disclosure import complete
from experiment import scores
from frontier import solve
from outputs import ROOT, lines, load, write

POLICIES = list(combinations(range(2, 13), 9))


def failure(K, lo, hi):
    return 19 * lo > 20 * K or 21 * hi < 20 * K


def per_output(h, q, r, full, release):
    D = sum(t * n for t, n in h.items())
    K, M = sum(h.values()), max(h)

    def verdict(c):
        return failure(K, F(c["exact"]["value"]), F(c["upper"]))

    weak, fixed, strong = verdict(release["maximum"]), verdict(release["compact"]), verdict(full)
    assert weak <= fixed <= strong
    # Information is nested. If the two extremes agree so must every policy.
    if weak == strong:
        return [weak] * len(POLICIES)
    cached = {}
    decisions = []
    for chosen in POLICIES:
        cells = {s: h.get(s, 0) for s in chosen if s < M}
        candidate = complete(D, K, M, cells)
        key = tuple(sorted(candidate.items()))
        if key not in cached:
            lo, hi, _ = solve(candidate, q, r)
            cached[key] = failure(K, lo, hi)
        decisions.append(cached[key])
    assert decisions[0] == fixed  # first tuple is the fixed rule 2 through 10
    return decisions


def one(task):
    index, g, full, release = task
    assert full["row"] == index == release["row"]
    h = {int(t): n for t, n in g["clusters"].items()}
    q, r = scores(g)
    assert q == F(full["Q"]) and r == F(full["R"])
    return per_output(h, q, r, full, release)


def run():
    groups = load("histograms.json")
    graphs = [g for group in groups.values() for g in group["graphs"]]
    tasks = list(zip(range(1, len(graphs) + 1), graphs, lines("certificates.jsonl"),
                     lines("disclosures.jsonl"), strict=True))
    with ProcessPoolExecutor() as pool:
        done = list(pool.map(one, tasks, chunksize=2))
    files = {}
    for name, group in groups.items():
        assert len(group["graphs"]) == 52
        rows, done = done[:52], done[52:]
        files[name] = list(map(sum, zip(*rows, strict=True)))
    assert len(files) == 6 and len(POLICIES) == 55
    folds = []
    for name, test in files.items():
        train = [sum(files[f][j] for f in files if f != name) for j in range(len(POLICIES))]
        best = max(train)
        j = train.index(best)
        fold = dict(
            held_out=name,
            sizes=POLICIES[j],
            train_best=best,
            ties=train.count(best),
            selected=test[j],
            fixed=test[0],
        )
        folds.append(fold)
        print(fold)
    totals = {key: sum(row[key] for row in folds) for key in ("selected", "fixed")}
    print("Held-out totals", totals)
    report = dict(policies=POLICIES, certified_by_file=files, folds=folds, totals=totals)
    write(ROOT / "selection.json", json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    run()

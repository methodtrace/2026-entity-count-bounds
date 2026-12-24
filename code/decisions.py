"""Rebuild or verify the disclosure comparison from exact certificates.

Run python3 code/decisions.py from the project root. Use --rebuild to write
decisions.csv and the table of the paper. No numerical solver is used here.

Each row records a single grid setting. first_row is the first appearance of
that predicted partition on the same file. Direction refers to K relative to N.
The four closed decisions use the replication intervals at exact scores. The
finite columns apply the same elementary fragment restrictions to all four.
Only full_residue uses the additional restricted prices for unique sizes.
Rounded columns refer to three-decimal score cells and use no integer cuts.
"""

import argparse
import csv
import io
import json
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

from finite_grid import decision, fragment_bounds, integer_intersection, residue_gains
from verify import raw

ROOT = Path("data/results")
TIERS = ("totals", "max", "short", "full")


def direction(k, lower, upper):
    return "under" if k < lower else "over" if k > upper else "unresolved"


def classify(d, k, q, r, h, cert, release):
    """The reference count and the assignment digests do not enter this step."""
    x, loss = d * r, d * (1 - q)
    totals = ((x, x) if d * q == k else
              (max(0, k - d * (1 - r)), min(x, k + loss)))
    extra = (release["maximum"], release["compact"], cert)
    intervals = [totals] + [(F(z["exact"]["value"]), F(z["upper"])) for z in extra]
    cut = fragment_bounds(d, k, q, r)
    out = {"fragment_lo": cut[0], "fragment_hi": cut[1]}
    for tier, (lo, hi) in zip(TIERS, intervals, strict=True):
        l, u = integer_intersection(lo, hi, cut)
        out[tier + "_closed"] = decision(k, lo, hi)
        out[tier + "_direction"] = direction(k, lo, hi)
        out[tier + "_finite_lo"] = l
        out[tier + "_finite_hi"] = u
        out[tier + "_finite"] = decision(k, l, u)
        out[tier + "_finite_direction"] = direction(k, l, u)
    for tier, z in zip(TIERS[1:], extra, strict=True):
        lo, hi = F(z["rounded_lower"]["value"]), F(z["rounded_upper"])
        out[tier + "_rounded"] = decision(k, lo, hi)
    gains = residue_gains(h, d * q - k, cert["exact"])
    lo, hi = intervals[-1]
    l, u = integer_intersection(lo + sum(gains.values()), hi, cut)
    out["full_residue_lo"] = l
    out["full_residue"] = decision(k, l, u)
    return out


def six_frequencies(d, k, maximum, cells, q_printed, r_printed):
    """CDDB certificate from a rounded report and six frequency cells only."""
    assert set(cells) == set(range(2, 8)) and maximum > 7
    clusters = k - sum(cells.values())
    records = d - sum(t * n for t, n in cells.items())
    h = dict(cells)
    h[maximum] = F(records - clusters, maximum - 1)
    h[1] = clusters - h[maximum]
    assert h[46] == F(199, 45) and h[1] == F(370871, 45)
    # Prices a = 1, b = -1. The middle coordinate in raw(t) is t times e.
    costs = {t: min(y - x + F(s, t) for x, s, y in raw(t)) for t in h}
    assert [costs[t] for t in sorted(h)] == [
        0, 0, -F(1, 3), -1, -F(7, 5), -2, -F(18, 7), -F(768, 23)
    ]
    intercept = sum(n * costs[t] for t, n in h.items())
    q_hi, r_lo = q_printed + F(1, 2000), r_printed - F(1, 2000)
    bound = k + d * (r_lo - q_hi) + intercept
    assert intercept == -F(128288, 483) and bound == F(178490107, 19320)
    assert 19 * bound > 20 * k
    return bound


def grid():
    groups = json.loads((ROOT / "histograms.json").read_text(encoding="utf-8"))
    digests = json.loads((ROOT / "partitions.json").read_text(encoding="utf-8"))
    assert set(groups) == set(digests)
    certs, disclosures = (
        list(map(json.loads, (ROOT / file).read_text(encoding="utf-8").splitlines()))
        for file in ("certificates.jsonl", "disclosures.jsonl")
    )
    seen = {}
    results = []
    for name, group in groups.items():
        for g, digest in zip(group["graphs"], digests[name], strict=True):
            i = len(results)
            cert, release = certs[i], disclosures[i]
            assert cert["row"] == release["row"] == i + 1
            h = {int(t): v for t, v in g["clusters"].items()}
            d, k = sum(t * v for t, v in h.items()), sum(h.values())
            q, r = F(cert["Q"]), F(cert["R"])
            out = classify(d, k, q, r, h, cert, release)
            key = (name, g["method"], g["cut"])
            if key == ("CDDB", "center", 0.45):
                assert (d, k, max(h)) == (9763, 8772, 46)
                cells = {t: h.get(t, 0) for t in range(2, 8)}
                assert list(cells.values()) == [386, 87, 15, 12, 17, 9]
                assert [int(1000 * v + F(1, 2)) for v in (q, r)] == [923, 999]
                bound = six_frequencies(d, k, max(h), cells, F(".923"), F(".999"))
                assert out["max_rounded"] == "unresolved" and out["short_rounded"] == "outside"
                assert bound <= F(release["compact"]["rounded_lower"]["value"])
                print("CDDB center .45 lower bound from six frequencies", bound)
            if key == ("CDDB", "center", 0.50):
                assert (d, k) == (9763, 8978)
                assert out["full_closed"] == "unresolved"
                assert F(cert["exact"]["value"]) < F(20 * k, 19) < F(cert["upper"])
                print("CDDB center .50 full bounds", cert["exact"]["value"], cert["upper"])

            # Evaluation and deduplication happen only after computing the bounds.
            n = sum(group["truth"].values())
            f1, error = 2 * q * r / (q + r), F(abs(k - n), n)
            for tier in TIERS:
                assert out[tier + "_finite_lo"] <= n <= out[tier + "_finite_hi"]
            assert out["full_residue_lo"] <= n
            assert len(digest) == 64 and len(bytes.fromhex(digest)) == 32
            first = seen.setdefault((name, digest), i + 1)
            row = dict(row=i + 1, first_row=first, data=name, method=g["method"], cut=g["cut"],
                       D=d, K=k, N=n, F1=f1, error=error, actual=decision(k, n, n))
            row.update(out)
            if first != i + 1:
                prior = results[first - 1]
                assert all(row[col] == prior[col] for col in ("D", "K", "N", "F1", "error", *out))
            results.append(row)
    assert len(results) == len(certs) == len(disclosures) == 312
    return results


def summary(rows):
    return [len(rows), sum(x["actual"] == "outside" for x in rows),
            *(sum(x[t + "_closed"] == "outside" for x in rows) for t in TIERS)]


def check(rows):
    for suffix, expected in [("_direction", [78, 197, 237, 248]),
                             ("_finite_direction", [120, 197, 237, 248])]:
        counts = [sum(x[t + suffix] != "unresolved" for x in rows) for t in TIERS]
        assert counts == expected
        print(suffix[1:], counts)
    for tier, outside in zip(TIERS, (71, 101, 141, 149), strict=True):
        for suffix, within in (("_closed", 75), ("_finite", 76)):
            assert Counter(x[tier + suffix] for x in rows) == Counter(
                outside=outside, within=within, unresolved=312 - outside - within
            )
    assert Counter(x["full_residue"] for x in rows) == Counter(outside=150, within=76, unresolved=86)
    assert summary(rows) == [312, 226, 71, 101, 141, 149]
    assert summary([x for x in rows if x["row"] == x["first_row"]]) == [297, 217, 65, 95, 135, 143]
    assert summary([x for x in rows if x["F1"] >= F(".8")]) == [158, 74, 8, 19, 37, 38]
    boundary = [x for x in rows if x["error"] == F(".05")]
    assert [(x["data"], x["method"], x["cut"], x["actual"]) for x in boundary] == [
        ("Febrl 3", "components", 0.30, "within")
    ]
    near = [x for x in rows if 1 < 20 * x["error"] <= 2]
    assert summary(near) == [28, 28, 0, 0, 5, 5]
    caught = [x for x in near if x["full_closed"] == "outside"]
    assert all(x["cut"] == .45 and x["short_rounded"] == "outside" for x in caught)
    assert Counter(x["data"] for x in caught) == {"CDDB": 1, "Restaurant": 4}
    print("All and distinct decisions verified. Near-threshold failures detected", len(caught), "of", len(near))


def table(rows):
    def line(label, subset):
        return label + " & " + " & ".join(map(str, summary(subset))) + r"\\"

    lines = [r"\multicolumn{7}{l}{\textit{Record-weighted B-cubed F1}}\\"]
    bands = (r"$[0,.80)$", r"$[.80,.90)$", r"$[.90,.95)$", r"$[.95,1]$")
    for j, label in enumerate(bands):
        subset = [x for x in rows if sum(100 * x["F1"] >= v for v in (80, 90, 95)) == j]
        lines.append(line(label, subset))
    lines += [r"\midrule", line("All settings", rows),
              line("Distinct partitions", [x for x in rows if x["row"] == x["first_row"]]),
              r"\midrule", r"\multicolumn{7}{l}{\textit{Absolute relative error among failures}}\\"]
    bands = (r"$(5\%,10\%]$", r"$(10\%,25\%]$", r"$(25\%,100\%]$", r"$>100\%$")
    for j, label in enumerate(bands, 1):
        subset = [x for x in rows if sum(100 * x["error"] > v for v in (5, 10, 25, 100)) == j]
        lines.append(line(label, subset))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    rows = grid()
    check(rows)
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    for path, content in ((ROOT / "decisions.csv", output.getvalue()),
                          (Path("data/tables/strata.tex"), table(rows))):
        if args.rebuild:
            path.write_bytes(content.encode("utf-8"))
        assert path.read_text(encoding="utf-8") == content, path

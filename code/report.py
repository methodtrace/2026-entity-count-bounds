"""Build the table of the papers, summary counts and both figures from the results.

The figures are written as TikZ source, so they are text files that can be
compared line by line. Coordinates come from exact fractions where the
certificates provide them and are printed with four decimals.
"""

from collections import Counter
from fractions import Fraction as F
from itertools import groupby
from json import loads
from math import ceil, floor
from pathlib import Path
from statistics import median

from outputs import lines, rows, write

TBL = Path("data/tables")
FIG = Path("data/figures")
STYLE = r"""\definecolor{mcbound}{HTML}{0A5FB4}
\definecolor{mcbroad}{HTML}{97A3A9}
\definecolor{mcdot}{HTML}{E64F00}
\definecolor{mcfail}{HTML}{EFF4F6}
\definecolor{mcrule}{HTML}{79858A}
"""


def tex(name, body):
    write(TBL / (name + ".tex"), "".join(" & ".join(map(str, r)) + r"\\" + "\n" for r in body))


def at(x, y):
    return f"({float(x):.4f},{float(y):.4f})"


def draw_cddb(frame):
    """Same records, scoring rule and algorithm. Exact scores in both panels."""
    certs = lines("disclosures.jsonl")
    out = [STYLE + r"\begin{tikzpicture}[font=\footnotesize]"]
    wide, step = F(23, 4), F(11, 25)  # panel width and row height in centimeters
    for panel, cut in enumerate(("0.45", "0.5")):
        index, = [i for i, r in enumerate(frame)
                  if (r["data"], r["method"], r["cut"]) == ("CDDB", "center", cut)]
        row, cert = frame[index], certs[index]
        K, N = int(row["K"]), int(row["N"])
        spans = [(F(row["base_lo"]), F(row["base_hi"]))]
        spans += [(F(cert[v]["exact"]["value"]), F(cert[v]["upper"])) for v in ("maximum", "compact")]
        spans.append((F(row["lo"]), F(row["hi"])))
        left = panel * F(13, 2)

        def x(v):
            return left + wide * (v + F(1, 2)) / 9

        top = 4 * step
        out.append(rf"\fill[mcfail] {at(x(5), 0)} rectangle {at(left + wide, top)};")
        out.append(rf"\draw[dashed] {at(x(5), 0)} -- {at(x(5), top)};")
        out.append(rf"\draw[mcrule] {at(left, 0)} -- {at(left + wide, 0)};")
        for tick in (0, 2, 4, 5, 6, 8):
            out.append(rf"\draw[mcrule] {at(x(tick), 0)} -- ++(0,-0.07) node[below,black] {{{tick}}};")
        out.append(rf"\node[anchor=base west] at {at(left, top + F(3, 20))} "
                   rf"{{\textbf{{Threshold {float(cut):.2f}}}\quad F1 {float(row['F1']):.4f}}};")
        for j, (name, (lo, hi)) in enumerate(zip(("Totals", "Max", "Short", "Full"), spans)):
            y = top - step * (j + F(1, 2))
            a, b, seen = (100 * (1 - F(K) / t) for t in (lo, hi, N))
            assert F(-1, 2) < a <= seen <= b < F(17, 2)
            if not panel:
                out.append(rf"\node[anchor=east] at {at(left - F(1, 10), y)} {{{name}}};")
            out.append(rf"\draw[mcbound,line width=2pt] {at(x(a), y)} -- {at(x(b), y)};")
            for end in (a, b):
                out.append(rf"\draw[mcbound,line width=1pt] {at(x(end), y - F(1, 10))} -- ++(0,0.2);")
            out.append(rf"\filldraw[mcdot,draw=white,line width=0.5pt] {at(x(seen), y)} circle[radius=0.085];")
    mid = F(49, 8)
    out.append(rf"\node at {at(mid, F(-7, 10))} {{Undercount as a percentage of the candidate count}};")
    y = F(-23, 20)
    out += [rf"\draw[mcbound,line width=2pt] {at(F(9, 5), y)} -- ++(0.6,0) node[right,black] {{Certified range}};",
            rf"\fill[mcdot] {at(F(28, 5), y)} circle[radius=0.085] node[right=2pt,black] {{Reference error}};",
            rf"\draw[dashed] {at(F(87, 10), y)} -- ++(0.6,0) node[right] {{5\% boundary}};",
            r"\end{tikzpicture}"]
    write(FIG / "cddb.tex", "\n".join(out) + "\n")


def ticks(lo, hi):
    """Three to six round values that fall inside the range."""
    for step in (F(m) * F(10) ** e for e in range(-4, 4) for m in (1, 2, 5)):
        found = [step * i for i in range(ceil(lo / step), floor(hi / step) + 1)]
        if len(found) <= 6:
            return found


def draw_intervals(frame):
    out = [STYLE + r"\begin{tikzpicture}[font=\scriptsize]"]
    wide, high = F(17, 5), F(27, 10)
    for panel, (name, group) in enumerate(groupby(frame, key=lambda r: r["data"])):
        group = sorted(group, key=lambda r: (F(r["ratio"]), F(r["F1"])))
        left, base = (panel % 3) * F(89, 20), -(panel // 3) * F(18, 5)
        K = [int(r["K"]) for r in group]
        N = int(group[0]["N"])
        spans = {kind: [((k - F(r[kind + "hi"])) / N, (k - F(r[kind + "lo"])) / N) for k, r in zip(K, group)]
                 for kind in ("base_", "")}
        low, top = min(a for a, _ in spans["base_"]), max(b for _, b in spans["base_"])
        pad = (top - low) / 16
        low, top = low - pad, top + pad

        def x(i):
            return left + wide * (i + F(3, 2)) / 54

        def y(v):
            return base + high * (v - low) / (top - low)

        out.append(rf"\node[anchor=base west] at {at(left, base + high + F(1, 10))} {{\textbf{{{name}}}}};")
        out.append(rf"\draw[mcrule] {at(left, base + high)} -- {at(left, base)} -- {at(left + wide, base)};")
        for i, label in ((0, 1), (25, 26), (51, 52)):
            out.append(rf"\draw[mcrule] {at(x(i), base)} -- ++(0,-0.06) node[below,black] {{{label}}};")
        for v in ticks(low, top):
            out.append(rf"\draw[mcrule] {at(left, y(v))} -- ++(-0.06,0) node[left,black] {{{float(v):g}}};")
        out.append(rf"\draw[dotted] {at(left, y(0))} -- {at(left + wide, y(0))};")
        for kind, color, width in (("base_", "mcbroad", "1.6pt"), ("", "mcbound", "0.9pt")):
            for i, (a, b) in enumerate(spans[kind]):
                out.append(rf"\draw[{color},line width={width}] {at(x(i), y(a))} -- {at(x(i), y(b))};")
        for i, k in enumerate(K):
            out.append(rf"\filldraw[mcdot,draw=white,line width=0.3pt] {at(x(i), y(F(k - N, N)))} circle[radius=0.042];")
    out.append(rf"\node[rotate=90] at {at(F(-11, 10), F(-9, 20))} {{Count error / reference count}};")
    out.append(rf"\node at {at(F(131, 20), F(-43, 10))} "
               r"{Setting, ordered by reported count within each file};")
    y = F(18, 5)
    out += [rf"\draw[mcbroad,line width=2.4pt] {at(F(11, 5), y)} -- ++(0.6,0) node[right,black] {{Totals and scores}};",
            rf"\draw[mcbound,line width=1.6pt] {at(F(28, 5), y)} -- ++(0.6,0) node[right,black] {{With histogram}};",
            rf"\fill[mcdot] {at(F(91, 10), y)} circle[radius=0.06] node[right=2pt,black] {{Observed error}};",
            r"\end{tikzpicture}"]
    write(FIG / "intervals.tex", "\n".join(out) + "\n")


def results():
    x = rows("intervals.csv")
    assert len(x) == 312
    for r in x:
        gap = int(r["N"]) - int(r["K"])
        assert int(r["sign"]) in (0, (gap > 0) - (gap < 0))
    win = []
    for name, g in groupby(x, key=lambda r: r["data"]):
        z = max(g, key=lambda r: float(r["F1"]))
        win.append([name, *(f"{int(z[k]):,}" for k in "DKN"), *(f"{float(z[k]):.4f}" for k in ("Q", "R", "F1")),
                    *(f"{float(z[k]):,.1f}" for k in ("lo", "hi"))])
    print("Median fractional width reduction", median(float(r["reduction"]) for r in x if r["reduction"]))
    print("Largest cluster", max(int(r["M"]) for r in x))
    for kind in ("base_", "", "rounded_"):
        print(kind or "hist", median((float(r[kind + "hi"]) - float(r[kind + "lo"])) / int(r["N"]) for r in x))
    tex("winners", win)
    draw_intervals(x)
    draw_cddb(x)


def directions(x, full):
    """Repeated outputs, and whether the lower score names the direction of a failure."""
    digests, seen = loads(Path("data/results/partitions.json").read_text(encoding="utf-8")), Counter()
    distinct, failing, named = set(), set(), Counter()
    for r, c in zip(x, full, strict=True):
        k, n, q, s = int(r["K"]), int(r["N"]), F(c["Q"]), F(c["R"])
        output = digests[r["data"]][seen[r["data"]]]
        seen[r["data"]] += 1
        high, fails = 2 * q * s / (q + s) >= F(9, 10), 20 * abs(k - n) > n
        if high:
            distinct.add((r["data"], output))
        if fails:
            agrees = (q < s and k < n) or (s < q and n < k)
            named.update(all=1, all_named=agrees, high=high, high_named=high and agrees)
            if high:
                failing.add((r["data"], output))
    print("Distinct outputs with F1 of at least .90, and failures", len(distinct), len(failing))
    print("Failures whose direction the lower score names", dict(named))
    assert (len(distinct), len(failing)) == (113, 37)
    assert dict(named) == {"all": 226, "all_named": 219, "high": 46, "high_named": 46}


def tolerances():
    """Failures of several relative tolerances, and how many each report certifies."""
    x, full, part = rows("intervals.csv"), lines("certificates.jsonl"), lines("disclosures.jsonl")
    body, high = [], Counter()
    for percent in (1, 2, 5, 10, 20):
        count = [0] * 5
        for r, c, p in zip(x, full, part, strict=True):
            k, n, d = int(r["K"]), int(r["N"]), int(r["D"])
            q, s = F(c["Q"]), F(c["R"])
            totals = (d * s, d * s) if d * q == k else (max(F(0), k - d * (1 - s)), min(d * s, k + d * (1 - q)))
            spans = [(F(n), F(n)), totals]
            spans += [(F(z["exact"]["value"]), F(z["upper"])) for z in (p["maximum"], p["compact"], c)]
            outside = [(100 + percent) * hi < 100 * k or (100 - percent) * lo > 100 * k for lo, hi in spans]
            count = [a + b for a, b in zip(count, outside)]
            if percent == 5 and 2 * q * s / (q + s) >= F(9, 10):
                high.update(settings=1, fail=outside[0], short=outside[3], full=outside[4])
        body.append([rf"{percent}\%", *count])
    tex("tolerance", body)
    print("Failures and certified failures by tolerance", body)
    print("F1 of at least .90 at the 5% tolerance", dict(high))
    directions(x, full)
    assert [r[1:] for r in body][2] == [226, 71, 101, 141, 149]


def audits():
    a = rows("audit_simulation.csv")
    assert len(a) == 192

    def get(g, n, gamma, key, field):
        v, = [r[field] for r in g if (r["n"], r["gamma"], r["method"]) == (str(n), str(gamma), key)]
        return f"{100 * float(v):.1f}"

    body = []
    for name, g in groupby(a, key=lambda r: r["data"]):
        g = list(g)
        body.append([name, g[0]["L"], get(g, 100, 1, "wald", "coverage"), get(g, 100, 1, "joint_hist", "coverage"),
                     *(get(g, 1000, 1, k, "width_median") for k in ("scores_hist", "credit", "direct", "joint_hist")),
                     get(g, 1000, 2, "wald", "coverage"), get(g, 1000, 2, "joint_hist", "width_median")])
    tex("audit", body)
    for method in dict.fromkeys(r["method"] for r in a):
        g = [r for r in a if r["method"] == method]
        print(method, {k: (min(float(r[k]) for r in g), max(float(r[k]) for r in g))
                       for k in ("coverage", "empty", "hist_bind")})


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    results()
    tolerances()
    audits()

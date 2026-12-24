"""Common source-data routines for the six public files.

Run benchmark_histograms.py or benchmark_sensitivity.py from the project
root. Both commands verify data/source-files.sha256 before reading records.

Every decision about a link is made in integers. Term weights use logarithms
from Python's decimal module, which rounds correctly on every platform, and
are stored as multiples of 2**-45. Similarities are exact integer sums rounded
to multiples of 2**-40. Equal similarities are therefore equal everywhere, and
ties go to the pair that comes first in the file.
"""

from argparse import ArgumentParser
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction as F
from hashlib import sha256
from math import isqrt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from outputs import read

CUTS = [round(0.30 + 0.05 * i, 2) for i in range(13)]
SEED = 23
ONE = 2**40  # similarity 1


def source_arguments(description):
    parser = ArgumentParser(description=description)
    parser.add_argument("jed", type=Path, help="path to the pinned pyJedAI checkout")
    parser.add_argument("spl", type=Path, help="path to the pinned splink_datasets checkout")
    parser.add_argument("--output-dir", type=Path, help="write the rebuilt files to a separate directory")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to retain the numerical checks.")
    if args.output_dir and args.output_dir.resolve() == Path("data/results").resolve():
        parser.error("Choose an output directory separate from the frozen reference files.")
    check_sources(args.jed, args.spl)
    return args


def check_sources(jed, spl):
    roots = {"jed": Path(jed), "spl": Path(spl)}
    lines = read("data/source-files.sha256").splitlines()
    if len(lines) != 10:
        raise ValueError("Expected ten files in the source manifest.")
    for line in lines:
        expected, relative = line.split()
        repo, name = relative.split("/", 1)
        path = roots[repo] / name
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")
    print(f"Verified {len(lines)} source files.", flush=True)


def finish(name, text, output_dir):
    """Compare a rebuilt file with the release byte for byte and optionally save it."""
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / name).write_bytes(text.encode("utf-8"))
    same = (Path("data/results") / name).read_bytes() == text.encode("utf-8")
    print(f"{name}: {'identical to the release' if same else 'DIFFERENT from the release'}", flush=True)
    return same


def components(n, i, j):
    graph = csr_matrix((np.ones(len(i), dtype=np.int8), (i, j)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def closure(n, pairs):
    a = np.asarray(pairs, dtype=np.int64)
    return components(n, a[:, 0], a[:, 1])


def from_pairs(path, gt, sep, key, header):
    d = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False, encoding_errors="replace")
    d = d.loc[:, [c for c in d.columns if not c.startswith("Unnamed")]]
    g = pd.read_csv(gt, sep=sep, header=header, dtype=str)
    row = {v: i for i, v in enumerate(d[key])}
    assert len(row) == len(d), "record ids repeat"
    pairs = [(row[a], row[b]) for a, b in zip(g.iloc[:, 0], g.iloc[:, 1]) if a in row and b in row]
    print(
        path,
        "pairs naming a record that is not in the file:",
        len(g) - len(pairs),
        "of",
        len(g),
        flush=True,
    )
    return d.drop(columns=key), closure(len(d), pairs)


def load(name, jed, spl):
    der = f"{jed}/data/der"
    if name == "Cora":
        return from_pairs(f"{der}/cora/cora.csv", f"{der}/cora/cora_gt.csv", "|", "Entity Id", None)
    if name == "CDDB":
        return from_pairs(f"{der}/cddb/cddb.csv", f"{der}/cddb/gt.csv", ",", "id", 0)
    if name == "Abt-Buy":
        return from_pairs(f"{der}/abtbuy/abtbuy.csv", f"{der}/abtbuy/gt.csv", ",", "id", 0)
    if name == "Restaurant":
        t = f"{jed}/data/test/der"
        return from_pairs(f"{t}/restaurantProfiles.csv", f"{t}/duplicates.csv", "|", "id", None)
    if name == "Febrl 3":
        d = pd.read_csv(
            f"{spl}/data/febrl/dataset3.csv",
            dtype=str,
            keep_default_na=False,
            skipinitialspace=True,
        )
        d.columns = [c.strip() for c in d.columns]
        return d.drop(columns="rec_id"), pd.factorize(d.rec_id.str.extract(r"rec-(\d+)-")[0])[0]
    d = pd.read_parquet(f"{spl}/data/historical_figures_with_errors_50k.parquet").fillna("")
    keep = ["full_name", "dob", "birth_place", "postcode_fake", "gender", "occupation"]
    return d[keep], pd.factorize(d.cluster)[0]


NAMES = ["Cora", "CDDB", "Abt-Buy", "Restaurant", "Febrl 3", "Historical people"]


def terms(text):
    """Counts of three-letter pieces inside words, each word padded with a space."""
    out = Counter()
    for word in text.lower().split():
        word = f" {word} "
        out.update(word[i : i + 3] for i in range(max(1, len(word) - 2)))
    return out


def vectors(text):
    """Unit TF-IDF vectors as integers in multiples of 2**-45.

    A term has weight (1 + ln count) * (1 + ln((1 + n)/(1 + documents with it))).
    """
    docs = [terms(str(t)) for t in text]
    n = len(docs)
    spread = Counter(term for doc in docs for term in doc)
    column = {term: i for i, term in enumerate(sorted(spread))}
    with localcontext() as ctx:
        ctx.prec = 50

        def fixed(ratio):
            return int((1 + (Decimal(ratio[0]) / Decimal(ratio[1])).ln()) * 2**60)

        idf = {m: fixed((1 + n, 1 + m)) for m in set(spread.values())}
        tf = {c: fixed((c, 1)) for c in {c for doc in docs for c in doc.values()}}
    data, index, start = [], [], [0]
    for doc in docs:
        weight = [tf[c] * idf[spread[term]] for term, c in doc.items()]
        norm = isqrt(sum(w * w for w in weight)) or 1
        data += [((w << 46) // norm + 1) >> 1 for w in weight]
        index += [column[term] for term in doc]
        start.append(len(data))
    x = csr_matrix((np.array(data, dtype=np.int64), np.array(index), np.array(start)),
                   shape=(n, len(column)))
    x.sort_indices()
    return x


def similarity(x, i, j):
    """Exact inner products of the listed rows, rounded to multiples of 2**-40."""
    def part(f):
        return csr_matrix((f(x.data), x.indices, x.indptr), shape=x.shape)

    high, low = part(lambda v: v >> 22), part(lambda v: v & (2**22 - 1))

    def dot(a, b, s):
        return np.asarray(a[i[s]].multiply(b[j[s]]).sum(axis=1), dtype=np.int64).ravel()

    out = np.zeros(len(i), dtype=np.int64)
    for k in range(0, len(i), 50000):
        s = slice(k, k + 50000)
        middle = dot(high, low, s) + dot(low, high, s) + (dot(low, low, s) >> 22)
        total = (dot(high, high, s) << 16) + (middle >> 6)  # multiples of 2**-62
        out[s] = (total + 2**21) >> 22
    return out


def links(d):
    """Keep i < j at or above the lowest cutoff, strongest first, ties by (i, j)."""
    x = vectors(d.astype(str).agg(" ".join, axis=1))
    # Floating products only shortlist pairs, with a margin far above their error.
    approx = csr_matrix((x.data * 2.0**-45, x.indices, x.indptr), shape=x.shape)
    rows, cols = [], []
    for a in range(0, x.shape[0], 256):
        s = (approx[a : a + 256] @ approx.T).tocoo()
        ok = (s.data >= CUTS[0] - 1e-3) & (s.row + a < s.col)
        rows.append(s.row[ok] + a)
        cols.append(s.col[ok])
    i, j = (np.concatenate(v).astype(np.int64) for v in (rows, cols))
    score = similarity(x, i, j)
    keep = reaches(score, CUTS[0])
    i, j, score = i[keep], j[keep], score[keep]
    order = np.lexsort((j, i, -score))
    return i[order], j[order], score[order]


def reaches(score, cut):
    """Integer test of score >= cut for a cutoff in multiples of .05."""
    return score * 20 >= round(20 * cut) * ONE


def center(n, e, merge):
    """Hassanzadeh et al. 2009: scan links from the strongest; merge=True joins clusters that share a record."""
    role, lab, up = np.zeros(n, int), np.arange(n), list(range(n))

    def find(x):
        while up[x] != x:
            up[x] = up[up[x]]
            x = up[x]
        return x

    for i, j in zip(e[0].tolist(), e[1].tolist()):
        if role[i] == 0 and role[j] == 0:
            role[i], role[j], lab[j] = 1, 2, i
            up[find(j)] = find(i)
        else:
            if role[i] != 1 and role[j] == 1:
                i, j = j, i
            if role[i] == 1 and role[j] == 0:
                role[j], lab[j] = 2, i
                up[find(j)] = find(i)
            elif role[i] == 1 and role[j] == 2 and merge:
                up[find(j)] = find(i)
    return np.array([find(x) for x in range(n)]) if merge else lab


def pivot(n, e, order):
    """Correlation clustering by random pivots: a record takes every unassigned neighbor (Ailon et al. 2008)."""
    near = [[] for _ in range(n)]
    for i, j in zip(e[0].tolist(), e[1].tolist()):
        near[i].append(j)
        near[j].append(i)
    lab = np.full(n, -1)
    for i in order:
        if lab[i] < 0:
            lab[i] = i
            for j in near[i]:
                if lab[j] < 0:
                    lab[j] = i
    return lab


def scores(truth, lab):
    """Exact counts and scores, each rounded once to the nearest double."""
    cell = Counter(zip(truth.tolist(), lab.tolist()))
    t, k = Counter(truth.tolist()), Counter(lab.tolist())
    D, N, K = len(truth), len(t), len(k)
    by_size = Counter()
    for (i, j), s in cell.items():
        by_size[t[i], k[j], s] += 1
    p = sum(F(c * s * s, kj) for (ti, kj, s), c in by_size.items()) / D
    r = sum(F(c * s * s, ti) for (ti, kj, s), c in by_size.items()) / D

    def pairs(sizes):
        return sum(s * (s - 1) // 2 for s in sizes)

    same = pairs(cell.values())
    return dict(D=D, N=N, K=K, BP=float(p), BR=float(r), ratio=K / N,
                pp=same / max(pairs(k.values()), 1), pr=same / pairs(t.values()),
                F=float(2 * p * r / (p + r)))


def at_cut(task):
    n, e, cut, order = task
    keep = reaches(e[2], cut)
    s = [v[keep] for v in e]
    return [("components", cut, components(n, s[0], s[1])), ("center", cut, center(n, s, False)),
            ("merge-center", cut, center(n, s, True)), ("pivot", cut, pivot(n, s, order))]


def grid(n, e, pool):
    """Sweep inclusive cutoffs in archive order with the same pivot order."""
    order = np.random.default_rng(SEED).permutation(n).tolist()
    for group in pool.map(at_cut, [(n, e, cut, order) for cut in CUTS]):
        yield from group

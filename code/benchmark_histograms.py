"""Rebuild the six files from pinned sources and compare to the released outputs.

Run from the project root with these source revisions.
PYJEDAI  https://github.com/AI-team-UoA/pyJedAI  eb446095f921af3207bbefd570cc65e818194419
SPLINK   https://github.com/moj-analytical-services/splink_datasets  75876d806d9eff72072d21878150ee50a96d5f41
    python3 code/benchmark_histograms.py PYJEDAI SPLINK [--output-dir PATH]

The command checks the ten source hashes in data/source-files.sha256, rebuilds
histograms.json and partitions.json, and requires both to match the release byte
for byte. An optional separate directory receives the rebuilt copies.
No raw records or individual assignments are written.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from public_data import NAMES, finish, grid, links, load, source_arguments


def hist(seq):
    return {str(t): v for t, v in sorted(Counter(map(int, seq)).items())}


def patterns(y, z):
    """Count distinct multisets of (fragment size, containing cluster size)."""
    counts = np.bincount(z).tolist()
    by_entity = [[] for _ in range(int(y.max()) + 1)]
    for (i, j), s in Counter(zip(y.tolist(), z.tolist())).items():
        by_entity[i].append((s, counts[j]))
    dist = Counter(tuple(sorted(r)) for r in by_entity)
    return [[count, [list(pair) for pair in pattern]] for pattern, count in sorted(dist.items())]


def rebuild(name, jed, spl, pool):
    """A digest fixes membership up to relabeling, even for tied size patterns."""
    d, y = load(name, jed, spl)
    assert not pd.isna(y).any()
    y = pd.factorize(y, sort=False)[0]
    n, e = len(d), links(d)
    out, hashes = dict(truth=hist(np.bincount(y)), graphs=[]), []
    for method, cut, labels in grid(n, e, pool):
        # First occurrence in original row order, serialized as little-endian int64.
        z = pd.factorize(labels, sort=False)[0]
        hashes.append(sha256(z.astype("<i8", copy=False).tobytes()).hexdigest())
        out["graphs"].append(dict(method=method, cut=cut, clusters=hist(np.bincount(z)),
                                  patterns=patterns(y, z)))
    print(f"{name}: {len(e[0])} links, {len(hashes)} settings, {len(set(hashes))} distinct partitions",
          flush=True)
    return out, hashes


def main():
    args = source_arguments(__doc__)
    summaries, hashes = {}, {}
    with ProcessPoolExecutor() as pool:
        for name in NAMES:
            summaries[name], hashes[name] = rebuild(name, args.jed, args.spl, pool)
    print("Distinct file-partition pairs", sum(len(set(ids)) for ids in hashes.values()))
    same = [finish("histograms.json", json.dumps(summaries, separators=(",", ":")) + "\n", args.output_dir),
            finish("partitions.json", json.dumps(hashes, indent=2) + "\n", args.output_dir)]
    if not all(same):
        raise SystemExit("The rebuilt partitions do not match the release.")


if __name__ == "__main__":
    main()

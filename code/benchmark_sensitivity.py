"""Two post hoc sensitivity checks, kept separate from the 312 settings.
python3 code/benchmark_sensitivity.py PYJEDAI SPLINK [--output-dir PATH]
Require sensitivity.json to match the release byte for byte. An optional separate
directory receives the rebuilt copy. Source revisions are in benchmark_histograms.py.
"""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from public_data import CUTS, finish, grid, links, load, reaches, scores, similarity, source_arguments, vectors


def stats(y, z, method, cut):
    r = scores(np.asarray(y), np.asarray(z))
    f = r.pop("F")
    return dict(r, method=method, cut=cut, F=f)


def no_soc(jed, spl):
    d, y = load("Febrl 3", jed, spl)
    n, e = len(d), links(d.drop(columns="soc_sec_id"))
    with ProcessPoolExecutor() as pool:
        return [stats(y, z, method, cut) for method, cut, z in grid(n, e, pool)]


def product(jed, spl):
    """Title cosine with mutual nearest neighbors across the two stores."""
    d, y = load("Abt-Buy", jed, spl)
    ids = pd.read_csv(
        Path(jed) / "data/der/abtbuy/abtbuy.csv", usecols=["id"], encoding_errors="replace"
    ).id
    left = np.flatnonzero(ids < 100000)
    right = np.flatnonzero(ids >= 100000)
    assert (len(left), len(right)) == (1081, 1080)
    a = similarity(vectors(d["name"]), np.repeat(left, len(right)), np.tile(right, len(left)))
    a = a.reshape(len(left), len(right))
    # The first row in file order wins a tie, in either direction.
    best_r, best_l = a.argmax(axis=1), a.argmax(axis=0)
    mutual = best_l[best_r] == np.arange(len(left))
    out = []
    for cut in [0.0] + CUTS:
        keep = mutual & reaches(a[np.arange(len(left)), best_r], cut)
        z = np.arange(len(d))
        z[right[best_r[keep]]] = left[keep]
        out.append(stats(y, z, "mutual-title", cut))
    return out


if __name__ == "__main__":
    args = source_arguments(__doc__)
    results = {"Abt-Buy": product(args.jed, args.spl), "Febrl 3": no_soc(args.jed, args.spl)}
    for name, rows in results.items():
        print(name, "best in grid", max((r for r in rows if r["cut"] > 0), key=lambda r: r["F"]))
    print("Abt-Buy with no threshold", results["Abt-Buy"][0])
    print("Abt-Buy at 0.30", results["Abt-Buy"][1])
    if not finish("sensitivity.json", json.dumps(results, indent=2) + "\n", args.output_dir):
        raise SystemExit("The rebuilt sensitivity results do not match the release.")

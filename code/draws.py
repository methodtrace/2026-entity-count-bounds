"""Random samples made with whole numbers only, so that every machine draws the same ones.

NumPy's multinomial sampler takes decisions on floating-point products. Some of
those products fall exactly on a whole number, and processors that multiply and
add in one step then round them differently. Here a unit is drawn as a uniform
integer and looked up in a table of cumulative integer weights.
"""

import numpy as np


def sample_counts(seed, weights, size, repeats):
    """How often each row is drawn, for `repeats` samples of `size` draws with replacement.

    Row j has probability weights[j] / sum(weights). Weights are whole numbers.
    """
    exact = [int(w) for w in weights]
    assert all(a == b and a > 0 for a, b in zip(exact, weights))
    edges = np.cumsum(np.array(exact, dtype=np.int64))
    total, rows = int(edges[-1]), len(exact)
    rng = np.random.default_rng(seed)
    out = np.empty((repeats, rows), dtype=np.int64)
    for r in range(repeats):
        units = rng.integers(0, total, size=size, dtype=np.int64)
        out[r] = np.bincount(np.searchsorted(edges, units, side="right"), minlength=rows)
    return out

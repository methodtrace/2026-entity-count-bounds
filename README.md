# Sharp Bounds on Entity Counts from B-Cubed Scores: computational artifact

Code and result files for the paper "Sharp Bounds on Entity Counts from B-Cubed
Scores" by Prashant Chaudhary and Kapil Khandelwal.

## Identifiers

- This version (1.0.0): https://doi.org/10.5281/zenodo.25582902
- All versions: https://doi.org/10.5281/zenodo.25582901
- Preprint: arXiv:2612.41778, https://doi.org/10.48550/arXiv.2612.41778
- Published version: none yet
- Repository: https://github.com/methodtrace/2026-entity-count-bounds, tag `v1.0.0`

## Run it

    sh run.sh

This builds a private Python environment inside this folder, checks the stored
results, downloads the public benchmark files, redoes the matching, rebuilds
every result, table and figure, and compares each rebuilt file with the stored
one byte for byte. The last line should read `ALL CLEAR`. It needs git and an
internet connection, and takes a few minutes. Nothing outside this folder changes.

`sh run.sh check`, `sh run.sh rebuild` and `sh run.sh raw` run one part each.
The check needs no packages and also works as `python3 code/run_all.py check`.
On Windows, install `code/requirements.txt` with Python 3.12 and run
`python code/run_all.py`.

## What is here

| Folder | Contents |
|---|---|
| `code/` | `frontier.py` computes the bounds and `quick_bound.py` the version without an optimizer. `simplex.py` is the exact solver. `verify.py` checks every certificate without either. `cross_check.py` recomputes the tables and the examples in the text on its own. `matchers.py` evaluates the two current matchers, and `matcher_models.py` is the program that ran them. |
| `data/results/` | Size histograms, partition digests, certificates, decisions and simulation summaries |
| `data/source-files.sha256` | Digests of the ten public input files |
| `data/tables/`, `data/figures/` | The generated tables and figures of the paper, as LaTeX and TikZ source |
| `MANIFEST.sha256` | Digest of every file in the release |

## Why the results repeat exactly

Bounds are exact fractions. Record similarities are integers, so ties are real
ties. Random samples are drawn as whole numbers (`draws.py`), so every
processor draws the same ones. Simulated quantities are stored to six decimals,
far coarser than the differences between mathematical libraries.

The neural matchers are the one exception. Their scores change with the processor
and retraining the classifier can change its output, so `run.sh` does not repeat
that step. `matcher_histograms.json` and `matcher_repeats.json` in `data/results/`
store the fragment patterns and partition digest of every output, and everything
computed from them is exact.

## Citation

Use the "Cite this repository" button or `CITATION.cff`.

## License

Code is licensed under Apache-2.0 (`LICENSE`). Result files, tables and figures
are licensed under CC BY 4.0 (`LICENSE-DATA`).

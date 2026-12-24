"""Check the results, or rebuild every result and compare it with the release.

    python3 code/run_all.py           everything below, about five minutes
    python3 code/run_all.py check     verify the released results as they stand
    python3 code/run_all.py rebuild   regenerate all results, tables and figures
    python3 code/run_all.py raw       download the public files and redo the matching

The release is never modified. All work happens on a copy in build/. A rebuilt
file passes only if every byte equals the released one. Independent steps run
side by side on all cores. "check" needs only the Python standard library.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
from pathlib import Path
import os
import shutil
import subprocess
import sys
import time
import zipfile

HOME = Path(__file__).resolve().parent.parent
BUILD, LOGS, RAW = HOME / "build", HOME / "build" / "logs", HOME / "sources"
WORK = BUILD / "work"
OUT = HOME / "results.zip"
CORES = os.cpu_count() or 1
COPIED = ("code", "data")
CHECKS = ("check_hull", "cross_check", "finite_grid", "verify", "decisions", "quick_bound", "audit_records",
          "test_completion", "finite_examples", "audit_example", "matchers")
# Steps in one line do not depend on each other. Lines run in order.
STAGES = (
    (("winning_credits",), ("experiment",), ("disclosure",), ("capped",), ("test_examples",),
     ("audit_example", "--compare"), ("matchers", "--rebuild")),
    (("selection",), ("decisions", "--rebuild")),
    (("audit_simulation",),),
    (("audit_records", "--rebuild"), ("audit_yield",)),
    (("report",),),
)
GENERATED = ("data/results/audit_records.csv", "data/results/audit_simulation.csv",
             "data/results/audit_yield.csv", "data/results/capped.json",
             "data/results/certificates.jsonl",
             "data/results/decisions.csv", "data/results/disclosures.jsonl",
             "data/results/intervals.csv", "data/results/matcher_repeats.csv", "data/results/matcher_splits.csv",
             "data/results/matchers.csv", "data/results/selection.json",
             "data/results/winner_credits.csv", "data/figures/cddb.tex",
             "data/figures/intervals.tex", "data/tables/audit.tex",
             "data/tables/matchers.tex",
             "data/tables/records.tex", "data/tables/strata.tex",
             "data/tables/tolerance.tex", "data/tables/winners.tex")
FROM_RAW = ("data/results/histograms.json", "data/results/partitions.json",
            "data/results/sensitivity.json")
SOURCES = {
    "jed": ("https://github.com/AI-team-UoA/pyJedAI", "eb446095f921af3207bbefd570cc65e818194419"),
    "spl": ("https://github.com/moj-analytical-services/splink_datasets",
            "75876d806d9eff72072d21878150ee50a96d5f41"),
}
report, failed = [], []


def say(text=""):
    print(text, flush=True)
    report.append(text)


def run(label, args, cwd=WORK):
    log = LOGS / (label.replace(" ", "-") + ".log")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", GIT_TERMINAL_PROMPT="0", PYTHONUTF8="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1")
    env.pop("PYTHONOPTIMIZE", None)
    start = time.monotonic()
    with log.open("w", encoding="utf-8") as file:
        try:
            code = subprocess.run(list(map(str, args)), cwd=cwd, env=env, stdout=file,
                                  stderr=subprocess.STDOUT).returncode
        except OSError as error:
            file.write(f"{error}\n")
            code = 127
    say(f"{'PASS' if code == 0 else 'FAIL'}  {label:<32} {time.monotonic() - start:7.1f} s")
    if code:
        failed.append(label)
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines()[-6:]:
            say(f"        {line}")
    return code == 0


def together(prefix, steps, width):
    with ThreadPoolExecutor(width) as pool:
        return all(list(pool.map(lambda s: run(f"{prefix} {s[0]}", (sys.executable, f"code/{s[0]}.py", *s[1:])),
                                 steps)))


def compare(names):
    for name in names:
        new = WORK / name
        same = new.is_file() and new.read_bytes() == (HOME / name).read_bytes()
        say(f"{'IDENTICAL' if same else 'DIFFERENT'}  {Path(name).name}")
        if not same:
            failed.append(f"compare {Path(name).name}")


def check():
    say("\nChecks on the released results")
    together("check", [(name,) for name in CHECKS], CORES)


def rebuild():
    say("\nRebuild from the size histograms")
    for name in GENERATED:
        (WORK / name).unlink()
    for stage in STAGES:
        if not together("rebuild", stage, 2 if CORES > 2 else 1):
            say("Stopped, because later steps need this one.")
            return
    say("\nChecks on the rebuilt results")
    together("recheck", [(name,) for name in CHECKS], CORES)
    say("\nRebuilt files against the release, byte for byte")
    compare(GENERATED)


def download(label, wanted):
    url, commit = SOURCES[label]
    target = RAW / label
    if all((target / name).is_file() for name in wanted):
        say(f"PASS  source files {label} are already here")
        return True
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    git = ("git", "-C", target)
    commands = (
        ("git", "init", "-q", target),
        (*git, "sparse-checkout", "set", "--no-cone", *(f"/{name}" for name in wanted)),
        (*git, "config", "core.autocrlf", "false"),
        (*git, "fetch", "-q", "--depth", "1", "--filter=blob:none", url, commit),
        (*git, "remote", "add", "origin", url),
        (*git, "config", "remote.origin.promisor", "true"),
        (*git, "config", "remote.origin.partialclonefilter", "blob:none"),
        (*git, "checkout", "-q", commit),
    )
    return all(run(f"download {label} {i} of {len(commands)}", c, HOME) for i, c in enumerate(commands, 1))


def raw():
    say("\nMatching from the raw public files")
    wanted = {label: [] for label in SOURCES}
    for line in (HOME / "data/source-files.sha256").read_text(encoding="utf-8").splitlines():
        label, name = line.split()[1].split("/", 1)
        wanted[label].append(name)
    if not all([download(label, names) for label, names in wanted.items()]):
        say("The source files could not be downloaded. This step needs git and a connection.")
        return
    for name in FROM_RAW:
        (WORK / name).unlink(missing_ok=True)
    # The scripts compare with the copy in data/results, so they get a fresh one.
    for name in FROM_RAW:
        shutil.copyfile(HOME / name, WORK / name)
    for script in ("benchmark_histograms", "benchmark_sensitivity"):
        run(f"raw {script}", (sys.executable, f"code/{script}.py", RAW / "jed", RAW / "spl",
                              "--output-dir", BUILD / "raw"))
    for name in FROM_RAW:
        made = BUILD / "raw" / Path(name).name
        if made.is_file():
            shutil.copyfile(made, WORK / name)
        else:
            (WORK / name).unlink()
    compare(FROM_RAW)


def intact():
    """The release lists the digest of every shipped file."""
    listing = HOME / "MANIFEST.sha256"
    if not listing.is_file():
        return
    entries = [line.split("  ", 1) for line in listing.read_text(encoding="utf-8").splitlines()]
    bad = [name for digest, name in entries if not (HOME / name).is_file()
           or sha256((HOME / name).read_bytes()).hexdigest() != digest]
    say(f"{len(entries) - len(bad)} of {len(entries)} files match the release")
    for name in bad:
        say(f"CHANGED {name}")
        failed.append(f"changed {name}")


def main():
    parts = {"check": (check,), "rebuild": (rebuild,), "raw": (raw,), "all": (check, raw, rebuild)}
    choice = sys.argv[1] if len(sys.argv) > 1 else "all"
    if choice not in parts or len(sys.argv) > 2:
        raise SystemExit(__doc__)
    if not __debug__:
        raise SystemExit("Run without -O")
    if sys.version_info < (3, 11):
        raise SystemExit("Python 3.11 or later is required.")
    if choice != "check":
        for line in (HOME / "code/requirements.txt").read_text(encoding="utf-8").split():
            name, wanted = line.split("==")
            try:
                found = metadata.version(name)
            except metadata.PackageNotFoundError:
                found = "missing"
            if found != wanted:
                raise SystemExit(f"{name} is {found}, but {wanted} is required. Use run.sh, or run\n"
                                 f"    {sys.executable} -m pip install -r code/requirements.txt")
    try:
        BUILD.mkdir(exist_ok=True)
        (BUILD / "running").mkdir()
    except FileExistsError:
        raise SystemExit(f"Another run is active, or one was interrupted. If none is active, delete {BUILD}")
    try:
        OUT.unlink(missing_ok=True)
        for folder in (WORK, LOGS, BUILD / "raw"):
            shutil.rmtree(folder, ignore_errors=True)
        LOGS.mkdir()
        for name in COPIED:
            shutil.copytree(HOME / name, WORK / name, ignore=shutil.ignore_patterns("__pycache__"))
        say(f"Entity count bounds, {choice}, " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
        intact()
        start = time.monotonic()
        for part in parts[choice]:
            part()
        say(f"\nFinished in {(time.monotonic() - start) / 60:.1f} minutes")
        say("ALL CLEAR" if not failed else "PROBLEMS: " + ", ".join(failed))
        with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as file:
            file.writestr("report.txt", "\n".join(report) + "\n")
            for path in sorted(LOGS.iterdir()):
                file.write(path, f"logs/{path.name}")
            for name in GENERATED + FROM_RAW:
                if (WORK / name).is_file():
                    file.write(WORK / name, f"rebuilt/{Path(name).name}")
        print(f"Report and rebuilt files: {OUT}")
    finally:
        (BUILD / "running").rmdir()
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()

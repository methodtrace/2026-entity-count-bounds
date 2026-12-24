"""Read and write result files as the same bytes on every operating system."""

import csv
import io
import json
from pathlib import Path

ROOT = Path("data/results")


def read(path):
    return Path(path).read_text(encoding="utf-8")


def load(name):
    return json.loads(read(ROOT / name))


def lines(name):
    return [json.loads(line) for line in read(ROOT / name).splitlines()]


def rows(name):
    return list(csv.DictReader(io.StringIO(read(ROOT / name))))


def six(x):
    """Round a simulated quantity to six decimals before it is stored.

    Mathematical libraries differ in the last bit or two, near the fifteenth
    digit. Stored values are therefore the same on every machine.
    """
    return round(float(x), 6)


def write(path, text):
    """UTF-8 with plain newlines, also on Windows."""
    Path(path).write_bytes(text.encode("utf-8"))


def table(records):
    """CSV text of a list of dictionaries with the same keys."""
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return out.getvalue()

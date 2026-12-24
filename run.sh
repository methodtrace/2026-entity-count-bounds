#!/bin/sh
# Builds a private Python environment in this folder, then runs code/run_all.py.
# sh run.sh            check the release, redo the matching, rebuild and compare
# sh run.sh check      or rebuild, or raw, for one part
# Nothing outside this folder is changed.
cd "$(dirname "$0")" || exit 1
HERE=$(pwd)
export UV_CACHE_DIR="$HERE/tools/cache" UV_PYTHON_INSTALL_DIR="$HERE/tools/python"
export UV_NO_CONFIG=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE VIRTUAL_ENV
mkdir -p tools
digest() {
    if command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1"; else sha256sum "$1"; fi | cut -d " " -f 1
}
PY="$HERE/tools/env/bin/python"
UV=""
if [ -x tools/uv ]; then
    UV="$HERE/tools/uv"
elif command -v uv >/dev/null 2>&1; then
    UV=$(command -v uv)
else
    echo "Downloading uv, a Python installer, into this folder"
    if curl -fsSL -o tools/get-uv.sh \
            https://github.com/astral-sh/uv/releases/download/0.11.32/uv-installer.sh \
        && [ "$(digest tools/get-uv.sh)" = 43aff33a967fe40e8c17949d8c85c65bc43f3b5c94742393c957f56ab5ba80f4 ] \
        && UV_UNMANAGED_INSTALL="$HERE/tools" sh tools/get-uv.sh -q; then
        UV="$HERE/tools/uv"
    else
        echo "That did not work. Trying the Python already installed"
    fi
fi
if [ -n "$UV" ]; then
    [ -x "$PY" ] || "$UV" venv -q --managed-python --python 3.12 tools/env || exit 1
    "$UV" pip install -q --python "$PY" --only-binary :all: -r code/requirements.txt || exit 1
else
    python3 -c 'import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 13))' || {
        echo "Install Python 3.12, or uv from https://docs.astral.sh/uv/" >&2; exit 1; }
    [ -x "$PY" ] || python3 -m venv tools/env || exit 1
    "$PY" -m pip install -q --only-binary :all: -r code/requirements.txt || exit 1
fi
exec "$PY" code/run_all.py "$@"

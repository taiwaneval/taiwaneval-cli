#!/bin/sh
# Run from the standalone project root with uv and Git.
set -eu
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for extra in base calc context all; do
    uv venv --python 3.12 "$work/$extra"
    python="$work/$extra/bin/python"
    spec=.
    if [ "$extra" != base ]; then spec=".[$extra]"; fi
    uv pip install --python "$python" "$spec"
    "$work/$extra/bin/taiwaneval" eval --help >/dev/null
    "$python" -I - "$extra" <<'PY'
from importlib.metadata import version
from importlib.util import find_spec
import sys

extra = sys.argv[1]
assert (find_spec("inspect_ai") is not None) == (extra in ("calc", "all"))
assert (find_spec("context_tw") is not None) == (extra in ("context", "all"))
assert find_spec("taiwaneval") is None
if extra in ("context", "all"):
    assert version("context-tw") == "1.1.0"
PY
done

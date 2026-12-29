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
from importlib.metadata import distribution
from importlib.util import find_spec
import json
import sys

extra = sys.argv[1]
assert (find_spec("inspect_ai") is not None) == (extra in ("calc", "all"))
assert (find_spec("context_tw") is not None) == (extra in ("context", "all"))
assert find_spec("taiwaneval") is None
if extra in ("context", "all"):
    from taiwaneval_cli import PINS

    source = json.loads(distribution("context-tw").read_text("direct_url.json"))
    assert source["vcs_info"]["commit_id"] == PINS["context-tw"]
PY
done

#!/usr/bin/env bash
# Copy Dan's proof-state environment from a checkout of his fork, or verify the pinned copies.
#
#   bash code/strategy-decomposition/pinned/fetch.sh            # copy from $ND_RL_FORK_DAN (default ~/.cache/nd-rl/fork_dan)
#   bash code/strategy-decomposition/pinned/fetch.sh --verify   # check every file's sha256 against MANIFEST.json
#
# The copy refuses a checkout whose HEAD differs from the commit recorded in MANIFEST.json.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$HERE/../../.venv/bin/python}
SRC=${ND_RL_FORK_DAN:-$HOME/.cache/nd-rl/fork_dan}
FILES="state_env.py lean_tok.py nd2lean.py nd_verify/__init__.py nd_verify/verify.py"

manifest() { "$PY" -c "import json,sys; m=json.load(open('$HERE/MANIFEST.json')); print(eval(sys.argv[1]))" "$1"; }

verify() {
    local bad=0 want have
    for f in $FILES; do
        want=$(manifest "m['files']['$f']")
        have=$(shasum -a 256 "$HERE/$f" | cut -d' ' -f1)
        if [ "$want" != "$have" ]; then echo "MISMATCH $f"; bad=1; fi
    done
    if [ "$bad" = 0 ]; then echo "pinned/ matches MANIFEST.json"; fi
    return "$bad"
}

if [ "${1:-}" = "--verify" ]; then verify; exit $?; fi

head=$(git -C "$SRC" rev-parse HEAD)
want=$(manifest "m['source']['git_head']")
if [ "$head" != "$want" ]; then
    echo "fork checkout is at $head; MANIFEST.json pins $want" >&2
    exit 1
fi
for f in $FILES; do
    mkdir -p "$HERE/$(dirname "$f")"
    cp -p "$SRC/$f" "$HERE/$f"
done
verify

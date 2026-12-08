#!/usr/bin/env bash
# math_weights.sh <ckpt>   (POD side; run by math_job.sh in the foreground and by math_queue.sh as a prefetch)
# Make $MODELS_ROOT/<ckpt> present and verified: math_fetch.sh at the commit pinned in checkpoints.csv, then
# math_lib.py verify-weights (commit, shard count, bytes; VERIFY_SHA=1, the default, also every shard's sha256 against
# the hub's LFS sha256). Writes <dir>/.verified (the verification JSON) on success; a directory with a matching
# .verified is not checked again. Exit 0 = verified. env: MP_ROOT, MODELS_ROOT, CKPT_CSV, VERIFY_SHA, PY.
set -uo pipefail
CK=${1:?usage: math_weights.sh <ckpt>}
MP=${MP_ROOT:-/workspace/mp}; MODELS=${MODELS_ROOT:-/workspace/models}; PY=${PY:-python}
CSV=${CKPT_CSV:-$MP/checkpoints.csv}
P=$(cd "$(dirname "$0")" && pwd)
export HF_HOME=${HF_HOME:-/workspace/.hf} HF_HUB_DISABLE_TELEMETRY=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0
row=$($PY - "$CSV" "$CK" <<'EOF'
import csv, sys
r = {x["name"]: x for x in csv.DictReader(open(sys.argv[1]))}.get(sys.argv[2])
print("" if r is None else " ".join([r["repo"], r["commit"], r["n_shards"], r["weight_bytes"]]))
EOF
)
[ -n "$row" ] || { echo "UNKNOWN_CKPT $CK"; exit 2; }
read -r REPO COMMIT NSH WBYTES <<< "$row"
MD=$MODELS/$CK
if [ -f "$MD/.complete" ] && grep -q "\"commit_got\": \"$COMMIT\"" "$MD/.verified" 2>/dev/null; then
  echo "WEIGHTS_OK $CK (verified before: $(cut -c1-160 "$MD/.verified"))"; exit 0
fi
echo "$(date -u +%FT%TZ) fetch $REPO@$COMMIT -> $MD"
bash "$P/math_fetch.sh" "$REPO" "$COMMIT" "$CK" || { echo "FETCH_FAILED $CK"; exit 1; }
SHA=(); [ "${VERIFY_SHA:-1}" = 1 ] && SHA=(--sha256)
out=$($PY "$P/math_lib.py" verify-weights "$MD" "$REPO" "$COMMIT" "$NSH" "$WBYTES" "${SHA[@]}"); rc=$?
echo "$out"
if [ $rc = 0 ]; then echo "$out" > "$MD/.verified"; echo "WEIGHTS_OK $CK"; else echo "WEIGHTS_BAD $CK"; fi
exit $rc

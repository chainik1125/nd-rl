#!/usr/bin/env bash
# math_fetch.sh <repo> <revision> <dirname> [file ...]   (POD side)
# Dan's pod/olmo32/fetch.sh (nd-takehome 8e744a89) with two changes: the models root is $MODELS_ROOT (default
# /workspace/models, his fixed path) so that the dry run can use a local folder, and the repo / revision reach the
# python one-liner as arguments instead of being pasted into its source. Downloads a checkpoint (or the named
# files) to $MODELS_ROOT/<dirname>; one download per directory (flock on <dir>.lock: a prefetch and a job may race);
# writes .sha (the hub's commit for <revision>) and .complete. Public repos: no token is read or sent.
R=$1; V=$2; D=${MODELS_ROOT:-/workspace/models}/$3; shift 3
[ -f "$D/.complete" ] && exit 0
mkdir -p "$D"; exec 9> "$D.lock"; flock 9   # one download per directory (prefetch and job may race)
[ -f "$D/.complete" ] && exit 0
t0=$(date +%s)
if [ $# -gt 0 ]; then hf download "$R" "$@" --revision "$V" --local-dir "$D" > /dev/null || exit 1
else hf download "$R" --revision "$V" --local-dir "$D" --exclude "*.png" "*.bin" "*.pth" > /dev/null || exit 1; fi
${PY:-python} -c "import sys; from huggingface_hub import HfApi; print(HfApi().model_info(sys.argv[1], revision=sys.argv[2]).sha)" "$R" "$V" > "$D/.sha" || exit 1
echo "fetched $R@$V ($(cat "$D/.sha")) in $(( $(date +%s) - t0 )) s, $(du -sh "$D" | cut -f1)"; touch "$D/.complete"

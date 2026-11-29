#!/bin/sh
# Launch the detached worker on the pod. Usage: sh run.sh <pod-id> <session> [extra pod_worker.py args, e.g. --max-hours 7 --keep]
# The worker uploads every finished job to the bucket and removes its own pod on DONE (unless --keep).
set -e
. "$(dirname "$0")/common.sh"
POD=$1; SESSION=$2; shift 2 || { echo "usage: run.sh <pod-id> <session> [worker args]"; exit 1; }
sshinfo "$POD" || exit 1
$SSH root@$IP ". /workspace/figures/runpod/remote_env.sh && mkdir -p /workspace/out && cd /workspace/figures && \
  nohup python3 pod_worker.py --manifest /workspace/manifests/$SESSION.jsonl --session $SESSION --out /workspace/out $* \
  > /workspace/out/$SESSION.log 2>&1 < /dev/null & sleep 3; tail -3 /workspace/out/$SESSION.log"
echo "launched. poll: $SSH root@$IP 'tail -3 /workspace/out/$SESSION.log'   |   results: sh pull.sh $SESSION"

#!/bin/bash
# Run remote_setup.sh on the pod (Lean, deps, runpodctl, checkpoints, bucket probe, smoke test, throughput probe).
# Usage: sh setup.sh <pod-id>      (push.sh first)
set -e -o pipefail
. "$(dirname "$0")/common.sh"
POD=$1; [ -n "$POD" ] || { echo "usage: setup.sh <pod-id>"; exit 1; }
sshinfo "$POD" || exit 1
$SSH root@$IP 'mkdir -p /workspace/out; bash /workspace/figures/runpod/remote_setup.sh > /workspace/out/setup.log 2>&1; RC=$?; cat /workspace/out/setup.log; exit $RC'
echo "setup OK on $POD" 

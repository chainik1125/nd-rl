#!/bin/sh
# Push + setup + launch one session on a pod that up.sh created. Usage: sh session.sh <pod-id> <session> [--with-t72] [worker args]
# Then, for a watched session: caffeinate -i sh watch.sh <pod-id> <session>   (pulls over SSH and removes the pod on ALL DONE)
set -e
HERE=$(dirname "$0"); POD=$1; SESSION=$2; shift 2 || { echo "usage: session.sh <pod-id> <session> [--with-t72] [worker args]"; exit 1; }
T72=""; [ "$1" = "--with-t72" ] && { T72="--with-t72"; shift; }
sh "$HERE/push.sh" "$POD" "$SESSION" $T72
bash "$HERE/setup.sh" "$POD"
sh "$HERE/run.sh" "$POD" "$SESSION" "$@"

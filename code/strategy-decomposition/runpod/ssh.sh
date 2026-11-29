#!/usr/bin/env bash
# Run one command on a pod this harness created. Usage: bash ssh.sh POD_ID 'command ...'
# Resolves the address like push.sh (common.sh sshinfo, with the pod-record fallback). Bash, not zsh:
# zsh does not word-split $SSH (2026-11-29).
set -eo pipefail
pod=${1:?usage: ssh.sh POD_ID 'command'}
shift
. "$(dirname "$0")/../../figures/runpod/common.sh"
sshinfo "$pod"
exec $SSH "root@$IP" "$@"

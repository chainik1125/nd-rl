#!/usr/bin/env bash
# Copy a prepared, content-addressed bundle to an existing pod. Does not start jobs.
# rsync without -o/-g: the pod's root filesystem refuses chown, which made -a exit 23 (2026-11-29).
set -eo pipefail
pod=${1:?usage: push.sh POD_ID LOCAL_BUNDLE}
bundle=${2:?missing bundle directory}
. "$(dirname "$0")/../../figures/runpod/common.sh"
id=$(shasum -a 256 "$bundle/SHA256SUMS" | cut -d' ' -f1)
remote="/workspace/chain-recovery/bundles/$id"
sshinfo "$pod"
$SSH "root@$IP" "mkdir -p '$remote'"
rsync -rltz --files-from=<(cut -c67- "$bundle/SHA256SUMS"; echo SHA256SUMS) \
    -e "$RSYNC_E" "$bundle/" "root@$IP:$remote/"
$SSH "root@$IP" "cd '$remote' && echo '$id  SHA256SUMS' | sha256sum -c - && sha256sum -c --quiet SHA256SUMS"
echo "$remote"

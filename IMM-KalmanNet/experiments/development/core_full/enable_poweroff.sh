#!/usr/bin/env bash
set -euo pipefail
TASK_OUTPUT=${1:?Usage: bash enable_poweroff.sh /absolute/experiment/output}
if [[ "$TASK_OUTPUT" != /* ]]; then echo 'Please supply an absolute experiment output path.'; exit 2; fi
# Root executes only this fixed shell watcher, never experiment-generated code.
# User-created flag only authorizes the already-requested final poweroff.
sudo systemd-run --unit=immkn-experiment-poweroff --collect \
  /bin/bash -c 'while [[ ! -f "$1/SHUTDOWN_READY" ]]; do sleep 30; done; sync; exec /usr/bin/systemctl poweroff' \
  immkn-poweroff "$TASK_OUTPUT"
echo 'Poweroff watcher enabled. Cancel with: sudo systemctl stop immkn-experiment-poweroff'

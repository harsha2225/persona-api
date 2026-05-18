#! /usr/bin/bash

set -euo pipefail

function q { squeue -u $USER -o "%15i %9u %13P %40j %2t %10M %10m %3C %R"; }

q
jobs=$(q | (grep -P "$USER-persona-batch" || true) | awk '{print $1}')
jobs=$(echo $jobs)
if [[ -n "$jobs" ]]; then
  echo "canceling jobs: $jobs"
  scancel $jobs
else
  echo "no jobs found"
fi

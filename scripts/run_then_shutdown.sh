#!/usr/bin/env bash
# Run a long job on a cloud box, save its log, then power the machine off so it
# stops billing. Start it inside tmux so it survives an ssh disconnect:
#
#   tmux new -s run
#   bash scripts/run_then_shutdown.sh python -m project.run_machine_translation ...
#
# The shutdown has a 10 minute delay; cancel it with `sudo shutdown -c`.
set -uo pipefail

mkdir -p logs_runs
LOG="logs_runs/$(date +%Y%m%d_%H%M%S).log"
echo "logging to $LOG"
echo "cmd: $*" > "$LOG"
"$@" 2>&1 | tee -a "$LOG"
echo "exit code: ${PIPESTATUS[0]}" | tee -a "$LOG"

sudo shutdown -h +10 "job finished, shutting down in 10 min (cancel: sudo shutdown -c)"

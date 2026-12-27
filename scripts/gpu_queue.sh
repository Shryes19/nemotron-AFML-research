#!/usr/bin/env bash
# One GPU, one queue: runs jobs from outputs/gpu_queue.txt strictly one after another, so jobs
# from different threads can never overlap. Before each job it waits until no other GPU job
# (d2_full.sh, d2_ceiling.sh, any train_d2.py / train_sft.py) is running.
#
#   start (once):  nohup bash scripts/gpu_queue.sh > /dev/null 2>&1 &
#   add a job:     echo "bash scripts/d2_contrastive_pilot.sh" >> outputs/gpu_queue.txt
#   see status:    tail -n 20 outputs/gpu_queue.log ; cat outputs/gpu_queue.txt
#
# Each line is one shell command, run from the repo folder. Lines starting with # are skipped.
# The runner exits after 24 h with an empty queue.
set -u
cd "$(dirname "$0")/.."
mkdir -p outputs
Q=outputs/gpu_queue.txt LOG=outputs/gpu_queue.log LOCK=outputs/.gpu_queue.lock
touch "$Q"
if pgrep -f "bash scripts/gpu_queue.sh" | grep -vq "^$$\$"; then
    echo "$(date '+%F %T') another gpu_queue.sh is already running; exiting" >> "$LOG"; exit 0
fi
busy() { pgrep -f "scripts/d2_full.sh|scripts/d2_ceiling.sh|python scripts/train_(d2|sft).py" > /dev/null; }
idle=0
echo "$(date '+%F %T') queue runner started (pid $$)" >> "$LOG"
while true; do
    while busy; do sleep 60; done
    job=$(flock "$LOCK" bash -c "grep -v '^\s*\(#\|$\)' '$Q' | head -n 1")
    if [ -z "$job" ]; then
        idle=$((idle + 1)); [ "$idle" -ge 1440 ] && break; sleep 60; continue
    fi
    idle=0
    flock "$LOCK" python3 - "$Q" "$job" <<'PY'
import sys
path, job = sys.argv[1], sys.argv[2]
lines = open(path).read().splitlines()
for i, l in enumerate(lines):
    if l.strip() == job.strip():
        del lines[i]; break
open(path, "w").write("\n".join(lines) + ("\n" if lines else ""))
PY
    echo "$(date '+%F %T') START  $job" >> "$LOG"
    bash -c "$job"
    rc=$?   # save before $(date) below resets $?
    echo "$(date '+%F %T') END (exit $rc)  $job" >> "$LOG"
done
echo "$(date '+%F %T') queue empty for 24 h; runner stopped" >> "$LOG"

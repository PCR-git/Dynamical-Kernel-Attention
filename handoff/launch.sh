#!/bin/bash
# Start one worker (handoff/run_list.sh) per GPU on a working copy of a run list, in the background (nohup), so the
# runs continue after the terminal closes. The list in handoff/lists/ is never modified: the workers consume
# <out>/queue_<list name>.txt, a copy made on the first launch (a later launch resumes that copy).
#
#     bash handoff/launch.sh handoff/lists/stage1.txt 0 1 2      # GPUs 0, 1 and 2
#
# Progress: tail -f runs/queue.log. Runs still to start: cat runs/queue_stage1.txt.
set -u
LIST=$1; shift
OUT=${OUT:-runs}
cd "$(dirname "$0")/.."
mkdir -p "$OUT"
QUEUE="$OUT/queue_$(basename "$LIST" .txt).txt"
[ -f "$QUEUE" ] || cp "$LIST" "$QUEUE"
for GPU in "$@"; do
  nohup bash handoff/run_list.sh "$QUEUE" "$GPU" "$OUT" > "$OUT/worker_gpu$GPU.out" 2>&1 &
  echo "worker on GPU $GPU: pid $!"
done

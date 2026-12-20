#!/bin/bash
# One worker: runs the lines of a queue file one at a time on one GPU, taking each line off the file as it starts
# it (several workers can share one queue file: the file is locked while a line is taken). Lines: "<preset> <dataset>";
# lines starting with # and blank lines are skipped. A run that exits with an error is appended to <queue>.failed and
# the worker goes on. Logs: <out>/logs/<preset>.log per run, <out>/queue.log for the whole queue.
#
#     bash handoff/run_list.sh <queue file> <gpu index> [out dir, default runs]
#
# Run it from the repository root, inside the Python environment of RUNBOOK.md (PY overrides the interpreter).
set -u
QUEUE=$1; GPU=$2; OUT=${3:-runs}
PY=${PY:-python}
cd "$(dirname "$0")/.."
mkdir -p "$OUT/logs"
LOG="$OUT/queue.log"
while true; do
  LINE=$(flock "$QUEUE.lock" bash -c "while true; do L=\$(head -1 '$QUEUE' | tr -d '\r'); [ -s '$QUEUE' ] || exit 0; sed -i 1d '$QUEUE'; case \"\$L\" in ''|\#*) continue;; esac; echo \"\$L\"; exit 0; done")
  [ -z "$LINE" ] && break
  set -- $LINE
  PRESET=$1; DATASET=$2
  echo "$(date '+%Y-%m-%d %H:%M') [gpu $GPU] start $PRESET ($DATASET)" >> "$LOG"
  CUDA_VISIBLE_DEVICES=$GPU $PY train_lm.py --dataset "$DATASET" --preset "$PRESET" --compile --name "$PRESET" \
      --out-dir "$OUT" > "$OUT/logs/$PRESET.log" 2>&1
  RC=$?
  echo "$(date '+%Y-%m-%d %H:%M') [gpu $GPU] done $PRESET (exit $RC)" >> "$LOG"
  [ $RC -ne 0 ] && echo "$PRESET $DATASET" >> "$QUEUE.failed"
done
echo "$(date '+%Y-%m-%d %H:%M') [gpu $GPU] queue empty" >> "$LOG"

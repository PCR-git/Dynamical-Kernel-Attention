#!/bin/bash
# Copy the small result files of every run (metrics, results, extrapolation tables, logs; no checkpoints or plots)
# into results/<name>/, ready to commit on a results branch (RUNBOOK.md, step 6).
#
#     bash handoff/collect_results.sh <your name> [out dir, default runs]
set -u
NAME=$1; OUT=${2:-runs}
cd "$(dirname "$0")/.."
DEST="results/$NAME"
mkdir -p "$DEST"
cp "$OUT/queue.log" "$DEST/" 2>/dev/null
for f in "$OUT"/queue_*.txt "$OUT"/queue_*.txt.failed; do [ -f "$f" ] && cp "$f" "$DEST/"; done
cp -r "$OUT/logs" "$DEST/" 2>/dev/null
for dir in "$OUT"/*/*__*/; do
  rel=${dir#"$OUT"/}
  mkdir -p "$DEST/$rel"
  find "$dir" -maxdepth 1 -type f \( -name "*.json" -o -name "*.txt" \) -exec cp {} "$DEST/$rel" \;
done
echo "collected into $DEST: $(find "$DEST" -type f | wc -l) files, $(du -sh "$DEST" | cut -f1)"

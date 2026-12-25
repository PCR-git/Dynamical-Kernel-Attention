"""
Re-evaluate the finished PG-19 runs whose extrapolation.txt predates the within-book protocol (2026-12-25:
eval_extrapolation.py now cuts PG-19's test books into spans, never across books; before, the stream was cut into blocks
across books). For a queue's "script" line (no arguments; the queue gives it the held GPU). Each run is claimed with a
lock directory, so several queues can run this script at once and share the runs; the old file is kept as
extrapolation_crossbook.txt. Runs still training are left to their queue's own evaluation (new protocol). Exits 0.

    python evals/reeval_pg19.py
"""
import glob
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(REPO, "..", "runs", "pg19")
SKIP = ("oldkernel", "drop", ".diag", "nan_", "stall")      # superseded, cut, or diagnostic runs
LENGTHS = ["512", "1024", "2048", "4096", "8192"]


def needs(d):
    ex = os.path.join(d, "extrapolation.txt")
    if any(x in os.path.basename(d) for x in SKIP) or not os.path.exists(ex) or not glob.glob(f"{d}/lm_epoch_*.pt"):
        return False
    with open(ex) as f:
        return "within books" not in f.readline()


done = 0
for d in sorted(glob.glob(os.path.join(ROOT, "*__*"))):
    if not needs(d):
        continue
    try:
        os.mkdir(os.path.join(d, ".reeval_claim"))           # another queue has it
    except FileExistsError:
        continue
    ex, old = os.path.join(d, "extrapolation.txt"), os.path.join(d, "extrapolation_crossbook.txt")
    if not os.path.exists(old):
        os.replace(ex, old)
    rc = subprocess.run([sys.executable, os.path.join(REPO, "eval_extrapolation.py"), "--lengths", *LENGTHS, d],
                        cwd=REPO).returncode
    print(f"{os.path.basename(d)}: exit {rc}", flush=True)
    if rc != 0 and not os.path.exists(ex):                     # keep the old result in place on a failure
        os.replace(old, ex)
    done += 1
print(f"re-evaluated {done} runs", flush=True)
sys.exit(0)

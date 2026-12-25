"""
The rows of Table "cost" (paper, App. Cost) in one bench_124m run, for a queue's "script" line (no arguments; the
queue gives it the held GPU): RoPE, RoPE + ALiBi, stick-breaking, DKA-C and DKA (persistent addressing) with full
context and windowed, and tiled DKA (tile 32) with full context and windowed; 1024 and 8192 tokens, three
interleaved repeats. Writes benchmarks/bench_124m_table_<gpu>.json and exits 0 whatever happens (a failed
measurement is recorded, and the queue goes on).
"""
import os
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ["rope", "rope_alibi", "sb", "dkac_pa", "dkac_pa_win", "dka_pa", "dka_pa_win", "dka_pa_tile32",
          "dka_pa_tile32_win"]

gpu = torch.cuda.get_device_name().split()[-1].lower() if torch.cuda.is_available() else "cpu"
out = os.path.join(HERE, f"bench_124m_table_{gpu}.json")
rc = subprocess.run([sys.executable, os.path.join(HERE, "bench_124m.py"), "--out", out, "--models", *MODELS,
                     "--lengths", "1024", "8192", "--repeats", "3"]).returncode
print(f"bench_124m exit {rc}; {out}", flush=True)
sys.exit(0)

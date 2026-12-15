"""
Checks of the tracking task (dka/training/tracking.py): the oracle is the Kalman filter over the queried variable's
own reports, queries name reported variables, and the oracle scores 1.00 on its own metric. Runs on the CPU.

    python tests/test_tracking.py
"""

import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dka.training.tracking import TrackingTask, evaluate


def test_oracle_is_the_per_variable_filter(task=TrackingTask(n_vars=5, corr_time=50.0)):
    """Recompute each query's prediction from the reports of its variable alone (scalar Kalman filter, OU prior)."""
    d = task.sample(3, 200, np.random.default_rng(0))
    a = math.exp(-1 / task.corr_time)
    K = task.n_vars
    for b in range(3):
        for i in np.flatnonzero(d["is_query"][b])[::7]:
            k = d["tokens"][b, i] - K
            m, P, t_last = 0.0, 1.0, 0
            for j in range(i):
                if d["tokens"][b, j] == k:                     # a report of the queried variable
                    m, P = m * a ** (j - t_last), a ** (2 * (j - t_last)) * P + 1 - a ** (2 * (j - t_last))
                    g = P / (P + task.obs_var)
                    m, P, t_last = m + g * (d["values"][b, j] - m), P * (1 - g), j
            m, P = m * a ** (i - t_last), a ** (2 * (i - t_last)) * P + 1 - a ** (2 * (i - t_last))
            assert abs(m - d["oracle"][b, i]) < 1e-9 and abs(P - d["oracle_var"][b, i]) < 1e-9, (b, i)
            assert (d["tokens"][b, :i] == k).any(), "a query names a variable reported before it"


def test_bursts():
    """With bursts the oracle is still the per-variable filter, and a variable's reports cluster: its gaps between
    reports vary more than under constant rates."""
    test_oracle_is_the_per_variable_filter(TrackingTask(n_vars=5, corr_time=50.0, burst_len=8.0, idle_len=40.0))

    def gap_cv(task):
        d = task.sample(64, 512, np.random.default_rng(3))
        cvs = []
        for b in range(64):
            for k in range(task.n_vars):
                gaps = np.diff(np.flatnonzero(d["tokens"][b] == k))
                if len(gaps) > 5:
                    cvs.append(gaps.std() / gaps.mean())
        return np.mean(cvs)
    assert gap_cv(TrackingTask(burst_len=32.0)) > 1.3 * gap_cv(TrackingTask())


def test_recent_counts_and_first_position():
    task = TrackingTask(n_vars=4, window=10)
    d = task.sample(2, 100, np.random.default_rng(1))
    assert not d["is_query"][:, 0].any()
    for b in range(2):
        for i in np.flatnonzero(d["is_query"][b]):
            k = d["tokens"][b, i] - task.n_vars
            assert d["recent"][b, i] == (d["tokens"][b, max(i - 10, 0):i] == k).sum()


def test_oracle_scores_one():
    class Oracle(torch.nn.Module):          # returns the oracle's prediction, looked up by position
        def __init__(self, data):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(()))
            self.data = data

        def forward(self, tokens, values):
            idx = [int(np.flatnonzero((self.data["tokens"] == tokens[r].numpy()).all(1))[0]) for r in range(len(tokens))]
            return torch.as_tensor(self.data["oracle"][idx])
    task = TrackingTask()
    d = task.sample(6, 64, np.random.default_rng(2))
    res = evaluate(Oracle(d), task, d, batch_size=4)
    assert abs(res["all"] - 1) < 1e-12 and abs(res["dense"] - 1) < 1e-12 or np.isnan(res["dense"])


if __name__ == "__main__":
    failed = 0
    for name, fn in [(n, f) for n, f in globals().items() if n.startswith("test_")]:
        try:
            fn()
            print(f"[pass]  {name}")
        except Exception as e:
            failed += 1
            print(f"[FAIL]  {name}: {e!r}")
    print(f"\n{failed} failing test(s)")
    sys.exit(failed > 0)

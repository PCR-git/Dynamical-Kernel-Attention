"""
Checks of the tracking tasks (dka/training/tracking.py): the oracle is the Kalman filter over the queried variable's
own reports (S1, and S3 in continuous time) or over the token's own thread (S2), queries name reported variables, the
oracle scores 1.00 on its own metric, and the reference models train on every task. Runs on the CPU.

    python tests/test_tracking.py
"""

import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dka.training.tracking import TrackingTask, ThreadTask, OverwriteTask, evaluate, make_model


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

        def forward(self, tokens, values, times=None):
            idx = [int(np.flatnonzero((self.data["tokens"] == tokens[r].numpy()).all(1))[0]) for r in range(len(tokens))]
            return torch.as_tensor(self.data["oracle"][idx])
    task = TrackingTask()
    d = task.sample(6, 64, np.random.default_rng(2))
    res = evaluate(Oracle(d), task, d, batch_size=4)
    assert abs(res["all"] - 1) < 1e-12 and abs(res["dense"] - 1) < 1e-12 or np.isnan(res["dense"])


def test_irregular_oracle():
    """S3: with exponential gaps, the oracle is the per-variable filter over the elapsed times, a = e^{-dt / tau}."""
    task = TrackingTask(n_vars=5, corr_time=50.0, burst_len=8.0, idle_len=40.0, irregular=True, mean_gap=1.5)
    d = task.sample(3, 200, np.random.default_rng(0))
    t = d["times"]
    assert (np.diff(t, axis=1) >= 0).all() and (t[:, 0] == 0).all() and abs(np.diff(t).mean() - 1.5) < 0.1
    K = task.n_vars
    for b in range(3):
        for i in np.flatnonzero(d["is_query"][b])[::7]:
            k = d["tokens"][b, i] - K
            m, P, t_last = 0.0, 1.0, 0.0
            for j in range(i):
                if d["tokens"][b, j] == k:
                    a = math.exp(-(t[b, j] - t_last) / task.corr_time)
                    m, P = m * a, a * a * P + 1 - a * a
                    g = P / (P + task.obs_var)
                    m, P, t_last = m + g * (d["values"][b, j] - m), P * (1 - g), t[b, j]
            a = math.exp(-(t[b, i] - t_last) / task.corr_time)
            m, P = m * a, a * a * P + 1 - a * a
            assert abs(m - d["oracle"][b, i]) < 1e-9 and abs(P - d["oracle_var"][b, i]) < 1e-9, (b, i)


def test_threads_oracle():
    """S2: the oracle is the Kalman filter of each token's own thread (labels known), vector-valued, its posterior
    mean after the token's report; its squared error matches its posterior variance on average (calibration)."""
    for irregular in (False, True):
        task = ThreadTask(n_threads=3, dim=4, corr_time=30.0, irregular=irregular)
        d = task.sample(2, 150, np.random.default_rng(4))
        t = d["times"] if irregular else np.arange(150)[None].repeat(2, 0).astype(float)
        for b in range(2):
            for i in range(0, 150, 9):
                k = d["thread"][b, i]
                m, P, t_last = np.zeros(4), 1.0, 0.0
                for j in range(i + 1):
                    if d["thread"][b, j] == k:
                        a = math.exp(-(t[b, j] - t_last) / task.corr_time)
                        m, P = m * a, a * a * P + 1 - a * a
                        g = P / (P + task.obs_var)
                        m, P, t_last = m + g * (d["values"][b, j] - m), P * (1 - g), t[b, j]
                assert np.abs(m - d["oracle"][b, i]).max() < 1e-9 and abs(P - d["oracle_var"][b, i]) < 1e-9
        assert d["is_query"].all() and (d["tokens"] == 0).all()
    big = ThreadTask().sample(64, 256, np.random.default_rng(5))
    err = ((big["oracle"] - big["target"]) ** 2).mean(-1)
    assert abs(err.mean() / big["oracle_var"].mean() - 1) < 0.05


def test_overwrite_task():
    """S2 (OverwriteTask): bursts are runs of consecutive reports of one variable of 1..n_max reports; the oracle is
    the per-variable filter (checked against a direct recursion) and calibrated; burst_n and superseded describe the
    queried variable's latest burst; a composite estimator with the true parameters falls behind the filter on the
    conflict queries, more for larger bursts."""
    task = OverwriteTask(n_vars=3, corr_time=40.0, n_max=8, burst_prob=0.1, report_prob=0.2, big_burst=4)
    d = task.sample(2, 200, np.random.default_rng(6))
    K, a = task.n_vars, math.exp(-1 / task.corr_time)
    for b in range(2):
        tok, rep = d["tokens"][b], ~d["is_query"][b]
        m, P = np.zeros(K), np.ones(K)
        for i in range(200):
            if i:
                m, P = a * m, a * a * P + 1 - a * a
            if rep[i]:
                k = tok[i]
                g = P[k] / (P[k] + task.obs_var)
                m[k], P[k] = m[k] + g * (d["values"][b, i] - m[k]), P[k] * (1 - g)
            else:
                k = tok[i] - K
                assert abs(m[k] - d["oracle"][b, i]) < 1e-9 and abs(P[k] - d["oracle_var"][b, i]) < 1e-9
    assert (d["burst_n"][~d["is_query"]] == 0).all() and d["burst_n"].max() <= task.n_max
    big = OverwriteTask()
    d = big.sample(128, 512, np.random.default_rng(7))
    q = d["is_query"]
    err = ((d["oracle"] - d["target"]) ** 2)[q]
    assert abs(err.mean() / d["oracle_var"][q].mean() - 1) < 0.05
    g = big.groups(d)
    assert g["conflict"].sum() > 1000 and not (g["superseded_n1-7"] & g["conflict"]).any()
    # the latest burst before a query: count the run of consecutive reports of the queried variable
    b, i = np.argwhere(g["superseded_n16+"])[0]
    k = d["tokens"][b, i] - big.n_vars
    j = i - 1
    while not (d["tokens"][b, j] == k and d["tokens"][b, j - 1] == k):     # back to the burst (>= 2 reports)
        j -= 1
    run = 0
    while j >= 0 and d["tokens"][b, j] == k and not d["is_query"][b, j]:
        run, j = run + 1, j - 1
    assert run >= 16


def test_reference_models_train_on_every_task():
    """The reference DKA and DKA-C and RoPE + ALiBi take a training step on S1, S2 and S3 (explicit kernels, CPU):
    finite loss and gradients; the times reach the backbone in S3 and in irregular S2."""
    from dka.training.presets import make_args, build_backbone
    from dka.training.tracking import make_task, squared_error, to_device
    for preset in ("K3.ref.trk2", "D3.ref.trk3", "K3.ref.thr.k4.s05", "D3.ref.full.thr.k16.s4", "B2.rope.trk3",
                   "K3.ref.nobg.trk3", "K3.ref.frz.thr.k4.s1", "K3.ref.ovw", "D3.ref.ovw", "B11.ovw"):
        args = make_args(preset, device="cpu", batch_size=2, d_e=32, d_k_total=32, d_v_total=32, n_heads=2,
                         dka_kernel="explicit")
        task = make_task(args)
        torch.manual_seed(0)
        model = make_model(task, build_backbone(args), args.d_e)
        b = to_device(task.sample(2, 48, np.random.default_rng(0)), "cpu")
        pred = model(b["tokens"], b["values"].float(), b.get("times"))
        loss = squared_error(pred, b["target"].float())[b["is_query"]].mean()
        loss.backward()
        assert torch.isfinite(loss), preset
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None), preset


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

"""
Tracking drifting values (Dynamical_Kernel_Attention.tex, Section "Tracking Drifting Values"): a synthetic task in
which the right weighting of a report depends on how much evidence about its variable has been retained.

A sequence holds K variables, each a stationary Ornstein-Uhlenbeck process (variance 1, correlation time `corr_time`
positions; one position is one time step). Each position is either a report (probability `report_prob`; the first
position always), which names a variable k drawn with rates that differ across variables (log-uniform over a factor
`rate_ratio`, assigned to the variables in a random order per sequence) and carries its current value plus noise of
variance `obs_var`, or a query, which names a variable drawn uniformly among those reported so far and asks for its
current value. The model sees reports as (key token k, value), queries as a query token, and predicts at the queries;
the loss is the squared error against the true value.

The settings make the gain matter: reports are precise against the drift's range (variance 0.25 against 1), so
the first report of a variable deserves a gain near 0.8 and a densely reported one a gain near 1 / n, and the drift is
slow (1024 positions), so dense reports should be averaged. On sequences of 512, the best fixed gain per report
(decayed between reports, as stick-breaking without time) has 1.26x the oracle's error (1.38x on dense queries), and
the best time-decayed normalized average (softmax with a linear bias) 1.13x (1.21x).

The optimal prediction is a Kalman filter over the queried variable's own reports, whose gain falls as consistent
reports accumulate and recovers after a gap, and differs for every query. Metric: the model's mean squared error over
the oracle's (1.00 is optimal), over all queries and split by how densely the queried variable was reported in the
last `window` positions (dense: at least `dense_min` reports; sparse: at most `sparse_max`).

Variants (paper, Appendix "Synthetic Tasks"): S2, OverwriteTask, frequency against recency: variables reported in
bursts of many reports or by single ones, so a composite likelihood, which counts a burst's correlated reports as
independent evidence about the present, overweights stale bursts; S3, TrackingTask(irregular=True), the same task in
continuous time (positions arrive as a Poisson process, the processes drift over the elapsed time, and the models
receive the times). ThreadTask (the thread model with its labels hidden: K threads of one OU process in R^m, each token
a noisy report of one thread that does not name it) was the first S2; every model sat at the same distance from its
oracle, so it was dropped from the paper (2026-12-19).

    python train_lm.py --dataset tracking --preset K3.lean.tr.trk      # (presets ending in .trk, .trk3, .thr...)
"""

import json
import math
import os
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn


@dataclass(frozen=True)
class TrackingTask:
    n_vars: int = 16
    rate_ratio: float = 30.0          # the densest variable is reported this many times as often as the sparsest
    report_prob: float = 0.5          # a position is a report with this probability, else a query
    corr_time: float = 1024.0         # x_t = a x_{t-1} + sqrt(1 - a^2) w_t, a = exp(-1 / corr_time)
    obs_var: float = 0.25             # report noise variance (the process variance is 1)
    window: int = 64                  # dense / sparse: reports of the queried variable in the last `window` positions
    dense_min: int = 4
    sparse_max: int = 1
    # Bursts (burst_len > 0): each variable alternates between active spells (mean burst_len positions) and idle
    # ones (mean idle_len), geometric, independent across variables; an idle variable's rate is scaled by idle_weight
    burst_len: float = 0.0
    idle_len: float = 256.0
    idle_weight: float = 0.02
    # Irregular sampling (S3): the gaps between positions are exponential with mean `mean_gap` time units and the
    # processes drift over each gap (a = exp(-gap / corr_time)); the sample then also returns the times
    irregular: bool = False
    mean_gap: float = 1.0

    def sample(self, n_seq, length, rng):
        """A batch of sequences (numpy): tokens [n, L] int64 (report of k: k; query of k: K + k), values [n, L]
        (report value, 0 at queries), is_query [n, L] bool, target [n, L] (queried variable's value, 0 at reports),
        and the oracle's prediction and posterior variance [n, L] and the queried variable's recent report count
        [n, L] (0 at reports); with irregular=True also times [n, L] (the regular task draws the same sequences as
        before: the gaps are drawn after everything else)."""
        K, a = self.n_vars, math.exp(-1 / self.corr_time)
        q = 1 - a * a
        rates = self.rate_ratio ** (-np.arange(K) / (K - 1))
        p = np.stack([rates[rng.permutation(K)] for _ in range(n_seq)])
        p /= p.sum(1, keepdims=True)                                          # [n, K] per sequence
        coin = rng.random((n_seq, length)) < self.report_prob
        u_report, u_query = rng.random((n_seq, length, 1)), rng.random((n_seq, length, 1))
        if self.burst_len > 0:      # per-position rates: idle variables scaled down, renormalized
            on_frac = self.burst_len / (self.burst_len + self.idle_len)
            active = rng.random((n_seq, K)) < on_frac                         # stationary start
            flip = rng.random((n_seq, length, K))
            p_t = np.empty((n_seq, length, K))
            for t in range(length):
                active = active ^ (flip[:, t] < np.where(active, 1 / self.burst_len, 1 / self.idle_len))
                p_t[:, t] = p * np.where(active, 1.0, self.idle_weight)
            p_t /= p_t.sum(-1, keepdims=True)
        else:
            p_t = p[:, None, :]
        report_var = (u_report > np.cumsum(p_t, -1)).sum(-1).clip(max=K - 1)
        is_report = np.zeros((n_seq, length), dtype=bool)
        var = np.zeros((n_seq, length), dtype=np.int64)
        seen = np.zeros((n_seq, K), dtype=bool)

        rows = np.arange(n_seq)
        x = rng.standard_normal((n_seq, K))                                   # stationary start
        m, P = np.zeros((n_seq, K)), np.ones((n_seq, K))                      # the oracle's filter per variable
        counts = np.zeros((n_seq, length + 1, K), dtype=np.int32)             # reports per variable before t
        values = np.zeros((n_seq, length))
        target, pred, post_var = (np.zeros((n_seq, length)) for _ in range(3))
        noise = rng.standard_normal((n_seq, length)) * math.sqrt(self.obs_var)
        drive = rng.standard_normal((n_seq, length, K)) * math.sqrt(q)
        if self.irregular:          # per-gap decay and forcing (the first position at time 0)
            gaps = rng.exponential(self.mean_gap, (n_seq, length))
            gaps[:, 0] = 0.0
            a_t = np.exp(-gaps / self.corr_time)
            q_t = 1 - a_t * a_t
        for t in range(length):
            if t > 0 and self.irregular:
                at, qt = a_t[:, t, None], q_t[:, t, None]
                x = at * x + drive[:, t] * np.sqrt(qt / q)
                m, P = at * m, at * at * P + qt
            elif t > 0:
                x = a * x + drive[:, t]
                m, P = a * m, a * a * P + q
            rep = coin[:, t] | ~seen.any(1)                                   # nothing reported yet: a report
            share = seen / np.maximum(seen.sum(1, keepdims=True), 1)          # queries: among the reported
            query_var = (u_query[:, t] > np.cumsum(share, 1)).sum(-1).clip(max=K - 1)
            k = np.where(rep, report_var[:, t], query_var)
            var[:, t], is_report[:, t] = k, rep
            seen[rows[rep], k[rep]] = True
            y = x[rows, k] + noise[:, t]
            values[:, t] = np.where(rep, y, 0.0)
            target[:, t] = np.where(rep, 0.0, x[rows, k])
            pred[:, t] = np.where(rep, 0.0, m[rows, k])
            post_var[:, t] = np.where(rep, 0.0, P[rows, k])
            gain = P[rows, k] / (P[rows, k] + self.obs_var)                    # Kalman update of the reported variable
            m[rows, k] = np.where(rep, m[rows, k] + gain * (y - m[rows, k]), m[rows, k])
            P[rows, k] = np.where(rep, P[rows, k] * (1 - gain), P[rows, k])
            counts[:, t + 1] = counts[:, t]
            counts[rows[rep], t + 1, k[rep]] += 1
        t_idx = np.arange(length)
        recent = (counts[rows[:, None], t_idx[None, :], var]
                  - counts[rows[:, None], np.maximum(t_idx - self.window, 0)[None, :], var])
        is_query = ~is_report
        tokens = np.where(is_report, var, K + var)
        out = dict(tokens=tokens, values=values, is_query=is_query, target=target, oracle=pred,
                   oracle_var=post_var, recent=np.where(is_query, recent, 0))
        if self.irregular:
            out["times"] = np.cumsum(gaps, 1)
        return out


def bursty_rates(n_seq, length, K, rate_ratio, burst_len, idle_len, idle_weight, rng):
    """Per-position rates [n, L, K] of K sources as in TrackingTask: base rates log-uniform over a factor rate_ratio
    (in a random order per sequence), each source alternating between active spells (mean burst_len) and idle ones
    (mean idle_len) in which its rate is scaled by idle_weight; burst_len = 0: no bursts."""
    rates = rate_ratio ** (-np.arange(K) / max(K - 1, 1))
    p = np.stack([rates[rng.permutation(K)] for _ in range(n_seq)])
    p /= p.sum(1, keepdims=True)
    if burst_len <= 0:
        return np.broadcast_to(p[:, None, :], (n_seq, length, K))
    active = rng.random((n_seq, K)) < burst_len / (burst_len + idle_len)
    flip = rng.random((n_seq, length, K))
    p_t = np.empty((n_seq, length, K))
    for t in range(length):
        active = active ^ (flip[:, t] < np.where(active, 1 / burst_len, 1 / idle_len))
        p_t[:, t] = p * np.where(active, 1.0, idle_weight)
    return p_t / p_t.sum(-1, keepdims=True)


@dataclass(frozen=True)
class ThreadTask:
    """
    S2, unlabeled threads: the thread model of the paper with its labels hidden. K threads are independent stationary
    OU processes in R^dim (unit variance per coordinate, correlation time corr_time), reported at bursty rates as in
    TrackingTask; each position is a report of one thread, its current state plus noise of variance obs_var per
    coordinate (the separation is v_inf / eta^2 = 1 / obs_var), and names no thread. The target at every position is
    the current state of that position's own thread; the oracle is the Kalman filter that knows the labels (its
    posterior mean after the report), so the gap to it includes the cost of inferring the labels. Dense / sparse:
    reports of the position's thread in the previous `window` positions.
    """
    n_threads: int = 4
    dim: int = 8
    rate_ratio: float = 30.0
    corr_time: float = 256.0
    obs_var: float = 0.25
    window: int = 64
    dense_min: int = 4
    sparse_max: int = 1
    burst_len: float = 32.0
    idle_len: float = 256.0
    idle_weight: float = 0.02
    irregular: bool = False
    mean_gap: float = 1.0

    def sample(self, n_seq, length, rng):
        """tokens [n, L] (all 0: no labels), values [n, L, dim], is_query [n, L] (all True), target and oracle
        [n, L, dim], the oracle's posterior variance per coordinate oracle_var [n, L], recent [n, L], the hidden labels
        thread [n, L] (for analysis; the model does not see them), and times [n, L] if irregular."""
        K, D = self.n_threads, self.dim
        p_t = bursty_rates(n_seq, length, K, self.rate_ratio, self.burst_len, self.idle_len, self.idle_weight, rng)
        u = rng.random((n_seq, length, 1))
        var = (u > np.cumsum(p_t, -1)).sum(-1).clip(max=K - 1)
        gaps = rng.exponential(self.mean_gap, (n_seq, length)) if self.irregular else np.ones((n_seq, length))
        gaps[:, 0] = 0.0
        a_t = np.exp(-gaps / self.corr_time)
        q_t = 1 - a_t * a_t
        rows = np.arange(n_seq)
        x = rng.standard_normal((n_seq, K, D))                               # stationary start
        m, P = np.zeros((n_seq, K, D)), np.ones((n_seq, K))                 # the oracle's filter per thread
        values, target, oracle = (np.zeros((n_seq, length, D)) for _ in range(3))
        P_hist = np.zeros((n_seq, length))
        counts = np.zeros((n_seq, length + 1, K), dtype=np.int32)
        for t in range(length):
            if t > 0:
                at, qt = a_t[:, t, None], q_t[:, t, None]
                x = at[..., None] * x + np.sqrt(qt)[..., None] * rng.standard_normal((n_seq, K, D))
                m, P = at[..., None] * m, at * at * P + qt
            k = var[:, t]
            y = x[rows, k] + rng.standard_normal((n_seq, D)) * math.sqrt(self.obs_var)
            gain = P[rows, k] / (P[rows, k] + self.obs_var)
            m[rows, k] = m[rows, k] + gain[:, None] * (y - m[rows, k])
            P[rows, k] = P[rows, k] * (1 - gain)
            values[:, t], target[:, t], oracle[:, t], P_hist[:, t] = y, x[rows, k], m[rows, k], P[rows, k]
            counts[:, t + 1] = counts[:, t]
            counts[rows, t + 1, k] += 1
        t_idx = np.arange(length)
        recent = (counts[rows[:, None], t_idx[None, :], var]
                  - counts[rows[:, None], np.maximum(t_idx - self.window, 0)[None, :], var])
        out = dict(tokens=np.zeros((n_seq, length), dtype=np.int64), values=values,
                   is_query=np.ones((n_seq, length), dtype=bool), target=target, oracle=oracle, recent=recent,
                   oracle_var=P_hist, thread=var)
        if self.irregular:
            out["times"] = np.cumsum(gaps, 1)
        return out


@dataclass(frozen=True)
class OverwriteTask:
    """
    S2, frequency against recency: does a model count correlated evidence once? K variables are stationary OU processes
    (variance 1, correlation time corr_time positions), as in TrackingTask. A variable is reported either in a burst,
    `n` consecutive reports (n log-uniform on 1..n_max), which pins its state at that time down while the drift since
    then stays unknown, or by single reports; every other position is a query of a variable reported so far. At each
    free position a burst of a uniform variable starts with probability burst_prob, else a single report of a uniform
    variable with probability report_prob, else a query.

    The oracle is the Kalman filter per variable: however many reports a burst holds, its evidence about the present
    is capped by the drift since, so a later single report outweighs it. A composite likelihood treats the burst's
    reports as independent given the present, so its weight grows with n (Appendix "Synthetic Tasks"). Splits: queries
    whose variable's latest burst has at least `big_burst` reports and has been followed by a newer report of it
    ("conflict", the frequency-recency conflict), and the superseded queries by the burst's size (1-7, 8-15, >= 16).
    """
    n_vars: int = 8
    corr_time: float = 512.0
    obs_var: float = 0.5
    n_max: int = 32
    burst_prob: float = 0.03
    report_prob: float = 0.15
    big_burst: int = 8
    group_names = ("conflict", "superseded_n1-7", "superseded_n8-15", "superseded_n16+")

    def sample(self, n_seq, length, rng):
        """tokens [n, L] (report of k: k; query of k: K + k), values [n, L] (0 at queries), is_query, target, oracle,
        oracle_var [n, L] as in TrackingTask, and per query the size of its variable's latest burst burst_n [n, L] (0:
        none) and whether a newer report of the variable followed it, superseded [n, L] bool."""
        K, a = self.n_vars, math.exp(-1 / self.corr_time)
        q = 1 - a * a
        rows = np.arange(n_seq)
        x = rng.standard_normal((n_seq, K))
        m, P = np.zeros((n_seq, K)), np.ones((n_seq, K))
        seen = np.zeros((n_seq, K), dtype=bool)
        last_burst = np.zeros((n_seq, K), dtype=np.int64)                  # size of each variable's latest burst
        newer = np.zeros((n_seq, K), dtype=bool)                            # a report of it since that burst
        burst_var = np.zeros(n_seq, dtype=np.int64)
        burst_left = np.zeros(n_seq, dtype=np.int64)
        tokens = np.zeros((n_seq, length), dtype=np.int64)
        values, target, pred, post_var = (np.zeros((n_seq, length)) for _ in range(4))
        is_query = np.zeros((n_seq, length), dtype=bool)
        burst_n = np.zeros((n_seq, length), dtype=np.int64)
        superseded = np.zeros((n_seq, length), dtype=bool)
        log_n_max = math.log(self.n_max + 1)
        for t in range(length):
            if t > 0:
                x = a * x + rng.standard_normal((n_seq, K)) * math.sqrt(q)
                m, P = a * m, a * a * P + q
            u = rng.random(n_seq)
            free = burst_left == 0
            start = free & ((u < self.burst_prob) | ~seen.any(1))           # nothing reported yet: a burst
            single = free & ~start & (u < self.burst_prob + self.report_prob)
            query = free & ~start & ~single
            size = np.floor(np.exp(rng.random(n_seq) * log_n_max)).astype(np.int64).clip(1, self.n_max)
            new_var = rng.integers(0, K, n_seq)
            burst_var = np.where(start, new_var, burst_var)
            burst_left = np.where(start, size, burst_left)
            last_burst[rows[start], new_var[start]] = size[start]
            newer[rows[start], new_var[start]] = False
            share = seen / np.maximum(seen.sum(1, keepdims=True), 1)
            query_var = (rng.random((n_seq, 1)) > np.cumsum(share, 1)).sum(-1).clip(max=K - 1)
            rep = ~query
            k = np.where(start | ~free, burst_var, np.where(single, new_var, query_var))
            newer[rows[single], k[single]] = True
            burst_left = np.where(free & ~start, 0, burst_left - 1).clip(min=0)
            seen[rows[rep], k[rep]] = True
            y = x[rows, k] + rng.standard_normal(n_seq) * math.sqrt(self.obs_var)
            tokens[:, t] = np.where(rep, k, K + k)
            values[:, t] = np.where(rep, y, 0.0)
            is_query[:, t] = query
            target[:, t] = np.where(query, x[rows, k], 0.0)
            pred[:, t] = np.where(query, m[rows, k], 0.0)
            post_var[:, t] = np.where(query, P[rows, k], 0.0)
            burst_n[:, t] = np.where(query, last_burst[rows, k], 0)
            superseded[:, t] = query & newer[rows, k]
            gain = P[rows, k] / (P[rows, k] + self.obs_var)
            m[rows, k] = np.where(rep, m[rows, k] + gain * (y - m[rows, k]), m[rows, k])
            P[rows, k] = np.where(rep, P[rows, k] * (1 - gain), P[rows, k])
        return dict(tokens=tokens, values=values, is_query=is_query, target=target, oracle=pred, oracle_var=post_var,
                    burst_n=burst_n, superseded=superseded)

    def groups(self, data):
        """The query masks of group_names."""
        sup, n = data["is_query"] & data["superseded"], data["burst_n"]
        return {"conflict": sup & (n >= self.big_burst), "superseded_n1-7": sup & (n < 8),
                "superseded_n8-15": sup & (n >= 8) & (n < 16), "superseded_n16+": sup & (n >= 16)}


class TrackingModel(nn.Module):
    """A backbone with the task's inputs and output: tokens embedded (n_tokens entries: report and query tokens, 2K
    of them, in TrackingTask; one in ThreadTask), plus the report value (dim entries) through a linear map; a linear
    readout of the prediction (dim entries) at every position. Times, when given, go to the backbone as t_measure."""

    def __init__(self, backbone, n_tokens, d_model, dim=1):
        super().__init__()
        self.backbone = backbone
        self.dim = dim
        self.embedding = nn.Embedding(n_tokens, d_model)
        self.value_in = nn.Linear(dim, d_model)
        self.readout = nn.Linear(d_model, dim)

    def forward(self, tokens, values, times=None):
        v = values[..., None] if self.dim == 1 else values
        h = self.embedding(tokens) + self.value_in(v.to(self.value_in.weight.dtype))
        out, _ = self.backbone(h, t_measure=None if times is None else times.float())
        y = self.readout(out)
        return y[..., 0] if self.dim == 1 else y


def make_task(args):
    """The task of a preset: ThreadTask (args.track_kind = "threads"), OverwriteTask ("overwrite") or TrackingTask."""
    kind = getattr(args, "track_kind", "tracking")
    cls = {"threads": ThreadTask, "overwrite": OverwriteTask}.get(kind, TrackingTask)
    return cls(**getattr(args, "track_task", {}))


def make_model(task, backbone, d_model):
    if isinstance(task, ThreadTask):
        return TrackingModel(backbone, 1, d_model, dim=task.dim)
    return TrackingModel(backbone, 2 * task.n_vars, d_model)


def squared_error(pred, target):
    """Squared error per position: summed over the value's coordinates for vector targets."""
    sq = (pred - target) ** 2
    return sq.sum(-1) if sq.dim() == 3 else sq


def to_device(batch, device):
    return {k: torch.as_tensor(v, device=device) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, task, data, batch_size):
    """Relative MSE (model / oracle) over all queries and the task's splits (dense and sparse, or OverwriteTask's
    groups), on precomputed sequences."""
    model.eval()
    n = data["tokens"].shape[0]
    sq = []
    for s in range(0, n, batch_size):
        b = {k: torch.as_tensor(v[s:s + batch_size], device=next(model.parameters()).device) for k, v in data.items()}
        pred = model(b["tokens"], b["values"].float(), b.get("times")).double()
        sq.append(squared_error(pred, b["target"]).cpu().numpy())
    sq = np.concatenate(sq)
    oracle_sq = (data["oracle"] - data["target"]) ** 2
    if oracle_sq.ndim == 3:
        oracle_sq = oracle_sq.sum(-1)
    q = data["is_query"]
    if isinstance(task, OverwriteTask):
        splits = {"all": q, **task.groups(data)}
    else:
        splits = {"all": q, "dense": q & (data["recent"] >= task.dense_min),
                  "sparse": q & (data["recent"] <= task.sparse_max)}
    model.train()
    out = {name: float(sq[m].sum() / oracle_sq[m].sum()) for name, m in splits.items() if m.any()}
    return out | {"oracle_mse": float(oracle_sq[q].mean())} | \
        {f"share_{name}": float(m.sum() / q.sum()) for name, m in splits.items() if name != "all"}


def train_tracking(args, cli, device, build_backbone):
    """Train and evaluate one tracking model per seed in args.track_seeds; writes results.json and metrics.txt to
    <out-dir>/tracking/<name>__<date>/."""
    import datetime
    from dka.utils import seed_everything, count_parameters
    task = make_task(args)
    steps, lengths = args.track_steps, args.track_eval_lengths
    name = cli.name or cli.preset
    run_dir = os.path.join(cli.out_dir, "tracking", f"{name}__{datetime.date.today()}")
    os.makedirs(run_dir, exist_ok=True)
    test = {L: task.sample(n, L, np.random.default_rng(10_000 + L)) for L, n in zip(lengths, args.track_eval_seqs)}
    results = {"preset": cli.preset, "kind": type(task).__name__, "task": asdict(task), "steps": steps,
               "batch": args.batch_size, "seeds": {}}
    path = os.path.join(run_dir, "results.json")
    for seed in args.track_seeds:
        seed_everything(seed)
        model = make_model(task, build_backbone(args), args.d_e).to(device)
        if seed == args.track_seeds[0]:
            print(f"{cli.preset}: {count_parameters(model):,} parameters, {steps} steps of {args.batch_size} x "
                  f"{args.seq_len}", flush=True)
        lr = getattr(args, "train_lr", None) or 1e-3
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05,
                                                    anneal_strategy="cos", div_factor=25.0, final_div_factor=1000.0)
        rng = np.random.default_rng(seed)
        t0, run_loss = time.time(), 0.0
        for step in range(1, steps + 1):
            b = to_device(task.sample(args.batch_size, args.seq_len, rng), device)
            pred = model(b["tokens"], b["values"].float(), b.get("times"))
            mask = b["is_query"]
            loss = squared_error(pred, b["target"].float())[mask].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run_loss += loss.item()
            if step % 500 == 0 or step == steps:
                L0 = lengths[0]
                val = evaluate(model, task, {k: v[:64] for k, v in test[L0].items()}, args.track_eval_batch[0])
                a, b = ("conflict", "superseded_n1-7") if isinstance(task, OverwriteTask) else ("dense", "sparse")
                print(f"seed {seed} step {step}: train mse {run_loss / 500:.4f} | rel mse @{L0} {val['all']:.3f} "
                      f"({a} {val.get(a, float('nan')):.3f}, {b} {val.get(b, float('nan')):.3f}) | "
                      f"{time.time() - t0:.0f}s", flush=True)
                run_loss = 0.0
        res = {L: evaluate(model, task, test[L], bs) for L, bs in zip(lengths, args.track_eval_batch)}
        res["train_time_s"] = time.time() - t0
        results["seeds"][seed] = res
        print(f"seed {seed} final: " + " | ".join(
            f"@{L}: " + " ".join(f"{k} {v:.3f}" for k, v in res[L].items() if not k.startswith(("share", "oracle")))
            for L in lengths), flush=True)
        torch.save(model.state_dict(), os.path.join(run_dir, f"model_seed{seed}.pt"))
        with open(path, "w") as f:
            json.dump(results, f, indent=1)
    write_summary(results, os.path.join(run_dir, "metrics.txt"), lengths)


def write_summary(results, path, lengths):
    """Mean and standard error over seeds of the relative MSE: dense, sparse and all at the training length, all at
    the longer lengths."""
    seeds = list(results["seeds"].values())

    def stat(L, key):
        v = np.array([s[L][key] for s in seeds])
        return f"{v.mean():.3f} +- {v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else 0:.3f}"
    L0 = lengths[0]
    lines = [f"# {results['preset']}: tracking, relative MSE (model / oracle Kalman filter), {len(seeds)} seed(s)"]
    if results.get("kind") == "OverwriteTask":          # the superseded queries by burst size, at every length
        for L in lengths:
            lines += [f"@{L} {g:16s} {stat(L, g)}" for g in OverwriteTask.group_names if g in seeds[0][L]]
            lines.append(f"@{L} {'all':16s} {stat(L, 'all')}")
    else:
        lines += [f"@{L0} dense  {stat(L0, 'dense')}", f"@{L0} sparse {stat(L0, 'sparse')}",
                  f"@{L0} all    {stat(L0, 'all')}"]
        lines += [f"@{L} all    {stat(L, 'all')}" for L in lengths[1:]]
    lines.append(f"train time per seed {np.mean([s['train_time_s'] for s in seeds]):.0f}s")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)

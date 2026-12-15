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

    python train_lm.py --dataset tracking --preset K3.lean.tr.trk      # (presets ending in .trk)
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

    def sample(self, n_seq, length, rng):
        """A batch of sequences (numpy): tokens [n, L] int64 (report of k: k; query of k: K + k), values [n, L]
        (report value, 0 at queries), is_query [n, L] bool, target [n, L] (queried variable's value, 0 at reports),
        and the oracle's prediction and posterior variance [n, L] and the queried variable's recent report count
        [n, L] (0 at reports)."""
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
        for t in range(length):
            if t > 0:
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
        return dict(tokens=tokens, values=values, is_query=is_query, target=target, oracle=pred,
                    oracle_var=post_var, recent=np.where(is_query, recent, 0))


class TrackingModel(nn.Module):
    """A backbone with the task's inputs and output: report and query tokens embedded (2K entries), plus the report
    value through a linear map; a linear readout of the prediction at every position."""

    def __init__(self, backbone, n_vars, d_model):
        super().__init__()
        self.backbone = backbone
        self.embedding = nn.Embedding(2 * n_vars, d_model)
        self.value_in = nn.Linear(1, d_model)
        self.readout = nn.Linear(d_model, 1)

    def forward(self, tokens, values):
        h = self.embedding(tokens) + self.value_in(values[..., None].to(self.value_in.weight.dtype))
        out, _ = self.backbone(h)
        return self.readout(out)[..., 0]


def to_device(batch, device):
    return {k: torch.as_tensor(v, device=device) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, task, data, batch_size):
    """Relative MSE (model / oracle) over all queries and the dense and sparse splits, on precomputed sequences."""
    model.eval()
    n = data["tokens"].shape[0]
    sq = []
    for s in range(0, n, batch_size):
        b = {k: torch.as_tensor(v[s:s + batch_size], device=next(model.parameters()).device) for k, v in data.items()}
        pred = model(b["tokens"], b["values"].float()).double()
        sq.append(((pred - b["target"]) ** 2).cpu().numpy())
    sq = np.concatenate(sq)
    oracle_sq = (data["oracle"] - data["target"]) ** 2
    q = data["is_query"]
    splits = {"all": q, "dense": q & (data["recent"] >= task.dense_min), "sparse": q & (data["recent"] <= task.sparse_max)}
    model.train()
    return {name: float(sq[m].sum() / oracle_sq[m].sum()) for name, m in splits.items()} | \
        {"oracle_mse": float(oracle_sq[q].mean()), "share_dense": float(splits["dense"].sum() / q.sum()),
         "share_sparse": float(splits["sparse"].sum() / q.sum())}


def train_tracking(args, cli, device, build_backbone):
    """Train and evaluate one tracking model per seed in args.track_seeds; writes results.json and metrics.txt to
    <out-dir>/tracking/<name>__<date>/."""
    import datetime
    from dka.utils import seed_everything, count_parameters
    task = TrackingTask(**getattr(args, "track_task", {}))
    steps, lengths = args.track_steps, args.track_eval_lengths
    name = cli.name or cli.preset
    run_dir = os.path.join(cli.out_dir, "tracking", f"{name}__{datetime.date.today()}")
    os.makedirs(run_dir, exist_ok=True)
    test = {L: task.sample(n, L, np.random.default_rng(10_000 + L)) for L, n in zip(lengths, args.track_eval_seqs)}
    results = {"preset": cli.preset, "task": asdict(task), "steps": steps, "batch": args.batch_size, "seeds": {}}
    path = os.path.join(run_dir, "results.json")
    for seed in args.track_seeds:
        seed_everything(seed)
        model = TrackingModel(build_backbone(args), task.n_vars, args.d_e).to(device)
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
            pred = model(b["tokens"], b["values"].float())
            mask = b["is_query"]
            loss = ((pred - b["target"].float()) ** 2)[mask].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run_loss += loss.item()
            if step % 500 == 0 or step == steps:
                L0 = lengths[0]
                val = evaluate(model, task, {k: v[:64] for k, v in test[L0].items()}, args.track_eval_batch[0])
                print(f"seed {seed} step {step}: train mse {run_loss / 500:.4f} | rel mse @{L0} {val['all']:.3f} "
                      f"(dense {val['dense']:.3f}, sparse {val['sparse']:.3f}) | {time.time() - t0:.0f}s", flush=True)
                run_loss = 0.0
        res = {L: evaluate(model, task, test[L], bs) for L, bs in zip(lengths, args.track_eval_batch)}
        res["train_time_s"] = time.time() - t0
        results["seeds"][seed] = res
        print(f"seed {seed} final: " + " | ".join(
            f"@{L}: all {res[L]['all']:.3f} dense {res[L]['dense']:.3f} sparse {res[L]['sparse']:.3f}"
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
    lines = [f"# {results['preset']}: tracking, relative MSE (model / oracle Kalman filter), {len(seeds)} seed(s)",
             f"@{L0} dense  {stat(L0, 'dense')}", f"@{L0} sparse {stat(L0, 'sparse')}", f"@{L0} all    {stat(L0, 'all')}"]
    lines += [f"@{L} all    {stat(L, 'all')}" for L in lengths[1:]]
    lines.append(f"train time per seed {np.mean([s['train_time_s'] for s in seeds]):.0f}s")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)

"""
PhysioNet 2012 forecasting (irregularly sampled ICU time series; the centerpiece of DKA's real-data evaluation).

The protocol of t-PatchGNN (Zhang et al., ICML 2024; github.com/usail-hkust/t-PatchGNN, lib/physionet.py,
lib/parse_datasets.py, lib/evaluation.py), whose Table 1 gives the published baselines:
  - all 12,000 ICU stays (sets a, b, c), 41 variables: the static descriptors Age, Gender, Height, ICUType and Weight
    (at time 0) and 36 time series; times in hours at minute resolution (no quantization); repeated measurements of a
    variable at the same time averaged; values of -1 (missing statics) kept as observations, as in their code;
  - split: train_test_split(train_size=0.8, random_state=42, shuffle=True) into seen / test, then
    train_test_split(seen, train_size=0.75, random_state=42, shuffle=False) into train / val: 7200 / 2400 / 2400;
  - per-variable min-max normalization, (x - min) / (max - min), with min and max over the seen (train + val) stays;
  - forecasting: observe every measurement at t < 24 h, predict every measurement at t >= 24 h (its variable and time
    given); metric MSE (and MAE) in normalized units, averaged over each variable's targets in the whole split, then
    over the variables that have targets; early stopping on validation MSE (patience 10), test at the best epoch.
Deviation: their stays are ordered by os.listdir within each set (arbitrary on Linux), so their exact split cannot be
rebuilt; here each set's stays are sorted by RecordID before the same split.

Each stay becomes one token sequence, in time order: an observation token per history measurement (variable k, value
x, time t) and then a query token per target (variable k, time t, no value). Times are in units of 6 minutes (48 h =
480 units, about the length the models' positional spectra were set for: ~9 measurements per hour).

Next-measurement prediction (p12_task="next"; the paper's protocol since 2026-12-19, Appendix "PhysioNet"): all
12,000 stays sorted by record ID and split 80/10/10 (train / val / test) by a seeded permutation; repeated measurements
averaged; the static descriptors are readings at time 0, a missing one (-1) dropped; per-variable min-max
normalization with the training stays' extremes. Each measurement gives a query token (variable, time) followed by an
observation token (variable, time, value), in time order with ties by variable; the model predicts the value at each
query, which the causal mask lets see only earlier observations. Loss and metric: the mean squared (absolute) error
over the query tokens. Queries are bucketed by their variable's earlier readings in the stay: dense (at least 3 in the
preceding 6 h), sparse (exactly 1), after gap (none in the preceding 12 h but some earlier), first (none before).

    python train_lm.py --dataset physionet --preset <model>.p12        # (presets ending in .p12, .pn)
"""

import bisect
import glob
import json
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

PARAMS = ['Age', 'Gender', 'Height', 'ICUType', 'Weight', 'Albumin', 'ALP', 'ALT', 'AST', 'Bilirubin', 'BUN',
          'Cholesterol', 'Creatinine', 'DiasABP', 'FiO2', 'GCS', 'Glucose', 'HCO3', 'HCT', 'HR', 'K', 'Lactate', 'Mg',
          'MAP', 'MechVent', 'Na', 'NIDiasABP', 'NIMAP', 'NISysABP', 'PaCO2', 'PaO2', 'pH', 'Platelets', 'RespRate',
          'SaO2', 'SysABP', 'Temp', 'TroponinI', 'TroponinT', 'Urine', 'WBC']
N_VARS = len(PARAMS)
HISTORY_H = 24.0
TIME_UNIT_H = 0.1                      # model time unit: 6 minutes


def parse_record(path):
    """One stay: (record_id, times [n] in hours, variables [n] int, values [n]), one entry per (time, variable),
    repeated measurements at the same time averaged; in file (time) order."""
    index = {p: i for i, p in enumerate(PARAMS)}
    record_id, out = None, {}
    with open(path) as f:
        lines = f.read().splitlines()[1:]
    for line in lines:
        t, p, v = line.split(",")
        h, m = t.split(":")
        t = float(h) + float(m) / 60.0
        if p == "RecordID":
            record_id = int(float(v))
            continue
        if p == "":
            continue
        k = index[p]                                     # an unknown parameter raises, as their assertion does
        s, n = out.get((t, k), (0.0, 0))
        out[(t, k)] = (s + float(v), n + 1)
    keys = sorted(out, key=lambda tk: (tk[0], tk[1]))
    times = np.array([tk[0] for tk in keys])
    variables = np.array([tk[1] for tk in keys], dtype=np.int64)
    values = np.array([out[tk][0] / out[tk][1] for tk in keys])
    return record_id, times, variables, values


def load_records(root="datasets/physionet2012"):
    """All 12,000 stays (sets a, b, c; each sorted by RecordID), cached as one .npz."""
    cache = os.path.join(root, "processed", "records.npz")
    if not os.path.exists(cache):
        recs = []
        for s in "abc":
            files = glob.glob(os.path.join(root, f"set-{s}", "*.txt"))
            if len(files) != 4000:
                raise FileNotFoundError(f"set-{s}: {len(files)} of 4000 records under {root}")
            recs += sorted((parse_record(f) for f in files), key=lambda r: r[0])
        lengths = np.array([len(r[1]) for r in recs])
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, ids=np.array([r[0] for r in recs]), lengths=lengths,
                 times=np.concatenate([r[1] for r in recs]), variables=np.concatenate([r[2] for r in recs]),
                 values=np.concatenate([r[3] for r in recs]))
    with np.load(cache) as z:                           # (each z[...] reads the whole array: read once)
        ids, lengths, times, variables, values = (z[k] for k in ("ids", "lengths", "times", "variables", "values"))
    ends = np.cumsum(lengths)
    starts = ends - lengths
    return [(int(i), times[a:b], variables[a:b], values[a:b]) for i, a, b in zip(ids, starts, ends)]


def split_indices(n):
    """t-PatchGNN's split of n stays: (train, val, test) index arrays (7200 / 2400 / 2400 for n = 12000)."""
    from sklearn.model_selection import train_test_split
    seen, test = train_test_split(np.arange(n), train_size=0.8, random_state=42, shuffle=True)
    train, val = train_test_split(seen, train_size=0.75, random_state=42, shuffle=False)
    return train, val, test


def min_max(records, idx):
    """Per-variable min and max over the observed values of the stays idx."""
    lo, hi = np.full(N_VARS, np.inf), np.full(N_VARS, -np.inf)
    for i in idx:
        _, _, k, x = records[i]
        np.minimum.at(lo, k, x)
        np.maximum.at(hi, k, x)
    return lo, hi


@dataclass
class Split:
    """Token sequences of one split, padded to the longest: var [n, L] int (query tokens: N_VARS + k; padding: -1),
    value [n, L] (normalized; 0 at queries and padding), time [n, L] (model units; padding repeats the last time),
    is_query [n, L] bool."""
    var: np.ndarray
    value: np.ndarray
    time: np.ndarray
    is_query: np.ndarray
    target: np.ndarray               # [n, L] normalized target at queries, 0 elsewhere
    bucket: np.ndarray = None        # [n, L] next-measurement protocol: the query's bucket (BUCKETS), -1 elsewhere

    def __len__(self):
        return self.var.shape[0]


def build_split(records, idx, lo, hi):
    scale = hi - lo
    scale = scale + (scale == 0) * 1e-8
    seqs = []
    for i in idx:
        _, t, k, x = records[i]
        xn = (x - lo[k]) / scale[k]
        hist, fut = t < HISTORY_H, t >= HISTORY_H
        var = np.concatenate([k[hist], N_VARS + k[fut]])
        val = np.concatenate([xn[hist], np.zeros(fut.sum())])
        tim = np.concatenate([t[hist], t[fut]]) / TIME_UNIT_H
        q = np.concatenate([np.zeros(hist.sum(), bool), np.ones(fut.sum(), bool)])
        tgt = np.concatenate([np.zeros(hist.sum()), xn[fut]])
        seqs.append((var, val, tim, q, tgt))
    L = max(len(s[0]) for s in seqs)
    n = len(seqs)
    out = Split(np.full((n, L), -1, np.int64), np.zeros((n, L)), np.zeros((n, L)), np.zeros((n, L), bool),
                np.zeros((n, L)))
    for r, (var, val, tim, q, tgt) in enumerate(seqs):
        m = len(var)
        out.var[r, :m], out.value[r, :m], out.is_query[r, :m], out.target[r, :m] = var, val, q, tgt
        out.time[r, :m], out.time[r, m:] = tim, tim[-1] if m else 0.0
    return out


def load_splits(root="datasets/physionet2012"):
    """(train, val, test) Splits and the normalization (lo, hi), by t-PatchGNN's protocol."""
    records = load_records(root)
    tr, va, te = split_indices(len(records))
    lo, hi = min_max(records, np.concatenate([tr, va]))
    return tuple(build_split(records, i, lo, hi) for i in (tr, va, te)), (lo, hi)


# ---------------------------------------------------------------------------------------------------------------------
# Next-measurement prediction (p12_task="next")
# ---------------------------------------------------------------------------------------------------------------------
N_STATIC = 5                         # Age, Gender, Height, ICUType, Weight: the static descriptors, read at time 0
DENSE_H, GAP_H = 6.0, 12.0
BUCKETS = ("other", "dense", "sparse", "gap", "first")


def clean_record(t, k, x):
    """Drops the missing-value marker -1 of the static descriptors at time 0 (a missing Height, Weight or Gender)."""
    keep = ~((k < N_STATIC) & (x == -1) & (t == 0))
    return t[keep], k[keep], x[keep]


def split_indices_next(n, seed=0):
    """(train, val, test) index arrays, 80/10/10 of the n stays (in record-ID order) by a seeded permutation."""
    perm = np.random.default_rng(seed).permutation(n)
    a, b = int(0.8 * n), int(0.9 * n)
    return np.sort(perm[:a]), np.sort(perm[a:b]), np.sort(perm[b:])


def query_buckets(t, k, dense=DENSE_H, gap=GAP_H):
    """Each measurement's bucket as a query (index into BUCKETS), from its variable's earlier readings in the stay:
    dense (>= 3 in the preceding `dense` time), sparse (exactly 1), gap (none in the preceding `gap` time, some
    before), first (none before), other. t [n] in time order (PhysioNet: hours), k [n] variables."""
    out = np.zeros(len(t), np.int64)
    seen = {}
    for i, (ti, ki) in enumerate(zip(t, k)):
        prev = seen.setdefault(int(ki), [])
        j = bisect.bisect_left(prev, ti)                 # readings strictly before ti
        if j == 0:
            out[i] = 4
        else:
            n6 = j - bisect.bisect_left(prev, ti - dense, 0, j)
            n12 = j - bisect.bisect_left(prev, ti - gap, 0, j)
            out[i] = 1 if n6 >= 3 else 2 if n6 == 1 else 3 if n12 == 0 else 0
        prev.insert(j, ti)
    return out


def build_split_next(records, idx, lo, hi, n_vars=N_VARS, time_unit=TIME_UNIT_H, dense=DENSE_H, gap=GAP_H,
                     clean=True):
    """Token sequences of the stays idx: per measurement a query token (n_vars + k, value 0, its target and bucket)
    then an observation token (k, its normalized value). The defaults are PhysioNet's; USHCN (dka/training/ushcn.py)
    passes its own variables, time unit and bucket windows, and clean=False (no static descriptors)."""
    scale = hi - lo
    scale = scale + (scale == 0) * 1e-8
    seqs = []
    for i in idx:
        _, t, k, x = records[i]
        if clean:
            t, k, x = clean_record(t, k, x)
        xn = (x - lo[k]) / scale[k]
        n = len(t)
        var = np.empty(2 * n, np.int64)
        var[0::2], var[1::2] = n_vars + k, k
        val = np.zeros(2 * n)
        val[1::2] = xn
        q = np.zeros(2 * n, bool)
        q[0::2] = True
        tgt = np.zeros(2 * n)
        tgt[0::2] = xn
        bkt = np.full(2 * n, -1, np.int64)
        bkt[0::2] = query_buckets(t, k, dense, gap)
        seqs.append((var, val, np.repeat(t, 2) / time_unit, q, tgt, bkt))
    L = max(len(s[0]) for s in seqs)
    n = len(seqs)
    out = Split(np.full((n, L), -1, np.int64), np.zeros((n, L)), np.zeros((n, L)), np.zeros((n, L), bool),
                np.zeros((n, L)), np.full((n, L), -1, np.int64))
    for r, (var, val, tim, q, tgt, bkt) in enumerate(seqs):
        m = len(var)
        out.var[r, :m], out.value[r, :m], out.is_query[r, :m], out.target[r, :m] = var, val, q, tgt
        out.bucket[r, :m] = bkt
        out.time[r, :m], out.time[r, m:] = tim, tim[-1] if m else 0.0
    return out


def load_records_next(root="datasets/physionet2012"):
    """The stays with the missing static descriptors dropped, (train, val, test) indices and the training stays'
    per-variable (lo, hi)."""
    records = [(i, *clean_record(t, k, x)) for i, t, k, x in load_records(root)]
    tr, va, te = split_indices_next(len(records))
    return records, (tr, va, te), min_max(records, tr)


def load_splits_next(root="datasets/physionet2012"):
    """(train, val, test) Splits of the next-measurement protocol and the normalization (lo, hi)."""
    records, idx, (lo, hi) = load_records_next(root)
    return tuple(build_split_next(records, i, lo, hi) for i in idx), (lo, hi)


class PooledErrors:
    """The next-measurement metric: squared (absolute) errors pooled over the query tokens, overall and per bucket."""

    def __init__(self):
        self.se, self.ae, self.n = (np.zeros(len(BUCKETS)) for _ in range(3))

    def add(self, pred, target, bucket, is_query):
        to_np = lambda a: a.detach().double().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)
        pred, target, bucket, q = to_np(pred), to_np(target), to_np(bucket), to_np(is_query).astype(bool)
        b, err = bucket[q].astype(np.int64), pred[q] - target[q]
        np.add.at(self.se, b, err ** 2)
        np.add.at(self.ae, b, np.abs(err))
        np.add.at(self.n, b, 1)

    def result(self):
        out = {"mse": float(self.se.sum() / self.n.sum()), "mae": float(self.ae.sum() / self.n.sum())}
        for i, name in enumerate(BUCKETS):
            out[f"mse_{name}"] = float(self.se[i] / self.n[i]) if self.n[i] else float("nan")
            out[f"share_{name}"] = float(self.n[i] / self.n.sum())
        return out


def pooled_loss(pred, target, is_query):
    """The next-measurement training loss: the mean squared error over the query tokens of the batch."""
    q = is_query.to(pred.dtype)
    return (((pred - target) ** 2) * q).sum() / q.sum()


class ErrorSums:
    """t-PatchGNN's metric: squared (absolute) errors summed per variable over a whole split, then the per-variable
    means averaged over the variables with targets."""

    def __init__(self):
        self.se, self.ae, self.n = np.zeros(N_VARS), np.zeros(N_VARS), np.zeros(N_VARS)

    def add(self, pred, target, var, is_query):
        """pred, target [B, L]; var [B, L] (query tokens N_VARS + k); is_query [B, L] bool (numpy or torch)."""
        to_np = lambda a: a.detach().double().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)
        pred, target, var, q = to_np(pred), to_np(target), to_np(var), to_np(is_query).astype(bool)
        k = var[q].astype(np.int64) - N_VARS
        err = pred[q] - target[q]
        np.add.at(self.se, k, err ** 2)
        np.add.at(self.ae, k, np.abs(err))
        np.add.at(self.n, k, 1)

    def result(self):
        has = self.n > 0
        return {"mse": float((self.se[has] / self.n[has]).mean()), "mae": float((self.ae[has] / self.n[has]).mean())}


def batch_loss(pred, target, var, is_query):
    """The training loss of t-PatchGNN (compute_error, reduce="mean"): each variable's mean squared error in the batch,
    averaged over the variables present."""
    k = (var - N_VARS).clamp(min=0)
    sq = ((pred - target) ** 2) * is_query
    se = torch.zeros(pred.shape[0], N_VARS, device=pred.device, dtype=sq.dtype).scatter_add_(1, k, sq).sum(0)
    n = torch.zeros(pred.shape[0], N_VARS, device=pred.device, dtype=sq.dtype).scatter_add_(1, k, is_query.to(sq.dtype)).sum(0)
    has = n > 0
    return (se[has] / n[has]).mean()


class PhysioNetModel(nn.Module):
    """A backbone with the task's inputs and output: observation and query tokens embedded (2 N_VARS entries, padding
    a zero vector), plus the observed value through a linear map; the measurement times go to the backbone as
    t_measure; a linear readout of the forecast at every position."""

    def __init__(self, backbone, d_model, use_time=True, n_vars=N_VARS):
        super().__init__()
        self.backbone = backbone
        self.n_vars = n_vars
        self.embedding = nn.Embedding(2 * n_vars + 1, d_model, padding_idx=2 * n_vars)
        self.value_in = nn.Linear(1, d_model)
        self.readout = nn.Linear(d_model, 1)
        self.use_time = use_time

    def forward(self, var, value, time):
        tok = torch.where(var < 0, 2 * self.n_vars, var)
        h = self.embedding(tok) + self.value_in(value[..., None].to(self.value_in.weight.dtype))
        out, _ = self.backbone(h, t_measure=time.float() if self.use_time else None)
        return self.readout(out)[..., 0]


def to_device(split, rows, device):
    names = ("var", "value", "time", "is_query", "target") + (("bucket",) if split.bucket is not None else ())
    return {name: torch.as_tensor(getattr(split, name)[rows], device=device) for name in names}


@torch.no_grad()
def evaluate(model, split, batch_size, device):
    model.eval()
    sums = ErrorSums() if split.bucket is None else PooledErrors()
    for s in range(0, len(split), batch_size):
        b = to_device(split, slice(s, s + batch_size), device)
        L = int((b["var"] >= 0).sum(1).max())                        # drop all-padding columns
        b = {k: v[:, :L] for k, v in b.items()}
        pred = model(b["var"], b["value"].float(), b["time"])
        if split.bucket is None:
            sums.add(pred, b["target"], b["var"], b["is_query"])
        else:
            sums.add(pred, b["target"], b["bucket"], b["is_query"])
    model.train()
    return sums.result()


def train_physionet(args, cli, device, build_backbone):
    """Train and evaluate one model per seed in args.p12_seeds (early stopping on validation MSE, patience
    args.p12_patience); writes results.json and metrics.txt to <out-dir>/physionet2012/<name>__<date>/."""
    import datetime
    from dka.utils import seed_everything, count_parameters
    nxt = getattr(args, "p12_task", "forecast") == "next"
    dataset = getattr(args, "p12_dataset", "physionet")        # "ushcn": the same next-measurement task on USHCN
    n_vars = N_VARS
    if dataset == "ushcn":
        from dka.training import ushcn as U
        if not nxt:
            raise ValueError("USHCN runs the next-measurement task (p12_task='next')")
        records, idx, (lo, hi) = U.load_records_next(os.path.join(cli.data_dir, "ushcn"))
        train, val, test = (build_split_next(records, i, lo, hi, n_vars=U.N_VARS, time_unit=U.TIME_UNIT,
                                             dense=U.DENSE_D, gap=U.GAP_D, clean=False) for i in idx)
        n_vars, folder = U.N_VARS, "ushcn"
    else:
        root = os.path.join(cli.data_dir, "physionet2012")
        (train, val, test), _ = load_splits_next(root) if nxt else load_splits(root)
        folder = "physionet2012"
    name = cli.name or cli.preset
    run_dir = os.path.join(cli.out_dir, folder, f"{name}__{datetime.date.today()}")
    os.makedirs(run_dir, exist_ok=True)
    results = {"preset": cli.preset, "task": "next" if nxt else "forecast", "dataset": dataset, "seeds": {},
               "sizes": [len(train), len(val), len(test)]}
    bs, ebs = args.batch_size, getattr(args, "p12_eval_batch", 32)
    micro = getattr(args, "p12_micro_batch", None) or bs   # next measurement: micro-batches of the batch (same gradient)
    for seed in args.p12_seeds:
        seed_everything(seed)
        model = PhysioNetModel(build_backbone(args), args.d_e, use_time=getattr(args, "p12_use_time", True),
                               n_vars=n_vars).to(device)
        if seed == args.p12_seeds[0]:
            print(f"{cli.preset}: {count_parameters(model):,} parameters; {len(train)} / {len(val)} / {len(test)} "
                  f"stays, up to {train.var.shape[1]} tokens", flush=True)
        opt = torch.optim.Adam(model.parameters(), lr=getattr(args, "train_lr", None) or 1e-3)
        rng = np.random.default_rng(seed)
        best, best_epoch, best_state, t0, history = math.inf, -1, None, time.time(), []
        for epoch in range(args.p12_max_epochs):
            run, nb = 0.0, 0
            order = rng.permutation(len(train))
            for s in range(0, len(train), bs):
                rows = order[s:s + bs]
                opt.zero_grad(set_to_none=True)
                if nxt:     # the pooled loss over the batch's queries, accumulated over micro-batches (exact)
                    n_q = float(train.is_query[rows].sum())
                    loss = 0.0
                    for m0 in range(0, len(rows), micro):
                        b = to_device(train, rows[m0:m0 + micro], device)
                        L = int((b["var"] >= 0).sum(1).max())
                        b = {k: v[:, :L] for k, v in b.items()}
                        pred = model(b["var"], b["value"].float(), b["time"])
                        part = (((pred - b["target"].to(pred.dtype)) ** 2) * b["is_query"]).sum() / n_q
                        part.backward()
                        loss += part.item()
                else:
                    b = to_device(train, rows, device)
                    L = int((b["var"] >= 0).sum(1).max())
                    b = {k: v[:, :L] for k, v in b.items()}
                    pred = model(b["var"], b["value"].float(), b["time"])
                    loss = batch_loss(pred, b["target"].to(pred.dtype), b["var"], b["is_query"])
                    loss.backward()
                    loss = loss.item()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                run, nb = run + loss, nb + 1
            v = evaluate(model, val, ebs, device)
            history.append((run / nb, v["mse"]))
            if v["mse"] < best:
                best, best_epoch = v["mse"], epoch
                best_state = {k: x.detach().clone() for k, x in model.state_dict().items()}
            sc = 1e2 if nxt else 1e3                             # the tables' units: x1e-2 (next), x1e-3 (forecast)
            print(f"seed {seed} epoch {epoch}: train {run / nb * sc:.3f} | val mse {v['mse'] * sc:.3f} "
                  f"(best {best * sc:.3f} @ {best_epoch}) | {time.time() - t0:.0f}s", flush=True)
            if epoch - best_epoch >= args.p12_patience:
                break
        model.load_state_dict(best_state)
        res = {"val": evaluate(model, val, ebs, device), "test": evaluate(model, test, ebs, device),
               "best_epoch": best_epoch, "epochs": epoch + 1, "train_time_s": time.time() - t0, "history": history}
        results["seeds"][seed] = res
        if nxt:
            t_ = res["test"]
            print(f"seed {seed} final: test mse x1e-2 all {t_['mse'] * 1e2:.3f} dense {t_['mse_dense'] * 1e2:.3f} "
                  f"sparse {t_['mse_sparse'] * 1e2:.3f} gap {t_['mse_gap'] * 1e2:.3f} (best epoch {best_epoch})",
                  flush=True)
        else:
            print(f"seed {seed} final: test mse {res['test']['mse'] * 1e3:.3f} x1e-3, mae {res['test']['mae'] * 1e2:.3f} "
                  f"x1e-2 (best epoch {best_epoch})", flush=True)
        torch.save(best_state, os.path.join(run_dir, f"model_seed{seed}.pt"))
        with open(os.path.join(run_dir, "results.json"), "w") as f:
            json.dump(results, f, indent=1)
    write_summary(results, os.path.join(run_dir, "metrics.txt"))


def write_summary(results, path):
    """Mean and standard deviation over seeds (forecasting, as t-PatchGNN's Table 1: MSE x 1e-3, MAE x 1e-2; next
    measurement, as the paper's tables: MSE x 1e-2 overall and per bucket, MAE x 1e-1)."""
    seeds = list(results["seeds"].values())
    if results.get("task") == "next":
        def stat(key, scale):
            v = np.array([s["test"][key] for s in seeds]) * scale
            return f"{np.nanmean(v):.3f} +- {np.nanstd(v, ddof=1) if len(v) > 1 else 0:.3f}"
        title = "USHCN" if results.get("dataset") == "ushcn" else "PhysioNet 2012"
        lines = [f"# {results['preset']}: {title} next measurement, {len(seeds)} seed(s)",
                 f"test MSE x1e-2  all {stat('mse', 1e2)} | dense {stat('mse_dense', 1e2)} | sparse "
                 f"{stat('mse_sparse', 1e2)} | after gap {stat('mse_gap', 1e2)}",
                 f"test MAE x1e-1  {stat('mae', 1e1)}", f"best epochs {[s['best_epoch'] for s in seeds]}",
                 f"train time per seed {np.mean([s['train_time_s'] for s in seeds]):.0f}s"]
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        print("\n".join(lines), flush=True)
        return

    def stat(key, scale):
        v = np.array([s["test"][key] for s in seeds]) * scale
        return f"{v.mean():.3f} +- {v.std(ddof=1) if len(v) > 1 else 0:.3f}"
    lines = [f"# {results['preset']}: PhysioNet 2012 forecasting (24 h -> rest), {len(seeds)} seed(s)",
             f"test MSE x1e-3  {stat('mse', 1e3)}", f"test MAE x1e-2  {stat('mae', 1e2)}",
             f"best epochs {[s['best_epoch'] for s in seeds]}",
             f"train time per seed {np.mean([s['train_time_s'] for s in seeds]):.0f}s"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)

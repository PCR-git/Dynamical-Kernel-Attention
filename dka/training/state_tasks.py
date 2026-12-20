"""
State-tracking tasks with discrete answers (paper, Appendix "Synthetic Tasks"): one-layer-and-up models read a stream
of tokens and name a state, trained from scratch with cross-entropy at the answer positions.

A5 word problem (A5Task; Merrill et al., 2024): the tokens are elements of the alternating group A5 (the 60 even
permutations of five items), drawn uniformly; at every position the model names the product of the elements so far.
The problem is NC1-complete, so models of bounded depth whose layers are simulable in TC0 (softmax attention, linear
and diagonal SSMs) need depth growing with the length; Kalman Linear Attention, whose variances follow a Moebius
recursion, solves it in one or two blocks (Shaj et al., 2026). Metric: accuracy per position; a model solves length n
if its accuracy is at least `solve_acc` at every position up to n. Run per depth (presets .a5.d<blocks>).

Proactive interference (InterferenceTask; PI-LLM, Wang and Sun, 2025): n_keys keys each receive the same number of
updates u, each a value drawn uniformly from n_values, randomly interleaved so that no key is updated twice in a row;
after the stream, every key is queried once (in random order) and the model names its final value. Each position is a
(key, value) update or a query of a key. In LLMs, accuracy falls log-linearly with u, and the errors are mostly the
key's earlier values. Training draws u log-uniform on 1..train_max_updates per batch; the test sweeps u, so the
largest u also tests longer streams than seen in training. Metric: accuracy per u, and the share of errors that are
an earlier value of the queried key.

    python train_lm.py --dataset state --preset K3.ref.a5.d1      # (presets ending in .a5.d<k> and .pi)
"""
import datetime
import itertools
import json
import math
import os
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def a5_elements():
    """The 60 even permutations of 0..4 (the identity first) and their product table: mul[a, b] = index of a . b,
    (a . b)[j] = a[b[j]]."""
    perms = [p for p in itertools.permutations(range(5))
             if sum(p[i] > p[j] for i in range(5) for j in range(i + 1, 5)) % 2 == 0]
    index = {p: i for i, p in enumerate(perms)}
    mul = np.array([[index[tuple(a[b[j]] for j in range(5))] for b in perms] for a in perms], dtype=np.int64)
    return perms, mul


@dataclass(frozen=True)
class A5Task:
    solve_acc: float = 0.9

    def sample(self, n_seq, length, rng):
        """inputs: [tokens [n, L]] (element indices); target [n, L]: the prefix products."""
        _, mul = a5_elements()
        g = rng.integers(0, 60, (n_seq, length))
        target = np.empty_like(g)
        p = np.zeros(n_seq, dtype=np.int64)                                 # the identity
        for t in range(length):
            p = mul[p, g[:, t]]
            target[:, t] = p
        return dict(inputs=[g], target=target)

    def input_sizes(self):
        return [60]

    def metrics(self, pred, data):
        """Accuracy per position, overall, and the solved length."""
        acc = (pred == data["target"]).mean(0)
        below = np.flatnonzero(acc < self.solve_acc)
        return {"acc": float(acc.mean()), "solved_length": int(below[0]) if len(below) else len(acc),
                "acc_per_position": acc.tolist()}


@dataclass(frozen=True)
class InterferenceTask:
    n_keys: int = 16
    n_values: int = 64
    train_max_updates: int = 32

    def input_sizes(self):
        """Key tokens (update of k: k; query of k: n_keys + k) and value tokens (n_values: none, at queries)."""
        return [2 * self.n_keys, self.n_values + 1]

    def train_updates(self, rng):
        """Updates per key for one training batch: log-uniform on 1..train_max_updates."""
        return min(max(int(math.exp(rng.random() * math.log(self.train_max_updates + 1))), 1), self.train_max_updates)

    def sample(self, n_seq, updates, rng):
        """A batch with `updates` updates per key: inputs [keys [n, L], values [n, L]], target [n, L] (the final value
        at the queries, -1 elsewhere), and earlier [n, L, n_values] bool (values the queried key held before its final
        one), with L = n_keys (updates + 1)."""
        K, V, u = self.n_keys, self.n_values, updates
        n_up = K * u
        L = n_up + K
        keys = np.zeros((n_seq, L), dtype=np.int64)
        remaining = np.full((n_seq, K), u)
        prev = np.full(n_seq, -1)
        rows = np.arange(n_seq)
        for t in range(n_up):               # weighted by the updates left, never the previous key (unless forced)
            w = remaining.astype(float)
            w[rows[prev >= 0], prev[prev >= 0]] = 0
            stuck = w.sum(1) == 0                                          # only the previous key has updates left
            w[stuck] = remaining[stuck]
            c = (rng.random((n_seq, 1)) * w.sum(1, keepdims=True) > np.cumsum(w, 1)).sum(1)
            keys[:, t] = c
            remaining[rows, c] -= 1
            prev = c
        values = np.full((n_seq, L), V, dtype=np.int64)
        values[:, :n_up] = rng.integers(0, V, (n_seq, n_up))
        final = np.zeros((n_seq, K), dtype=np.int64)
        last_t = np.full((n_seq, K), -1)
        for t in range(n_up):
            final[rows, keys[:, t]] = values[:, t]
            last_t[rows, keys[:, t]] = t
        held = np.zeros((n_seq, K, V), dtype=bool)                          # each key's earlier values
        for t in range(n_up):
            k = keys[:, t]
            mask = last_t[rows, k] != t
            held[rows[mask], k[mask], values[mask, t]] = True
        order = np.argsort(rng.random((n_seq, K)), 1)
        keys[:, n_up:] = K + order
        target = np.full((n_seq, L), -1, dtype=np.int64)
        target[:, n_up:] = final[rows[:, None], order]
        earlier = np.zeros((n_seq, L, V), dtype=bool)
        earlier[:, n_up:] = held[rows[:, None], order] & (
            np.arange(V)[None, None] != target[:, n_up:, None])
        return dict(inputs=[keys, values], target=target, earlier=earlier)

    def metrics(self, pred, data):
        q = data["target"] >= 0
        wrong = q & (pred != data["target"])
        n_wrong = int(wrong.sum())
        rows, cols = np.nonzero(wrong)
        stale = int(data["earlier"][rows, cols, pred[rows, cols]].sum()) if n_wrong else 0
        return {"acc": float((pred == data["target"])[q].mean()),
                "stale_share": stale / n_wrong if n_wrong else float("nan")}


class StateModel(nn.Module):
    """A backbone with one embedding per input stream (summed) and a linear readout of n_classes logits."""

    def __init__(self, backbone, input_sizes, n_classes, d_model):
        super().__init__()
        self.backbone = backbone
        self.embeddings = nn.ModuleList(nn.Embedding(n, d_model) for n in input_sizes)
        self.readout = nn.Linear(d_model, n_classes)

    def forward(self, inputs):
        h = sum(e(x) for e, x in zip(self.embeddings, inputs))
        out, _ = self.backbone(h, t_measure=None)
        return self.readout(out)


def make_task(args):
    kind = args.state_kind
    return {"a5": A5Task, "pi": InterferenceTask}[kind](**getattr(args, "state_task", {}))


def n_classes(task):
    return 60 if isinstance(task, A5Task) else task.n_values


def make_model(task, backbone, d_model):
    return StateModel(backbone, task.input_sizes(), n_classes(task), d_model)


def _tensors(batch, device):
    return [torch.as_tensor(x, device=device) for x in batch["inputs"]], torch.as_tensor(batch["target"], device=device)


def loss_fn(logits, target):
    return F.cross_entropy(logits.flatten(0, 1).float(), target.flatten(), ignore_index=-1)


@torch.no_grad()
def predict(model, data, batch_size, device):
    model.eval()
    n = data["target"].shape[0]
    out = []
    for s in range(0, n, batch_size):
        inputs = [torch.as_tensor(x[s:s + batch_size], device=device) for x in data["inputs"]]
        out.append(model(inputs).argmax(-1).cpu().numpy())
    model.train()
    return np.concatenate(out)


def test_sets(task, args):
    """{name: data}: A5 at each length of state_eval_lengths; PI at each update count of state_eval_updates."""
    if isinstance(task, A5Task):
        return {f"L{L}": task.sample(n, L, np.random.default_rng(10_000 + L))
                for L, n in zip(args.state_eval_lengths, args.state_eval_seqs)}
    return {f"u{u}": task.sample(args.state_eval_seqs, u, np.random.default_rng(10_000 + u))
            for u in args.state_eval_updates}


def train_state(args, cli, device, build_backbone):
    """Train and evaluate one model per seed in args.state_seeds; writes results.json and metrics.txt to
    <out-dir>/state/<name>__<date>/."""
    from dka.utils import seed_everything, count_parameters
    task = make_task(args)
    steps = args.state_steps
    name = cli.name or cli.preset
    run_dir = os.path.join(cli.out_dir, "state", f"{name}__{datetime.date.today()}")
    os.makedirs(run_dir, exist_ok=True)
    tests = test_sets(task, args)
    results = {"preset": cli.preset, "kind": type(task).__name__, "task": asdict(task), "steps": steps,
               "blocks": args.num_blocks, "batch": args.batch_size, "seeds": {}}
    path = os.path.join(run_dir, "results.json")
    for seed in args.state_seeds:
        seed_everything(seed)
        model = make_model(task, build_backbone(args), args.d_e).to(device)
        if seed == args.state_seeds[0]:
            print(f"{cli.preset}: {count_parameters(model):,} parameters, {args.num_blocks} block(s), {steps} steps "
                  f"of {args.batch_size}", flush=True)
        lr = getattr(args, "train_lr", None) or 1e-3
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05,
                                                    anneal_strategy="cos", div_factor=25.0, final_div_factor=1000.0)
        rng = np.random.default_rng(seed)
        t0, run_loss = time.time(), 0.0
        for step in range(1, steps + 1):
            size = args.seq_len if isinstance(task, A5Task) else task.train_updates(rng)
            inputs, target = _tensors(task.sample(args.batch_size, size, rng), device)
            loss = loss_fn(model(inputs), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run_loss += loss.item()
            if step % 500 == 0 or step == steps:
                first = next(iter(tests))
                small = {k: (v[:64] if not isinstance(v, list) else [x[:64] for x in v]) for k, v in tests[first].items()}
                m = task.metrics(predict(model, small, 64, device), small)
                print(f"seed {seed} step {step}: train loss {run_loss / 500:.4f} | {first} acc {m['acc']:.3f} | "
                      f"{time.time() - t0:.0f}s", flush=True)
                run_loss = 0.0
        res = {}
        for tname, data in tests.items():
            res[tname] = task.metrics(predict(model, data, args.state_eval_batch, device), data)
        res["train_time_s"] = time.time() - t0
        results["seeds"][seed] = res
        print(f"seed {seed} final: " + " | ".join(
            f"{k}: acc {v['acc']:.3f}" + (f" solved {v['solved_length']}" if "solved_length" in v else "")
            + (f" stale {v['stale_share']:.2f}" if "stale_share" in v else "")
            for k, v in res.items() if isinstance(v, dict)), flush=True)
        torch.save(model.state_dict(), os.path.join(run_dir, f"model_seed{seed}.pt"))
        with open(path, "w") as f:
            json.dump(results, f, indent=1)
    write_summary(results, os.path.join(run_dir, "metrics.txt"))


def write_summary(results, path):
    """Per test set: accuracy (mean and standard error over seeds), with the solved length (A5; also its best over
    seeds) or the stale share of the errors (PI)."""
    seeds = list(results["seeds"].values())
    names = [k for k, v in seeds[0].items() if isinstance(v, dict)]
    lines = [f"# {results['preset']}: {results['kind']}, {results['blocks']} block(s), {len(seeds)} seed(s)"]
    for n in names:
        acc = np.array([s[n]["acc"] for s in seeds])
        se = acc.std(ddof=1) / math.sqrt(len(acc)) if len(acc) > 1 else 0.0
        line = f"{n:6s} acc {acc.mean():.3f} +- {se:.3f}"
        if "solved_length" in seeds[0][n]:
            sl = [s[n]["solved_length"] for s in seeds]
            line += f"  solved length {np.mean(sl):.1f} (best {max(sl)})"
        if "stale_share" in seeds[0][n]:
            line += f"  stale share of errors {np.nanmean([s[n]['stale_share'] for s in seeds]):.2f}"
        lines.append(line)
    lines.append(f"train time per seed {np.mean([s['train_time_s'] for s in seeds]):.0f}s")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)

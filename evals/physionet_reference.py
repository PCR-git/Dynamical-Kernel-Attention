"""
The reference predictors of PhysioNet's next-measurement task (paper, Appendix "PhysioNet", paragraph "Reference
predictors") and the diagnostic run before the attention models: does PhysioNet leave room for filtering at all?

  last value: each query predicts its variable's previous reading in the stay;
  Kalman filter per variable: each variable is an Ornstein-Uhlenbeck process in continuous time (mean m, stationary
      variance v, decay rate mu per hour) observed with noise eta^2; the query predicts the filter's mean at its time,
      from the variable's earlier readings in the stay; (m, v, mu, eta^2) are fitted per variable by maximum
      likelihood (the filter's prediction-error decomposition) on the training stays.
  A variable's first reading in a stay is predicted by its training mean, by both.

Reports, on the validation stays (or --split test), the MSE of both overall and per bucket (dense / sparse / after
gap / first / other) and the filter's relative gain over the last value; and per variable: readings per stay, the
median gap between readings, the fitted noise-to-drift ratio eta^2 / (v (1 - e^{-2 mu dt_med})) at the median gap,
the share of its queries in each bucket, and both MSEs. All errors in the normalized units of the task.

    python evals/physionet_reference.py --out C:/dka_runs/physionet_reference
    python evals/physionet_reference.py --dataset ushcn --out C:/dka_runs/ushcn_reference   (times in days; buckets
        and variables of dka/training/ushcn.py)
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dka.training import physionet as P  # noqa: E402
from dka.training.physionet import BUCKETS, query_buckets  # noqa: E402

PARAMS, N_VARS, load_records_next = P.PARAMS, P.N_VARS, P.load_records_next
WINDOWS = (P.DENSE_H, P.GAP_H)                 # the bucket windows (the dataset's time units)
INIT_DECAY = 1 / 24                            # the filter's initial decay rate: a day, in the dataset's time units


def use_ushcn():
    """Switch the module to USHCN (dka/training/ushcn.py): its variables, loader, bucket windows, times in days."""
    global PARAMS, N_VARS, load_records_next, WINDOWS, INIT_DECAY
    from dka.training import ushcn as U
    PARAMS, N_VARS, load_records_next, WINDOWS, INIT_DECAY = (list(U.VARIABLES), U.N_VARS, U.load_records_next,
                                                              (U.DENSE_D, U.GAP_D), 1 / 30)


def normalized(records, idx, lo, hi):
    """Per stay: (t hours, k, normalized x), for the stays idx."""
    scale = hi - lo
    scale = scale + (scale == 0) * 1e-8
    return [(records[i][1], records[i][2], (records[i][3] - lo[records[i][2]]) / scale[records[i][2]]) for i in idx]


def sequences(stays, k):
    """The readings of variable k in each stay that has any: padded times and values [n, L] and a mask."""
    seqs = [(t[kk == k], x[kk == k]) for t, kk, x in stays]
    seqs = [s for s in seqs if len(s[0])]
    L = max((len(s[0]) for s in seqs), default=0)
    T, X, M = (np.zeros((len(seqs), L)) for _ in range(3))
    for i, (t, x) in enumerate(seqs):
        T[i, :len(t)], X[i, :len(t)], M[i, :len(t)] = t, x, 1
    return T, X, M.astype(bool)


def ou_filter(theta, T, X, M):
    """Kalman filter of the OU process with noise over padded sequences (torch, float64): (negative log-likelihood of
    the readings after the first ones, the one-step predictive means [n, L] (from the earlier readings; the first
    reading's entry is m)). theta = (m, log v, log mu, log eta^2)."""
    m, v, mu, eta = theta[0], theta[1].exp(), theta[2].exp(), theta[3].exp()
    n, L = X.shape
    mean, P = m.expand(n).clone(), v.expand(n).clone()
    nll, preds, t_prev = 0.0, [], T[:, 0]
    for j in range(L):
        a = torch.exp(-mu * (T[:, j] - t_prev)) if j > 0 else torch.ones(n, dtype=X.dtype)
        mean_p, P_p = m + a * (mean - m), a * a * P + v * (1 - a * a)
        preds.append(mean_p)
        S = P_p + eta + 1e-10
        r = X[:, j] - mean_p
        mk = M[:, j]
        nll = nll + 0.5 * ((torch.log(2 * math.pi * S) + r * r / S) * mk).sum()
        g = P_p / S
        mean = torch.where(mk, mean_p + g * r, mean)
        P = torch.where(mk, (1 - g) * P_p, P)
        t_prev = torch.where(mk, T[:, j], t_prev)
    return nll, torch.stack(preds, 1)


def fit_variable(T, X, M, x_mean):
    """MLE of (m, v, mu, eta^2) for one variable's training sequences; starts at the training mean, the variance split
    evenly between state and noise, and a decay time of a day."""
    T, X, M = (torch.as_tensor(a) for a in (T, X, M))
    var = float(X[M].var()) if M.sum() > 1 else 0.01
    init = torch.tensor([x_mean, math.log(max(var, 1e-6) / 2), math.log(INIT_DECAY), math.log(max(var, 1e-6) / 2)],
                        dtype=torch.float64)
    mean_nll = lambda th: ou_filter(th, T, X, M)[0] / max(int(M.sum()), 1)
    theta = init.clone().requires_grad_(True)
    try:                                        # quasi-Newton; falls back to Adam if the line search breaks down
        opt = torch.optim.LBFGS([theta], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            nll = mean_nll(theta)
            nll.backward()
            return nll
        opt.step(closure)
        ok = bool(torch.isfinite(theta).all() and torch.isfinite(mean_nll(theta.detach())))
    except (IndexError, RuntimeError):
        ok = False
    if not ok:
        theta = init.clone().requires_grad_(True)
        opt = torch.optim.Adam([theta], lr=0.05)
        for _ in range(600):
            opt.zero_grad()
            nll = mean_nll(theta)
            nll.backward()
            opt.step()
    return theta.detach()


def predict(stays, params, x_mean):
    """Per stay, the queries' predictions in time order: (last value, filter) [n] each, and the buckets."""
    out = []
    for t, k, x in stays:
        last, filt = np.empty(len(t)), np.empty(len(t))
        b = query_buckets(t, k, *WINDOWS)
        for var in np.unique(k):
            sel = np.flatnonzero(k == var)
            tv, xv = t[sel], x[sel]
            last[sel] = np.concatenate([[x_mean[var]], xv[:-1]])
            T, X, M = (torch.as_tensor(a[None]) for a in (tv, xv, np.ones_like(xv, bool)))
            _, pr = ou_filter(params[var], T, X, M)
            p = pr[0].numpy()
            p[0] = x_mean[var]
            filt[sel] = p
        out.append((last, filt, b, k, x))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=("physionet", "ushcn"), default="physionet")
    p.add_argument("--root", default=None, help="default: datasets/physionet2012 or datasets/ushcn")
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--out", default="C:/dka_runs/physionet_reference")
    cli = p.parse_args()
    if cli.dataset == "ushcn":
        use_ushcn()
    cli.root = cli.root or ("datasets/ushcn" if cli.dataset == "ushcn" else "datasets/physionet2012")
    os.makedirs(cli.out, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    records, (tr, va, te), (lo, hi) = load_records_next(cli.root)
    train = normalized(records, tr, lo, hi)
    evals = normalized(records, va if cli.split == "val" else te, lo, hi)
    all_x = np.concatenate([x for _, _, x in train])
    all_k = np.concatenate([k for _, k, _ in train])
    x_mean = np.array([all_x[all_k == k].mean() if (all_k == k).any() else 0.0 for k in range(N_VARS)])

    params, per_var = {}, {}
    for k in range(N_VARS):
        T, X, M = sequences(train, k)
        params[k] = fit_variable(T, X, M, x_mean[k])
        m, v, mu, eta = float(params[k][0]), *(float(np.exp(params[k][i])) for i in (1, 2, 3))
        gaps = (T[:, 1:] - T[:, :-1])[M[:, 1:]]
        dt_med = float(np.median(gaps)) if len(gaps) else float("nan")
        drift = v * (1 - math.exp(-2 * mu * dt_med)) if len(gaps) else float("nan")
        per_var[PARAMS[k]] = dict(readings_per_stay=float(M.sum(1).mean()), stays_with=int(len(M)),
                                  median_gap_h=dt_med, m=m, v=v, mu_per_h=mu, eta2=eta,
                                  noise_to_drift=eta / drift if drift and drift > 0 else float("inf"))
        print(f"fitted {PARAMS[k]:12s} readings/stay {M.sum(1).mean():6.1f}  gap {dt_med:6.2f} h  "
              f"noise/drift {per_var[PARAMS[k]]['noise_to_drift']:8.3f}", flush=True)

    preds = predict(evals, params, x_mean)
    se = {m: np.zeros(len(BUCKETS)) for m in ("last", "filter")}
    n = np.zeros(len(BUCKETS))
    vse = {m: np.zeros(N_VARS) for m in ("last", "filter")}
    vn, vb = np.zeros(N_VARS), np.zeros((N_VARS, len(BUCKETS)))
    for last, filt, b, k, x in preds:
        for name, pr in (("last", last), ("filter", filt)):
            np.add.at(se[name], b, (pr - x) ** 2)
            np.add.at(vse[name], k, (pr - x) ** 2)
        np.add.at(n, b, 1)
        np.add.at(vn, k, 1)
        np.add.at(vb, (k, b), 1)
    res = {"split": cli.split, "queries": int(n.sum()), "share": dict(zip(BUCKETS, (n / n.sum()).tolist()))}
    for name in ("last", "filter"):
        res[name] = {"all": float(se[name].sum() / n.sum())}
        res[name].update({b: float(se[name][i] / n[i]) for i, b in enumerate(BUCKETS) if n[i]})
    res["filter_gain"] = {b: 1 - res["filter"][b] / res["last"][b] for b in res["filter"] if res["last"][b] > 0}
    for k in range(N_VARS):
        d = per_var[PARAMS[k]]
        d["queries"] = int(vn[k])
        d["share"] = dict(zip(BUCKETS, (vb[k] / max(vn[k], 1)).tolist()))
        d["mse_last"], d["mse_filter"] = (float(vse[m][k] / vn[k]) if vn[k] else float("nan")
                                          for m in ("last", "filter"))
    res["per_variable"] = per_var
    with open(os.path.join(cli.out, f"reference_{cli.split}.json"), "w") as f:
        json.dump(res, f, indent=1)

    title = "USHCN (times in days)" if cli.dataset == "ushcn" else "PhysioNet 2012 (times in hours)"
    lines = [f"# {title} next measurement, reference predictors on the {cli.split} stays "
             f"({res['queries']:,} queries; MSE x1e-2, normalized units)",
             "bucket     share   last    filter  filter gain"]
    for b in ("all",) + BUCKETS:
        if b in res["filter"]:
            sh = 1.0 if b == "all" else res["share"][b]
            lines.append(f"{b:9s} {sh:6.3f}  {res['last'][b] * 1e2:6.3f}  {res['filter'][b] * 1e2:6.3f}  "
                         f"{res['filter_gain'][b] * 100:+6.1f}%")
    lines += ["", "variable     queries  rdg/stay  gap     noise/drift  dense  sparse  gap    last    filter  gain"]
    for name, d in sorted(per_var.items(), key=lambda kv: -kv[1]["queries"]):
        gain = 1 - d["mse_filter"] / d["mse_last"] if d["mse_last"] and d["mse_last"] > 0 else float("nan")
        lines.append(f"{name:12s} {d['queries']:7d}  {d['readings_per_stay']:8.1f}  {d['median_gap_h']:6.2f}  "
                     f"{d['noise_to_drift']:11.3f}  {d['share']['dense']:5.2f}  {d['share']['sparse']:6.2f}  "
                     f"{d['share']['gap']:5.2f}  {d['mse_last'] * 1e2:6.3f}  {d['mse_filter'] * 1e2:6.3f}  "
                     f"{gain * 100:+5.1f}%")
    text = "\n".join(lines)
    with open(os.path.join(cli.out, f"reference_{cli.split}.txt"), "w") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

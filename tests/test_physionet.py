"""
Checks of the PhysioNet 2012 forecasting task (dka/training/physionet.py): parsing, t-PatchGNN's split, normalization
and metric, the token sequences (no target leaks into the input), and the models' measurement times (the baselines'
RoPE / ALiBi with t_measure reduce to positions at t = 0..L-1 and are shift invariant; every .p12 model is causal).
Runs on the CPU; needs datasets/physionet2012 (set-a/b/c).

    python tests/test_physionet.py
"""

import math
import os
import sys
import tempfile

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from dka.training import physionet as P
from dka.training.presets import make_args, build_backbone

ROOT = os.path.join(REPO, "datasets", "physionet2012")


def test_parse_record_averages_repeats():
    text = ("Time,Parameter,Value\n00:00,RecordID,5\n00:00,Age,54\n00:00,Height,-1\n00:07,HR,70\n00:07,HR,80\n"
            "00:07,Temp,37\n25:30,HR,90\n")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "5.txt")
        open(path, "w").write(text)
        rid, t, k, x = P.parse_record(path)
    hr = P.PARAMS.index("HR")
    assert rid == 5 and len(t) == 5
    assert np.isclose(x[(k == hr) & np.isclose(t, 7 / 60)], 75.0).all()           # averaged
    assert x[k == P.PARAMS.index("Height")][0] == -1.0                               # kept, as t-PatchGNN
    assert np.isclose(t[-1], 25.5)


def test_records_match_raw_files():
    """Independent reading of a few raw files: every (time, variable) mean equals the parsed record."""
    recs = P.load_records(ROOT)
    assert len(recs) == 12000
    for i in (0, 4321, 11999):
        rid, t, k, x = recs[i]
        s = "abc"[i // 4000]
        lines = open(os.path.join(ROOT, f"set-{s}", f"{rid}.txt")).read().splitlines()[1:]
        acc = {}
        for line in lines:
            tm, p, v = line.split(",")
            if p in ("RecordID", ""):
                continue
            h, m = tm.split(":")
            acc.setdefault((int(h) * 60 + int(m), P.PARAMS.index(p)), []).append(float(v))
        assert len(acc) == len(t)
        for tt, kk, xx in zip(t, k, x):
            assert np.isclose(np.mean(acc[(round(tt * 60), kk)]), xx)


def test_split_and_tokens():
    (tr, va, te), (lo, hi) = P.load_splits(ROOT)
    assert (len(tr), len(va), len(te)) == (7200, 2400, 2400)
    idx = P.split_indices(12000)
    assert len(set(np.concatenate(idx))) == 12000
    for s in (tr, va, te):
        real = s.var >= 0
        q = s.is_query
        assert (s.value[q] == 0).all() and (s.target[~q] == 0).all()               # no target in the input
        assert (s.var[q] >= P.N_VARS).all() and (s.var[real & ~q] < P.N_VARS).all()
        assert (s.time[real & ~q] < P.HISTORY_H / P.TIME_UNIT_H).all()
        assert (s.time[q] >= P.HISTORY_H / P.TIME_UNIT_H - 1e-9).all()
        first_q = np.where(q.any(1), q.argmax(1), real.sum(1))                     # queries after every observation
        assert ((~q) & real & (np.arange(s.var.shape[1])[None] >= first_q[:, None])).sum() == 0
        assert (np.diff(np.where(real, s.time, np.inf), axis=1)[real[:, 1:]] >= 0).all()   # time order
        seen = np.concatenate([tr.value[(tr.var >= 0) & ~tr.is_query], va.value[(va.var >= 0) & ~va.is_query]])
    assert seen.min() >= -1e-9 and seen.max() <= 1 + 1e-9                         # min-max over train + val


def _tpatch_compute_error(truth, pred_y, mask, reduce):
    """t-PatchGNN's lib/evaluation.py compute_error (MSE), verbatim in substance."""
    if len(pred_y.shape) == 3:
        pred_y = pred_y.unsqueeze(dim=0)
    n_traj_samples, n_batch, n_tp, n_dim = pred_y.size()
    truth_repeated = truth.repeat(pred_y.size(0), 1, 1, 1)
    mask = mask.repeat(pred_y.size(0), 1, 1, 1)
    error = ((truth_repeated - pred_y) ** 2) * mask
    error_var_sum = error.reshape(-1, n_dim).sum(dim=0)
    mask_count = mask.reshape(-1, n_dim).sum(dim=0)
    if reduce == "mean":
        error_var_avg = error_var_sum / (mask_count + 1e-8)
        return error_var_avg.sum() / torch.count_nonzero(mask_count)
    return error_var_sum, mask_count


def test_metric_matches_tpatchgnn():
    """Our token-layout metric and loss equal t-PatchGNN's dense-layout compute_error on the same predictions."""
    g = torch.Generator().manual_seed(0)
    B, T, D = 6, 9, P.N_VARS
    mask = (torch.rand(B, T, D, generator=g) < 0.15).double()
    mask[:, :, 3] = 0                                                                   # a variable with no targets
    truth, pred = torch.rand(B, T, D, generator=g, dtype=torch.float64), torch.rand(B, T, D, generator=g, dtype=torch.float64)
    # their evaluation(): sums over two batches, then per-variable means averaged over variables with targets
    se, n = zip(*(_tpatch_compute_error(truth[s], pred[s], mask[s], "sum") for s in (slice(0, 3), slice(3, 6))))
    se, n = sum(se), sum(n)
    theirs = ((se / (n + 1e-8)).sum() / torch.count_nonzero(n)).item()
    # the same entries as our tokens: one query token per observed (time, variable)
    b, t, k = torch.nonzero(mask, as_tuple=True)
    L = int(torch.bincount(b, minlength=B).max())
    var, tgt, prd, q = (torch.zeros(B, L, dtype=torch.long), torch.zeros(B, L, dtype=torch.float64),
                        torch.zeros(B, L, dtype=torch.float64), torch.zeros(B, L, dtype=torch.bool))
    fill = [0] * B
    for bi, ti, ki in zip(b.tolist(), t.tolist(), k.tolist()):
        j = fill[bi]
        var[bi, j], tgt[bi, j], prd[bi, j], q[bi, j] = P.N_VARS + ki, truth[bi, ti, ki], pred[bi, ti, ki], True
        fill[bi] += 1
    sums = P.ErrorSums()
    sums.add(prd[:3], tgt[:3], var[:3], q[:3])
    sums.add(prd[3:], tgt[3:], var[3:], q[3:])
    assert abs(sums.result()["mse"] - theirs) < 1e-8     # (their 1e-8 in each denominator)
    loss = P.batch_loss(prd, tgt, var, q).item()
    assert abs(loss - _tpatch_compute_error(truth, pred, mask, "mean").item()) < 1e-8


def _layer(preset, **kw):
    args = make_args(preset, device=torch.device("cpu"), batch_size=2, num_blocks=1, d_e=32, d_k_total=32,
                     d_v_total=32, n_heads=4, **kw)
    torch.manual_seed(0)
    return build_backbone(args).double()


def test_baseline_times_reduce_to_positions():
    """With t = 0..L-1 the baselines' RoPE / ALiBi / stick-breaking equal their regular-position versions, and shifting
    every time by a constant changes nothing."""
    x = torch.randn(2, 11, 32, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    pos = torch.arange(11, dtype=torch.float64).expand(2, -1)
    for preset in ("B2.rope", "B1", "B2", "B11", "B11.rope"):
        net = _layer(preset)
        ref, _ = net(x)
        out, _ = net(x, t_measure=pos)
        shifted, _ = net(x, t_measure=pos + 37.5)
        assert torch.allclose(ref, out, atol=1e-10), preset
        assert torch.allclose(ref, shifted, atol=1e-8), preset


def test_models_are_causal_and_train():
    """Every .p12 model (explicit kernels on the CPU) runs on irregular times, gets gradients, and an output depends
    only on earlier tokens."""
    g = torch.Generator().manual_seed(2)
    var = torch.randint(0, 2 * P.N_VARS, (2, 13), generator=g)
    value = torch.rand(2, 13, generator=g, dtype=torch.float64)
    time = torch.cumsum(torch.rand(2, 13, generator=g, dtype=torch.float64) * 3, 1)
    time[:, 4] = time[:, 3]                                                            # equal times occur
    for preset in ("K3.lean.tr.p12", "K3.lean.F.p12", "D3.b1.r1e4.lean.tr.p12", "B2.rope.p12", "B1.p12", "B11.p12",
                   "B11.rope.p12"):
        kw = dict(dka_kernel="explicit")
        model = P.PhysioNetModel(_layer(preset, **kw), 32).double()
        out = model(var, value, time)
        out.pow(2).mean().backward()
        assert torch.isfinite(out).all(), preset
        assert model.value_in.weight.grad.abs().sum() > 0 and model.readout.weight.grad.abs().sum() > 0, preset
        v2 = value.clone()
        v2[:, 8:] += 1.0
        out2 = model(var, v2, time)
        assert torch.allclose(out[:, :8], out2[:, :8], atol=1e-10), preset
        assert not torch.allclose(out[:, 8:], out2[:, 8:]), preset


def test_fused_matches_explicit_gpu():
    """On a real batch (irregular times, repeated times), the fused Triton DKA and DKA-C give the explicit kernels'
    forecasts and gradients; every .p12 model runs forward and backward on the GPU."""
    if not torch.cuda.is_available():
        print("  (skipped: no GPU)")
        return
    dev = torch.device("cuda")
    (tr, _, _), _ = P.load_splits(ROOT)
    b = P.to_device(tr, slice(0, 8), dev)
    L = int((b["var"] >= 0).sum(1).max())
    b = {k: v[:, :L] for k, v in b.items()}
    assert int((b["time"].diff(dim=1) == 0).sum()) > 0
    for preset in ("K3.lean.tr.p12", "D3.b1.r1e4.lean.tr.p12"):
        outs, grads = [], []
        for kernel in ("explicit", "triton"):
            torch.manual_seed(0)
            args = make_args(preset, device=dev, batch_size=8, dka_kernel=kernel)
            model = P.PhysioNetModel(build_backbone(args), args.d_e).to(dev)
            pred = model(b["var"], b["value"].float(), b["time"])
            P.batch_loss(pred, b["target"].float(), b["var"], b["is_query"]).backward()
            outs.append(pred.detach())
            grads.append(torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]))
        d_out = ((outs[0] - outs[1]).abs().max() / outs[0].abs().max()).item()
        d_grad = ((grads[0] - grads[1]).norm() / grads[0].norm()).item()
        print(f"  {preset}: explicit vs triton, output {d_out:.1e}, gradient {d_grad:.1e}")
        assert d_out < 1e-3 and d_grad < 1e-2, preset
    for preset in ("K3.lean.F.p12", "B2.rope.p12", "B1.p12", "B11.p12", "B11.rope.p12"):
        torch.manual_seed(0)
        args = make_args(preset, device=dev, batch_size=8)
        model = P.PhysioNetModel(build_backbone(args), args.d_e).to(dev)
        pred = model(b["var"], b["value"].float(), b["time"])
        P.batch_loss(pred, b["target"].float(), b["var"], b["is_query"]).backward()
        assert torch.isfinite(pred).all(), preset


# ---------------------------------------------------------------------------------------------------
# Next-measurement prediction (p12_task="next")
# ---------------------------------------------------------------------------------------------------

def test_next_buckets():
    """A query's bucket counts its variable's strictly earlier readings: dense >= 3 in the last 6 h, sparse exactly
    1, after gap none in the last 12 h but some before, first none before."""
    t = np.array([0.0, 1.0, 2.0, 3.0, 3.5, 20.0, 20.5, 33.0, 0.5])
    k = np.array([7, 7, 7, 7, 7, 7, 7, 7, 9])
    order = np.argsort(t, kind="stable")
    b = dict(zip(order, P.query_buckets(t[order], k[order])))
    names = [P.BUCKETS[b[i]] for i in range(len(t))]
    assert names == ["first", "sparse", "other", "dense", "dense", "gap", "sparse", "gap", "first"], names


def test_next_tokens_and_split():
    """Each measurement is a query token then an observation token with the same variable and time; the query's
    target is the observation's value; the split is 80/10/10, disjoint, in record order; the static descriptors'
    missing value -1 is dropped."""
    records, (tr, va, te), (lo, hi) = P.load_records_next(ROOT)
    assert (len(tr), len(va), len(te)) == (9600, 1200, 1200)
    assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))
    for _, t, k, x in records[:200]:
        assert not ((k < P.N_STATIC) & (x == -1)).any()
    s = P.build_split_next(records, tr[:5], lo, hi)
    for r in range(5):
        n = int((s.var[r] >= 0).sum())
        var, q = s.var[r, :n], s.is_query[r, :n]
        assert q[0::2].all() and not q[1::2].any()
        assert (var[0::2] - P.N_VARS == var[1::2]).all()
        assert np.allclose(s.target[r, :n:2], s.value[r, 1:n:2]) and (s.value[r, :n:2] == 0).all()
        assert (s.time[r, :n:2] == s.time[r, 1:n:2]).all() and (np.diff(s.time[r, :n]) >= 0).all()
        assert (s.bucket[r, 1:n:2] == -1).all() and (s.bucket[r, :n:2] >= 0).all()


def test_next_micro_batches_give_the_same_gradient():
    """The pooled loss accumulated over micro-batches (each part's squared errors over the batch's query count)
    gives the full batch's gradient."""
    from dka.training.presets import make_args, build_backbone
    records, (tr, _, _), (lo, hi) = P.load_records_next(ROOT)
    s = P.build_split_next(records, tr[:6], lo, hi)
    args = make_args("B2.rope.pn", device="cpu", d_e=32, d_k_total=32, d_v_total=32, n_heads=2, num_blocks=1)
    torch.manual_seed(0)
    model = P.PhysioNetModel(build_backbone(args), args.d_e).double()

    def grads(micro):
        model.zero_grad()
        n_q = float(s.is_query.sum())
        for m0 in range(0, 6, micro):
            b = P.to_device(s, np.arange(m0, min(m0 + micro, 6)), "cpu")
            L = int((b["var"] >= 0).sum(1).max())
            b = {k: v[:, :L] for k, v in b.items()}
            pred = model(b["var"], b["value"], b["time"])
            ((((pred - b["target"]) ** 2) * b["is_query"]).sum() / n_q).backward()
        return [p.grad.clone() for p in model.parameters() if p.grad is not None]
    full, parts = grads(6), grads(2)
    for g1, g2 in zip(full, parts):
        assert torch.allclose(g1, g2, atol=1e-12)


def test_reference_filter_recovers_an_ou_process():
    """evals/physionet_reference.py: the maximum-likelihood fit of the OU-with-noise filter recovers the parameters
    of simulated irregular readings, and its predictions beat the last value when the readings are noisy."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("ref", os.path.join(REPO, "evals", "physionet_reference.py"))
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    rng = np.random.default_rng(0)
    m, v, mu, eta = 0.4, 0.02, 0.2, 0.01
    T, X = np.zeros((400, 30)), np.zeros((400, 30))
    for i in range(400):
        t = np.cumsum(rng.exponential(1.0, 30))
        x = m + math.sqrt(v) * rng.standard_normal()
        for j in range(30):
            if j:
                a = math.exp(-mu * (t[j] - t[j - 1]))
                x = m + a * (x - m) + math.sqrt(v * (1 - a * a)) * rng.standard_normal()
            T[i, j], X[i, j] = t[j], x + math.sqrt(eta) * rng.standard_normal()
    M = np.ones_like(T, bool)
    th = ref.fit_variable(T, X, M, X.mean())
    est = (float(th[0]), *(float(np.exp(th[i])) for i in (1, 2, 3)))
    for got, want in zip(est, (m, v, mu, eta)):
        assert abs(got - want) < 0.25 * want + 0.01, (est, (m, v, mu, eta))
    _, pred = ref.ou_filter(th, *(torch.as_tensor(a) for a in (T, X, M)))
    filt = ((pred.numpy()[:, 1:] - X[:, 1:]) ** 2).mean()
    last = ((X[:, :-1] - X[:, 1:]) ** 2).mean()
    assert filt < 0.9 * last, (filt, last)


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

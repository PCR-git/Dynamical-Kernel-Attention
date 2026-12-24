"""Replay the step a train_diagnose run failed on (diagnose_dump.pt): the forward and backward under the run's kernel
and the explicit one, and the first block whose output, or the first parameter whose gradient, is non-finite. With
DKA's fused kernel, the inputs of the first fused call that returns a non-finite output go to fused_inputs.pt in the run
directory, with each head's non-finite rows and input ranges, and the call is repeated under other tile configurations.

usage: python evals/replay_diag.py <preset> <run_dir>
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _ROOT)
import math
import os
import sys

import torch

import dka.fused_dka as fd
from dka.training.presets import make_args, build_language_model

_CAUGHT = {}


def _capture(fn):
    def wrapped(*a, **kw):
        out = fn(*a, **kw)
        if not _CAUGHT and not all(torch.isfinite(o).all() for o in out[:2]):
            _CAUGHT.update(args=[x.detach().clone() if isinstance(x, torch.Tensor) else x for x in a],
                           kwargs={k: (tuple(y.detach().clone() if isinstance(y, torch.Tensor) else y for y in v)
                                       if isinstance(v, tuple) else v) for k, v in kw.items()}, out=out)
        return out
    return wrapped


_ORIG = fd.dka_fused_forward
fd.dka_fused_forward = _capture(_ORIG)


def replay(preset, dump, device, **overrides):
    args = make_args(preset, device=device, batch_size=dump["batch"]["input_ids"].shape[0], **overrides)
    model = build_language_model(args).to(device)
    model.load_state_dict(dump["model"])
    model.train()
    bad = []

    def hook(name):
        def f(_, __, out):
            t = out[0] if isinstance(out, tuple) else out
            if isinstance(t, torch.Tensor) and not torch.isfinite(t).all() and not bad:
                bad.append(name)
        return f
    hs = [m.register_forward_hook(hook(n)) for n, m in model.named_modules() if n]
    ids, labels = dump["batch"]["input_ids"].to(device), dump["batch"]["labels"].to(device)
    loss, _ = model.loss(ids, labels, causal=True)
    for h in hs:
        h.remove()
    print(f"  loss {loss.item():.4f}; first non-finite module output: {bad[0] if bad else None}")
    if math.isfinite(loss.item()):
        loss.backward()
        nf = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        gn = torch.sqrt(sum(p.grad.float().pow(2).sum() for p in model.parameters() if p.grad is not None
                            and torch.isfinite(p.grad).all()))
        print(f"  non-finite gradients in {len(nf)} parameters: {nf[:12]}; finite-part norm {gn.item():.3g}")
    return model


def _rng(x):
    x = x.float()
    return f"[{x.min().item():.3g}, {x.max().item():.3g}]"


def report_fused(run):
    a, kw, out = _CAUGHT["args"], _CAUGHT["kwargs"], _CAUGHT["out"]
    torch.save({"args": [x.cpu() if isinstance(x, torch.Tensor) else x for x in a],
                "kwargs": {k: (tuple(y.cpu() if isinstance(y, torch.Tensor) else y for y in v)
                               if isinstance(v, tuple) else v) for k, v in kw.items()}},
               os.path.join(run, "fused_inputs.pt"))
    q, k, v, t, q_sq, k_sq, mu, v_inf, log_eta_sq, kappa = a[:10]
    acc, log_sig = out[:2]
    print(f"fused call: q {tuple(q.shape)} {q.dtype}, config {kw.get('config')}, rel {kw.get('rel') is not None}, "
          f"split {kw.get('split') is not None}")
    bad = ~torch.isfinite(acc).all(-1) | ~torch.isfinite(log_sig)                    # [B, H, N]
    rel, split = kw.get("rel"), kw.get("split")
    for h in range(q.shape[1]):
        if not bad[:, h].any():
            continue
        rows = bad[:, h].nonzero()
        print(f" head {h}: {rows.shape[0]} non-finite rows, first (b, i) {rows[:4].tolist()}; mu {mu[h].item():.3g} "
              f"v_inf {v_inf[h].item():.3g} beta {log_eta_sq[h].item():.3g} c {kappa[h].item():.3g}")
        print(f"   |q|^2 {_rng(q_sq[:, h])} |k|^2 {_rng(k_sq[:, h])}")
        if rel is not None:
            eta, lb, zr = (x.expand(q.shape[0], -1, -1)[:, h] for x in rel)
            print(f"   eta_v,j^2 {_rng(eta)} lb {_rng(lb)} zr {_rng(zr)}")
        if split is not None:
            print(f"   v_f,a {split[0][h].item():.3g} eta_a,j^2 {_rng(split[1].expand(q.shape[0], -1, -1)[:, h])} "
                  f"mu_a {split[2][h].item():.3g}")
    for cfg in ((64, 64, 4, 2), (64, 32, 4, 2), (128, 64, 8, 2), (128, 32, 8, 2), (32, 32, 4, 2)):
        try:
            o = _ORIG(*a, **dict(kw, config=cfg))
            nb = (~torch.isfinite(o[0]).all(-1) | ~torch.isfinite(o[1])).sum().item()
            print(f" config {cfg}: {nb} non-finite rows")
        except Exception as e:                                                    # noqa: BLE001 (resources)
            print(f" config {cfg}: {type(e).__name__}")


def main():
    preset, run = sys.argv[1], sys.argv[2]
    dump = torch.load(os.path.join(run, "diagnose_dump.pt"), map_location="cpu", weights_only=False)
    print(f"step {dump['step']}: loss {dump['loss']}, gradient norm {dump['grad_norm']}")
    bad = [k for k, v in dump["model"].items() if v.is_floating_point() and not torch.isfinite(v).all()]
    print("non-finite parameters before the step:", bad)
    gn = dump["history"].get("grad_norm", [])
    print("gradient norms, last 12 steps:", [f"{g:.3g}" for g in gn[-12:]], "max over the run", f"{max(gn):.3g}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name, ov in (("run's kernel", {}), ("explicit", dict(dka_kernel="explicit"))):
        print(name)
        torch.manual_seed(0)
        replay(preset, dump, dev, **ov)
        if _CAUGHT and name == "run's kernel":
            report_fused(run)


if __name__ == "__main__":
    main()

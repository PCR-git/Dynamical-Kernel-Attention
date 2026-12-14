"""Static-head drift at long lengths: does the null slot of DKA-C's static head lose to accumulated clutter?

Over PG-19 test spans within books (as eval_long), per query-position bin, for each model:
    nll        next-token NLL (nats) of the tokens in the bin
    DKA-C:       per layer, in the static heads (mu = 0) and, for reference, the decaying heads (mean over them):
               null      the null slot's share gamma^-2 / (gamma^-2 + S_eff_i) (1 = the head abstains)
               dV/V      |dV_i| / |V_i|, the size of the head's update
    baseline:  per layer, in the static heads (ALiBi slope 0 / unrotated) and the others:
               ent/log   entropy of the weights over log(i + 1) (1 = uniform over every key)
               out/V     |sum_j w_ij V_j| / |V_i|, the size of the head's output
The hypothesis: in DKA-C's static head the clutter's total evidence S_i grows with the number of keys, so the null share
falls with position and the update grows beyond what training saw; a softmax head's output stays a convex average.
CPU by default (explicit layers), so it runs next to training.

usage: python evals/null_share_diag.py <out.txt> <name=run_dir> [...] [--spans 4] [--span 32768] [--device cpu]
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT, _os.path.join(_ROOT, "evals")]   # run from the repo root: python evals/null_share_diag.py
import argparse
import math
import time
import types

import torch
import torch.nn.functional as F

from eval_extrapolation import latest_checkpoint
from eval_long import book_spans
from dka.dkac_attention import MultiheadIsotropicDKAC
from dka.model.baselines import MultiHeadAttentionLayer
from dka.training.lm_data import load_tokenizer, pg19_tokens
from dka.training.presets import build_language_model, checkpoint_args

BINS = (0, 512, 2048, 8192, 16384, 32768)


def load(run_dir, device):
    ckpt = torch.load(latest_checkpoint(run_dir), map_location="cpu", weights_only=False)
    args = checkpoint_args(ckpt)
    args.device = device
    args.dka_kernel = "explicit"                      # per-row diagnostics (and the CPU has no fused kernels)
    model = build_language_model(args)
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if unexpected or any(not k.endswith("forcing_mask") for k in missing):   # forcing_mask: built from the config,
        raise RuntimeError(f"state dict mismatch: missing {missing}, unexpected {unexpected}")   # newer than old runs
    return model.to(device).eval()


def instrument(model, rec):
    """Wrap each attention layer's _rows to accumulate per-position statistics in rec[layer][stat] ([N, 2]: static,
    other heads)."""
    for li, block in enumerate(model.backbone.blocks):
        layer, orig = block.attn, block.attn._rows
        if isinstance(layer, MultiheadIsotropicDKAC):
            def rows(self, p, t, Q, K, V, V_rot, cos, sin, i0, i1, *a, _orig=orig, _li=li, **k):
                r = _orig(p, t, Q, K, V, V_rot, cos, sin, i0, i1, *a, **k)
                dV, null, denom = r[0], r[2], r[6]
                static = p["mu"] == 0                                           # [H]
                share = (null / denom)[0]                                       # [nq, H]
                size = (dV[0].pow(2).sum((-1, -2)) / V[0, i0:i1].pow(2).sum((-1, -2)).clamp_min(1e-12)).sqrt()
                for name, x in (("null", share), ("dV/V", size)):
                    rec[_li].setdefault(name, []).append(torch.stack([x[:, static].mean(-1), x[:, ~static].mean(-1)], -1))
                return r
        elif isinstance(layer, MultiHeadAttentionLayer):
            def rows(self, Q, K, V, i0, i1, *a, _orig=orig, _li=li, **k):
                ctx, w = _orig(Q, K, V, i0, i1, *a, **k)
                static = (self.static_mask if self.static_mask is not None
                          else torch.zeros(Q.shape[1], dtype=torch.bool, device=Q.device))
                w0 = w[0].float()                                               # [H, nq, L]
                ent = -(w0 * torch.log(w0.clamp_min(1e-30))).sum(-1)            # [H, nq]
                ent = ent / torch.log(torch.arange(i0 + 1, i1 + 1, device=Q.device, dtype=ent.dtype)).clamp_min(1e-6)
                size = (ctx[0].pow(2).sum(-1) / V[0, :, i0:i1].pow(2).sum(-1).clamp_min(1e-12)).sqrt()   # [H, nq]
                for name, x in (("ent/log", ent.T), ("out/V", size.T)):
                    other = x[:, ~static].mean(-1)
                    st = x[:, static].mean(-1) if static.any() else torch.full_like(other, float("nan"))
                    rec[_li].setdefault(name, []).append(torch.stack([st, other], -1))
                return ctx, w
        else:
            continue
        layer._rows = types.MethodType(rows, layer)
        layer.query_chunk = 256


@torch.no_grad()
def token_nll(model, ids):
    out, _ = model.backbone(model.token_embedding(ids), causal=True)
    n = ids.shape[1] - 1
    nll = [F.cross_entropy(model.lm_head(out[0, s:min(s + 2048, n)]).float(), ids[0, s + 1:s + 2049], reduction="none")
           for s in range(0, n, 2048)]
    return torch.cat(nll)                                                       # [N - 1], position i predicts i + 1


def binned(x):
    """Mean over the positions of each bin (x [N, ...])."""
    return [x[a:min(b, x.shape[0])].float().mean(0) for a, b in zip(BINS[:-1], BINS[1:])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("runs", nargs="+", help="name=run_dir")
    p.add_argument("--spans", type=int, default=4)
    p.add_argument("--span", type=int, default=32768)
    p.add_argument("--device", default="cpu")
    p.add_argument("--data-dir", default="datasets")
    cli = p.parse_args()
    torch.set_num_threads(max(1, (_os.cpu_count() or 2) - 2))
    device = torch.device(cli.device)
    tok = load_tokenizer()
    spans = book_spans(pg19_tokens("test", tok, cli.data_dir), tok.eos_token_id, cli.span, cli.spans)
    heads = "bins (query positions): " + "  ".join(f"{a}-{b}" for a, b in zip(BINS[:-1], BINS[1:]))
    lines = [f"# {len(spans)} PG-19 test spans of {cli.span} tokens within books; {heads}",
             "# per layer: static heads | mean of the other heads"]
    for spec in cli.runs:
        name, run_dir = spec.split("=", 1)
        model = load(run_dir, device)
        rec = {li: {} for li in range(len(model.backbone.blocks))}
        instrument(model, rec)
        nll, t0 = [], time.time()
        stats = {li: {} for li in rec}
        for row in spans:
            for li in rec:
                rec[li].clear()
            nll.append(token_nll(model, row[None].to(device)))
            for li, d in rec.items():
                for k, v in d.items():
                    stats[li].setdefault(k, []).append(torch.cat(v))           # [N, 2]
            print(f"{name}: span {len(nll)}/{len(spans)} ({time.time() - t0:.0f}s)", flush=True)
        lines.append(f"\n{name}  ({run_dir})")
        lines.append("  nll        " + "  ".join(f"{x:7.3f}" for x in binned(torch.stack(nll).mean(0))))
        for li in stats:
            for k, v in stats[li].items():
                b = binned(torch.stack(v).mean(0))
                lines.append(f"  L{li} {k:<7}" + "  ".join(f"{x[0]:6.3f}|{x[1]:<6.3f}" for x in b))
        print("\n".join(lines[-1 - sum(len(s) for s in stats.values()) - 1:]), flush=True)
        with open(cli.out, "w") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

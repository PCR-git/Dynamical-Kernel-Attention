"""Per-head diagnostics of trained DKA-C / DKA checkpoints at the training length (E2 of
notes/dka_handover_notes.md).

For each model and each block, per head (means over positions 64..L-1 of WikiText-103 test blocks):
  horizon   1 / mu_h, in tokens
  tau       learned inverse temperature on the content term (1 without one)
  step      S_i / (gamma^-2 + S_i), the share of the update taken by the context
  abst      fraction of queries with step < 0.1 (the head mostly abstains)
  logJ      log S_i, the information from the context (DKA: J_i, exact; DKA-C: the composite S_i)
  lag50     lag below which half of the row's weight lies (median of the weight-by-lag distribution)
  nonrec    "non-recency" mass: the share of the row's weight that exceeds the smallest weight of any newer
            key, sum_j (a_ij - min_{j < j' <= i} a_ij')_+ / sum_j a_ij. Zero for a pure recency filter (weights
            non-increasing in lag); large when a head skips intervening tokens to take an older one.

Optionally (--maps DIR) saves the attention maps of the first block's first 256 positions, one panel per head.

usage: python evals/eval_diagnostics.py <out.txt> <name=run_dir> [...] [--blocks N] [--length L] [--maps DIR]
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT, _os.path.join(_ROOT, "evals")]   # run from the repo root: python evals/eval_diagnostics.py
import os
import sys

import torch

from eval_eviction import (MultiheadIsotropicDKAC, build_language_model, checkpoint_args, latest, load_tokenizer,
                           test_blocks)


def load(run_dir, dev):
    ckpt = torch.load(latest(run_dir), map_location="cpu", weights_only=False)
    args = checkpoint_args(ckpt)
    args.device = dev
    model = build_language_model(args).to(dev)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.eval(), ckpt["epoch"] + 1


def row_stats(A, lo):
    """A [B, N, N, H] weights (rows i, keys j). Returns lag50 and nonrec [H], averaged over rows i >= lo."""
    A = A[:, lo:].float()                                         # rows lo..N-1
    B, n, N, H = A.shape
    lag = torch.arange(lo, N, device=A.device)[:, None] - torch.arange(N, device=A.device)[None]   # [n, N]
    valid = (lag >= 0)[None, :, :, None]
    # reorder each row by lag: index k holds key j = i - k (zero beyond the row's start)
    by_lag = torch.gather(A, 2, lag.clamp_min(0)[None, :, :, None].expand(B, n, N, H)) * valid
    tot = by_lag.sum(dim=2).clamp_min(1e-30)                      # [B, n, H]
    cdf = by_lag.cumsum(dim=2) / tot[:, :, None]
    lag50 = (cdf < 0.5).sum(dim=2).float().mean(dim=(0, 1))
    # smallest weight among the newer keys (smaller lags), excluding the key itself
    shifted = torch.cat([torch.full_like(by_lag[:, :, :1], float("inf")), by_lag[:, :, :-1]], 2)
    newer_min = torch.cummin(shifted, dim=2).values
    excess = (by_lag - newer_min).clamp_min(0) * valid
    nonrec = (excess.sum(dim=2) / tot).mean(dim=(0, 1))
    return lag50, nonrec


def main():
    argv = sys.argv[1:]
    opt = {"--blocks": 32, "--length": 512, "--maps": None}
    for k in list(opt):
        if k in argv:
            j = argv.index(k)
            opt[k] = argv[j + 1] if k == "--maps" else int(argv[j + 1])
            del argv[j:j + 2]
    out_path, runs = argv[0], [a.split("=", 1) for a in argv[1:]]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N, lo = opt["--length"], 64
    blocks = test_blocks("wikitext103", load_tokenizer(), N, "datasets", 4)[:opt["--blocks"]]
    lines = []
    for name, run_dir in runs:
        model, epoch = load(run_dir, dev)
        layers = [m for m in model.modules() if isinstance(m, MultiheadIsotropicDKAC)]
        acc = [dict() for _ in layers]
        maps = {}
        with torch.no_grad():
            for b in range(0, len(blocks), 4):
                ids = blocks[b:b + 4].to(dev)
                _, infos = model(ids, causal=True, return_metadata=True)
                for l, info in enumerate(infos):
                    step = info["step"][:, lo:].float()
                    lag50, nonrec = row_stats(info["attn_mat"], lo)
                    vals = {"step": step.mean(dim=(0, 1)), "abst": (step < 0.1).float().mean(dim=(0, 1)),
                            "logJ": info["log_evidence"][:, lo:].float().mean(dim=(0, 1)),
                            "lag50": lag50, "nonrec": nonrec}
                    for k, v in vals.items():
                        acc[l][k] = acc[l].get(k, 0) + v.cpu() * ids.shape[0] / len(blocks)
                    if b == 0 and opt["--maps"]:
                        maps[l] = info["attn_mat"][0, :256, :256].float().cpu()
                del infos
        kind = type(layers[0]).__name__.replace("MultiheadIsotropic", "")
        lines.append(f"=== {name} ({kind}, epoch {epoch}, {run_dir})")
        for l, m in enumerate(layers):
            p = m.sde_params()
            tau = torch.exp(m.log_tau).cpu() if m.log_tau is not None else torch.ones_like(p["mu"]).cpu()
            rows = {"horizon": 1 / p["mu"].cpu(), "tau": tau, **acc[l]}
            lines.append(f"  block {l}")
            for k, v in rows.items():
                fmt = "{:8.0f}" if k in ("horizon", "lag50") else "{:8.2f}" if k in ("logJ", "tau") else "{:8.3f}"
                lines.append(f"    {k:<8}" + "".join(fmt.format(x) for x in v.detach().float().tolist()))
        print("\n".join(lines[-(1 + 8 * len(layers)):]), flush=True)
        if opt["--maps"]:
            save_maps(maps, layers, os.path.join(opt["--maps"], name))
        del model
        torch.cuda.empty_cache()
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def save_maps(maps, layers, prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    for l, A in maps.items():
        H = A.shape[-1]
        fig, axes = plt.subplots(1, H, figsize=(2.6 * H, 2.8))
        mu = layers[l].sde_params()["mu"].detach().cpu()
        for h in range(H):
            axes[h].imshow(A[..., h].numpy(), cmap="viridis", norm=PowerNorm(0.3, vmin=0))
            axes[h].set_title(f"h{h}  1/mu={1 / mu[h]:.0f}", fontsize=8)
            axes[h].axis("off")
        fig.tight_layout()
        fig.savefig(f"{prefix}_block{l}.png", dpi=110)
        plt.close(fig)


if __name__ == "__main__":
    main()

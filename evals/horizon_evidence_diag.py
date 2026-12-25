"""Why a horizon cap of L extrapolates worse than 1.5 L in DKA-C (D3.pa.sm.h1 vs D3.pa.sm, 2026-12-25): per layer and
head, over PG-19 test spans within books, per query-position bin,
    logS   the log evidence log S_i the head pools from the context (Eq. evidence; grows with the keys in its horizon)
    step   S_eff_i / (gamma^-2 + S_eff_i), the head's gain (1 - the null slot's share)
    far    the attention mass on keys at lags beyond the training length L (never seen as a whole in training)
with each head's horizon 1 / mu_h. The hypothesis: under the cap L, slow heads compensate (larger evidence per key) and
at long lengths pool more evidence from beyond L than training ever showed them, unlike under the cap 1.5 L.
CPU by default (explicit layers), so it runs next to training.

usage: python evals/horizon_evidence_diag.py <out.txt> <name=run_dir> [...] [--spans 4] [--span 8192] [--device cpu]
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT, _os.path.join(_ROOT, "evals")]   # run from the repo root
import argparse
import time
import types

import torch

from eval_long import book_spans
from null_share_diag import load, token_nll
from dka.dkac_attention import MultiheadIsotropicDKAC
from dka.training.lm_data import load_tokenizer, pg19_tokens

BINS = (0, 512, 2048, 8192)


def instrument(model, rec, L):
    """Wrap each DKA-C layer's _rows to collect per-row, per-head logS, step and far ([nq, H] each) in rec[layer]."""
    for li, block in enumerate(model.backbone.blocks):
        layer, orig = block.attn, block.attn._rows
        if not isinstance(layer, MultiheadIsotropicDKAC):
            continue

        def rows(self, p, t, Q, K, V, V_rot, cos, sin, i0, i1, *a, _orig=orig, _li=li, **k):
            r = _orig(p, t, Q, K, V, V_rot, cos, sin, i0, i1, *a, **k)
            A_hat, S, S_eff, m, denom = r[1], r[3], r[4], r[5], r[6]
            M = A_hat.shape[2]
            lag = torch.arange(i0, i1, device=A_hat.device)[:, None] - torch.arange(M, device=A_hat.device)[None, :]
            far = (A_hat[0] * (lag > L)[..., None]).sum(1) / denom[0]           # [nq, H]
            for name, x in (("logS", (torch.log(S) + m)[0]), ("step", (S_eff / denom)[0]), ("far", far)):
                rec[_li].setdefault(name, []).append(x.float())
            return r

        layer._rows = types.MethodType(rows, layer)
        layer.query_chunk = 256


def binned(x):
    """Mean over the positions of each bin (x [N, H]) -> [bins, H]."""
    return torch.stack([x[a:min(b, x.shape[0])].mean(0) for a, b in zip(BINS[:-1], BINS[1:])])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("runs", nargs="+", help="name=run_dir")
    p.add_argument("--spans", type=int, default=4)
    p.add_argument("--span", type=int, default=8192)
    p.add_argument("--device", default="cpu")
    p.add_argument("--data-dir", default="datasets")
    p.add_argument("--L", type=int, default=512, help="the training length")
    cli = p.parse_args()
    torch.set_num_threads(max(1, (_os.cpu_count() or 2) - 2))
    device = torch.device(cli.device)
    tok = load_tokenizer()
    spans = book_spans(pg19_tokens("test", tok, cli.data_dir), tok.eos_token_id, cli.span, cli.spans)
    bins = "  ".join(f"{a}-{b}" for a, b in zip(BINS[:-1], BINS[1:]))
    lines = [f"# {len(spans)} PG-19 test spans of {cli.span} tokens within books; per head: horizon 1/mu, then each stat "
             f"per query-position bin ({bins})"]
    for spec in cli.runs:
        name, run_dir = spec.split("=", 1)
        model = load(run_dir, device)
        L = cli.L
        rec = {li: {} for li in range(len(model.backbone.blocks))}
        instrument(model, rec, L)
        nll, t0 = [], time.time()
        stats = {li: {} for li in rec}
        for row in spans:
            for li in rec:
                rec[li].clear()
            nll.append(token_nll(model, row[None].to(device)))
            for li, d in rec.items():
                for k, v in d.items():
                    stats[li].setdefault(k, []).append(torch.cat(v))            # [N, H]
            print(f"{name}: span {len(nll)}/{len(spans)} ({time.time() - t0:.0f}s)", flush=True)
        n = torch.stack(nll).mean(0)
        lines.append(f"\n{name}  ({run_dir}; far = mass at lags > {L})")
        lines.append("  nll  " + "  ".join(f"{n[a:min(b, n.shape[0])].mean():.3f}" for a, b in zip(BINS[:-1], BINS[1:])))
        for li in stats:
            if not stats[li]:
                continue
            mu = model.backbone.blocks[li].attn.sde_params()["mu"].detach().cpu()
            b = {k: binned(torch.stack(v).mean(0)).cpu() for k, v in stats[li].items()}            # [bins, H]
            lines.append(f"  layer {li}")
            for h in range(mu.shape[0]):
                cells = "   ".join(f"{k} " + "/".join(f"{x:.3f}" for x in b[k][:, h]) for k in ("logS", "step", "far"))
                lines.append(f"    h{h} horizon {1 / mu[h].item():7.1f}   {cells}")
        print("\n".join(lines), flush=True)
        with open(cli.out, "w") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

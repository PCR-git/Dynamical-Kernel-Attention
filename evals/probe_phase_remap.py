"""
Phase-remapped control of the far-context probe (Dynamical_Kernel_Attention.tex, app:phase_results): do a head's far
keys hurt through their unseen phase combinations, or through their number?

At test length N (default 4096) with cut T (default 512, the training length), each spec keeps the far keys (lag
>= T) of some head indices and drops them in every other head (as probe_heads.py --keep), in one of two ways:
    true      the far keys keep their phases (lag Delta)
    remapped  each far key is rotated by s more positions, s a multiple of T / 2, so that its pair has the phase
              pattern of a lag Delta - s in [3T/8, 15T/16) (seen in training): the same keys, contents and number,
              only the phases changed. Exact for heads without decay or forcing (mu = 0, sigma^2 = 0), whose
              weights depend on the lag only through the phases; the models of app:phase_results.
Queries are processed in blocks of 32; within a block, every key with a lag >= T for some query of the block is
remapped (pairs at lags T - 31 .. T - 1 are then also moved, to other seen lags).

Reported: perplexity over positions >= T, and dNLL against dropping every far key (milli-nats per token,
+- standard error over blocks).

usage: python evals/probe_phase_remap.py <out.txt> <name=run_dir> [...] [--blocks 32] [--length 4096] [--cut 512]
       [--specs none 5-7:true 5-7:remapped ...]   (heads: ranges joined by commas; "all" = 0..H-1)
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT, _os.path.join(_ROOT, "evals")]
import math
import sys
import torch
import eval_eviction as ev
from dka.dkac_attention import MultiheadIsotropicDKAC
from dka.kernels import rotate
from dka.training.lm_data import load_tokenizer
from dka.training.presets import build_language_model, checkpoint_args
from eval_extrapolation import test_blocks

BLOCK = 32
STATE = {"on": False}
_orig_rows = MultiheadIsotropicDKAC._rows


def _rows(self, p, t, Q, K, V, V_rot, cos, sin, i0, i1, causal, d_eta=None, log_gain=None, null_q=None):
    if not STATE["on"]:
        return _orig_rows(self, p, t, Q, K, V, V_rot, cos, sin, i0, i1, causal, d_eta, log_gain, null_q)
    T, H, N = STATE["T"], K.shape[2], K.shape[1]
    dev = K.device
    i = torch.arange(i0, i1, device=dev)[:, None]
    j = torch.arange(N, device=dev)[None, :]
    lag = i - j                                                            # [nq, N]
    keep, remap = STATE["keep"], STATE["remap"]                            # [H] bool each
    drop = (lag >= T)[None, :, :, None] & ~keep.view(1, 1, 1, H)           # far pairs of the dropped heads
    bias = torch.zeros(1, i1 - i0, N, H, device=dev, dtype=Q.dtype).masked_fill(drop, float("-inf"))
    if log_gain is not None:
        bias = bias + log_gain
    if remap.any():
        far = (i1 - 1 - j[0]) >= T                                          # some query of the block sees it at >= T
        half = T // 2
        s = torch.where(far, half * torch.div(i0 - j[0] - 3 * T // 8, half, rounding_mode="floor"), 0)
        theta = (p["omega"][None] * s.to(p["omega"].dtype)[:, None, None]
                 * (keep & remap).to(p["omega"].dtype)[None, :, None])     # [N, H, D]
        c_s, s_s = torch.cos(theta)[None].to(K.dtype), torch.sin(theta)[None].to(K.dtype)
        K = rotate(K, c_s, -s_s)                                            # the key now sits at t_j + s
        if self.config.rotate_values:
            V_rot = rotate(V_rot, c_s, -s_s)
    return _orig_rows(self, p, t, Q, K, V, V_rot, cos, sin, i0, i1, causal, d_eta, bias, null_q)


MultiheadIsotropicDKAC._rows = _rows


def parse(spec, H):
    if spec == "none":
        return set(), False
    heads, _, mode = spec.partition(":")
    out = set()
    for part in (range(H) if heads == "all" else heads.split(",")):
        if isinstance(part, int):
            out.add(part)
            continue
        lo, _, hi = part.partition("-")
        out |= set(range(int(lo), int(hi or lo) + 1))
    if mode not in ("true", "remapped"):
        raise ValueError(f"spec {spec!r}: mode must be 'true' or 'remapped'")
    return out, mode == "remapped"


def main():
    argv = sys.argv[1:]
    opt = {"--blocks": 32, "--length": 4096, "--cut": 512}
    specs = ["none", "5-7:true", "5-7:remapped"]
    if "--specs" in argv:
        j = argv.index("--specs")
        k = j + 1
        while k < len(argv) and not argv[k].startswith("--") and "=" not in argv[k]:
            k += 1
        specs = argv[j + 1:k]
        del argv[j:k]
    for k in list(opt):
        if k in argv:
            j = argv.index(k)
            opt[k] = int(argv[j + 1])
            del argv[j:j + 2]
    out_path, runs = argv[0], [a.split("=", 1) for a in argv[1:]]
    N, T, dev = opt["--length"], opt["--cut"], torch.device("cuda")
    blocks = test_blocks("wikitext103", load_tokenizer(), N, "datasets", 4)[:opt["--blocks"]]
    lines = [f"Phase-remapped far-context probe at L = {N}, cut {T}, {len(blocks)} WikiText-103 test blocks: "
             f"perplexity over positions >= {T}; dNLL vs dropping every far key (milli-nats/token, +- s.e. over blocks)"]
    print(lines[0], flush=True)
    for name, run_dir in runs:
        ckpt = torch.load(ev.latest(run_dir), map_location="cpu", weights_only=False)
        args = checkpoint_args(ckpt)
        args.device = dev
        model = build_language_model(args).to(dev)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        attn = [m for m in model.modules() if isinstance(m, MultiheadIsotropicDKAC)]
        H = attn[0].config.n_heads
        with torch.no_grad():
            p = attn[0].sde_params()
            if (p["mu"] != 0).any() or (p["sigma_sq"] != 0).any():
                print(f"warning: {name} has decay or forcing; the remap then changes E and Sigma too", flush=True)
        for m in attn:
            m.query_chunk = BLOCK
        ev.CUT.update(policy=None)
        STATE.update(on=False, T=T)
        full, _ = ev.run(model, blocks, dev)
        lines += ["", f"{name}: {ev.latest(run_dir)}",
                  f"full context (true phases): ppl {math.exp(full[:, T - 1:].mean()):.2f}"]
        print("\n".join(lines[-2:]), flush=True)
        ref = None
        for spec in specs:
            heads, remapped = parse(spec, H)
            keep = torch.tensor([h in heads for h in range(H)], device=dev)
            STATE.update(on=True, keep=keep, remap=torch.full((H,), remapped, device=dev))
            with torch.no_grad():
                nll, _ = ev.run(model, blocks, dev)
            if ref is None:
                ref = nll if spec == "none" else None
            ppl = math.exp(float(nll[:, T - 1:].mean()))
            stat = ""
            if ref is not None:
                d = (nll - ref)[:, T - 1:].mean(1) * 1000
                stat = f"  (dNLL vs none {float(d.mean()):+.1f} +- {float(d.std() / math.sqrt(len(d))):.1f})"
            lines.append(f"far keys kept in {spec}: ppl {ppl:.2f}{stat}")
            print(lines[-1], flush=True)
        STATE["on"] = False
        del model
        torch.cuda.empty_cache()
        with open(out_path, "w") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

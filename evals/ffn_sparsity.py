"""FFN sparsity and work per layer: does a model leave its feedforward networks less to do?

For each block, over the first --blocks test blocks: the fraction of ReLU units that are exactly zero, the Hoyer
sparsity of the hidden activations per token ((sqrt(n) - |h|_1 / |h|_2) / (sqrt(n) - 1): 0 dense, 1 one-hot), the
mean number of active units per token, and the size of the FFN's and attention's residual updates relative to the
residual stream entering the block (|update| / |x| per token, then averaged). Written for the 19.4M WikiText-103
models (ReLU FFN); runs on the CPU by default so it can run next to training.

usage: python evals/ffn_sparsity.py <run_dir> [...] [--dataset wikitext103] [--blocks 64] [--device cpu]
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT, _os.path.join(_ROOT, "evals")]   # run from the repo root: python evals/ffn_sparsity.py
import argparse
import os

import torch

from eval_extrapolation import latest_checkpoint, test_blocks
from dka.training.lm_data import load_tokenizer
from dka.training.presets import build_language_model, checkpoint_args


def load(run_dir, device):
    ckpt = torch.load(latest_checkpoint(run_dir), map_location="cpu", weights_only=False)
    args = checkpoint_args(ckpt)
    args.device = device
    args.dka_kernel = "explicit"                      # the CPU has no fused kernels
    model = build_language_model(args)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval(), args


@torch.no_grad()
def measure(model, blocks, device):
    stats = {}                                        # layer -> running sums

    def hooks(i, block):
        s = stats.setdefault(i, dict(zero=0.0, hoyer=0.0, active=0.0, ffn_rel=0.0, attn_rel=0.0, tokens=0))
        ctx = {}

        def block_in(_, inp):
            ctx["x"] = inp[0]

        def attn_out(_, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            s["attn_rel"] += (o.norm(dim=-1) / ctx["x"].norm(dim=-1)).sum().item()

        def relu_out(_, inp, h):
            n = h.shape[-1]
            l1, l2 = h.abs().sum(-1), h.norm(dim=-1).clamp_min(1e-12)
            s["zero"] += (h == 0).float().mean(-1).sum().item()
            s["active"] += (h > 0).float().sum(-1).sum().item()
            s["hoyer"] += ((n ** 0.5 - l1 / l2) / (n ** 0.5 - 1)).sum().item()
            s["tokens"] += h.shape[0] * h.shape[1]

        def ffn_out(_, inp, out):
            s["ffn_rel"] += (out.norm(dim=-1) / ctx["x"].norm(dim=-1)).sum().item()

        return [block.register_forward_pre_hook(block_in), block.attn.register_forward_hook(attn_out),
                block.ffn[1].register_forward_hook(relu_out), block.ffn.register_forward_hook(ffn_out)]

    handles = [h for i, b in enumerate(model.backbone.blocks) for h in hooks(i, b)]
    for row in blocks:
        model(row[None].to(device), causal=True)
    for h in handles:
        h.remove()
    return {i: {k: v / s["tokens"] for k, v in s.items() if k != "tokens"} for i, s in stats.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--dataset", default="wikitext103")
    p.add_argument("--blocks", type=int, default=64)
    p.add_argument("--device", default="cpu")
    p.add_argument("--data-dir", default="datasets")
    cli = p.parse_args()
    device = torch.device(cli.device)
    torch.manual_seed(0)
    blocks = None
    for run_dir in cli.run_dirs:
        model, args = load(run_dir, device)
        if blocks is None:
            tok = load_tokenizer()
            blocks = test_blocks(cli.dataset, tok, args.seq_len, cli.data_dir, 4)[:cli.blocks]
        res = measure(model, blocks, device)
        name = os.path.basename(run_dir.rstrip("/\\"))
        lines = [f"{name}  ({len(blocks)} test blocks of {blocks.shape[1]})",
                 "layer  zero%   active  hoyer  |ffn|/|x|  |attn|/|x|"]
        for i, r in res.items():
            lines.append(f"{i:5d}  {100 * r['zero']:5.1f}  {r['active']:7.1f}  {r['hoyer']:.3f}  {r['ffn_rel']:9.3f}"
                         f"  {r['attn_rel']:10.3f}")
        m = lambda k: sum(r[k] for r in res.values()) / len(res)
        lines.append(f" mean  {100 * m('zero'):5.1f}  {m('active'):7.1f}  {m('hoyer'):.3f}  {m('ffn_rel'):9.3f}"
                     f"  {m('attn_rel'):10.3f}")
        print("\n".join(lines) + "\n")
        with open(os.path.join(run_dir, "ffn_sparsity.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

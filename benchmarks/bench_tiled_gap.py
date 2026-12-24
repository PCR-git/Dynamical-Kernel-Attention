"""
Where tiled DKA's remaining time against DKA-C goes, at the 124M models' head shape (12 heads of 64 channels) and
32,768 tokens per batch, bf16:

1. The 124M attention layers of DKA-C, per-token DKA and tiled DKA (bench_124m's dkac_pa, dka_pa, dka_pa_tile<B>),
   forward + backward under the profiler: the GPU time of every kernel, the attention kernels' total and the rest
   (projections, the relevance and noise maps, elementwise work outside the kernels).
2. Tiled DKA's kernels alone: forward, rows pass and keys pass, and the same without the exact tiles (ablate 1),
   without the per-(row, tile) stores (ablate 2) and without both (ablate 3). Switched-off parts give wrong values:
   the times bound what each part costs.

    python benchmarks/bench_tiled_gap.py [--lengths 1024 8192] [--tile 32]
"""
import argparse
import os
import sys
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dka.fused_tiled_dka as ft  # noqa: E402
from bench_dka_breakdown import timed  # noqa: E402


class _NoOp:
    def __getitem__(self, grid):
        return lambda *a, **kw: None


def layer_profile(name, B, N, reps=5):
    """{kernel name: ms per step} of one 124M attention layer's forward + backward (the median step's share)."""
    from bench_124m import MODELS
    from dka.training.presets import make_args, build_backbone
    preset, over = MODELS[name]
    args = make_args(preset, device="cuda", batch_size=B, seq_len=N, num_blocks=1, **over)
    attn = build_backbone(args).cuda().blocks[0].attn
    x = torch.randn(B, N, args.d_e, device="cuda", requires_grad=True)

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o, _ = attn(x)
        o.float().pow(2).sum().backward()

    total = timed(step, 10)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            step()
        torch.cuda.synchronize()
    per = defaultdict(float)
    for ev in prof.key_averages():
        if ev.device_type == torch.autograd.DeviceType.CUDA or getattr(ev, "self_device_time_total", 0) > 0:
            per[ev.key] += getattr(ev, "self_device_time_total", getattr(ev, "self_cuda_time_total", 0)) / 1e3 / reps
    del attn, x
    torch.cuda.empty_cache()
    return total, dict(per)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lengths", type=int, nargs="+", default=[1024, 8192])
    p.add_argument("--tokens", type=int, default=32768)
    p.add_argument("--tile", type=int, default=32)
    p.add_argument("--top", type=int, default=8)
    cli = p.parse_args()
    H, P, dev = 12, 64, "cuda"
    print(torch.cuda.get_device_name(), flush=True)
    for N in cli.lengths:
        B = max(1, cli.tokens // N)
        print(f"\n== N = {N}, batch {B} x {H} heads x {P} channels (bf16)", flush=True)
        for name in ("dkac_pa", "dka_pa", f"dka_pa_tile{cli.tile}"):
            total, per = layer_profile(name, B, N)
            kern = sum(v for k, v in per.items() if k.startswith("_") or "dka" in k.lower() or "rel" in k.lower())
            print(f"  layer {name}: fwd+bwd {total:.1f} ms (timed); profiled GPU time {sum(per.values()):.1f} ms, "
                  f"of which Triton attention kernels {kern:.1f} ms, the rest {sum(per.values()) - kern:.1f} ms")
            for k, v in sorted(per.items(), key=lambda kv: -kv[1])[:cli.top]:
                print(f"      {v:7.2f} ms  {k[:90]}")
            sys.stdout.flush()

        g = torch.Generator(device=dev).manual_seed(0)
        mu = 1 / torch.tensor([768, 768, 316, 100, 32, 10, 3, 1, 768, 316, 100, 32], device=dev)
        v_inf, beta, c = torch.full((H,), 0.5, device=dev), torch.ones(H, device=dev), torch.full((H,), 1 / P, device=dev)
        q, k, v = (torch.randn(B, H, N, P, device=dev, generator=g).mul(0.3).bfloat16() for _ in range(3))
        t = torch.arange(N, device=dev, dtype=torch.float32)[None]
        q_sq, k_sq = q.float().pow(2).sum(-1), k.float().pow(2).sum(-1)
        eta = torch.ones(1, H, N, device=dev)
        rel = (eta, torch.log(eta), torch.zeros(1, H, N, device=dev))
        split = (torch.full((H,), 0.5, device=dev), torch.ones(1, H, N, device=dev), torch.zeros(H, device=dev))
        dacc = torch.randn(B, H, N, P, device=dev, generator=g)
        dls, du = torch.zeros(B, H, N, device=dev), torch.zeros(B, H, N, device=dev)
        print(f"  tiled DKA's kernels alone (tile {cli.tile}):")
        for ablate, what in ((0, "full"), (1, "no exact tiles"), (2, "no per-(row, tile) stores"), (3, "neither")):
            a, l, ck, u = ft.tiled_dka_forward(q, k, v, t, q_sq, k_sq, mu, v_inf, beta, c, rel, split, cli.tile,
                                               ablate=ablate)
            f_ms = timed(lambda: ft.tiled_dka_forward(q, k, v, t, q_sq, k_sq, mu, v_inf, beta, c, rel, split,
                                                      cli.tile, ablate=ablate))
            bwd = lambda: ft.tiled_dka_backward(q, k, v, t, q_sq, k_sq, mu, v_inf, beta, c, rel, split, cli.tile, a,
                                                ck, u, dacc, dls, du, ablate=ablate)
            bwd()
            b_ms = timed(bwd)
            real = ft._tiled_bwd_keys_kernel
            ft._tiled_bwd_keys_kernel = _NoOp()
            try:
                r_ms = timed(bwd)
            finally:
                ft._tiled_bwd_keys_kernel = real
            print(f"    {what:<28} fwd {f_ms:6.1f}  rows {r_ms:6.1f}  keys {b_ms - r_ms:6.1f}  total "
                  f"{f_ms + b_ms:6.1f} ms", flush=True)


if __name__ == "__main__":
    main()

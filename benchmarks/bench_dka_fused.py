"""
Forward (and, with --backward, forward + backward) time of the fused DKA kernel (dka/fused_dka.py, lean, causal)
against the lean DKA-C kernel (dka/fused.py) and softmax attention (scaled_dot_product_attention), at the 124M models' head shape (12 heads of 64 channels) and a
fixed number of tokens per batch, bf16 inputs. Each kernel is tuned on first use; the time is the median of 20 runs.

usage: python benchmarks/bench_dka_fused.py [--lengths 1024 2048 4096 8192] [--tokens 32768] [--backward]
"""
import os
import sys
import argparse

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dka.fused import fused_forward, FusedLean         # noqa: E402
from dka.fused_dka import dka_fused_forward, dka_fused_backward, _TUNED   # noqa: E402


def timed(fn, reps=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        st.record(); fn(); en.record(); torch.cuda.synchronize()
        ts.append(st.elapsed_time(en))
    return sorted(ts)[reps // 2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lengths", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    p.add_argument("--tokens", type=int, default=32768)
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--backward", action="store_true", help="also time forward + backward (dq, dk, dv, constants)")
    cli = p.parse_args()
    H, P = cli.heads, cli.width
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(0)
    mu = torch.logspace(-3.5, 0, H, device=dev)
    v_inf = torch.full((H,), 0.5, device=dev)
    eta_sq = torch.ones(H, device=dev)
    kappa = torch.full((H,), 0.05, device=dev)
    print(f"{'N':>6} {'B':>4}  {'softmax ms':>10} {'DKA-C ms':>9} {'DKA ms':>8}  {'DKA/DKA-C':>9} {'DKA/softmax':>11}  "
          f"DKA config", flush=True)
    for N in cli.lengths:
        B = max(1, cli.tokens // N)
        q, k, v = (torch.randn(B, H, N, P, device=dev, generator=g).mul(0.3).bfloat16() for _ in range(3))
        t = torch.arange(N, device=dev, dtype=torch.float32)[None]
        q_sq, k_sq = q.float().pow(2).sum(-1), k.float().pow(2).sum(-1)
        sm = timed(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True))
        consts = (mu, torch.zeros_like(mu), eta_sq, 1 / (4 * P + 2) * torch.ones_like(mu), torch.ones_like(mu))
        dkac = timed(lambda: fused_forward(q, k, v, t, q_sq, k_sq, consts, False, True, flat=True))
        dka = timed(lambda: dka_fused_forward(q, k, v, t, q_sq, k_sq, mu, v_inf, torch.log(eta_sq), kappa))
        cfg = [c for key, c in _TUNED.items() if key[0] == N]
        print(f"{N:>6} {B:>4}  {sm:>10.2f} {dkac:>9.2f} {dka:>8.2f}  {dka / dkac:>9.2f} {dka / sm:>11.2f}  "
              f"{cfg[-1] if cfg else ''}", flush=True)
        if cli.backward:
            do = torch.randn(B, H, N, P, device=dev, generator=g).bfloat16()
            qg, kg_, vg = (x.clone().requires_grad_() for x in (q, k, v))

            def dkac_step():
                o, _, _ = FusedLean.apply(qg, kg_, vg, t, mu, kappa, True)
                o.backward(do)

            def sm_step():
                F.scaled_dot_product_attention(qg, kg_, vg, is_causal=True).backward(do)

            def dka_step():
                acc, ls, ck = dka_fused_forward(q, k, v, t, q_sq, k_sq, mu, v_inf, torch.log(eta_sq), kappa,
                                                checkpoints=True)
                bn = [c for key, c in _TUNED.items() if key[0] == N and key[-2] is True][-1][1]   # (checkpoints)
                dka_fused_backward(q, k, v, t, q_sq, k_sq, mu, v_inf, torch.log(eta_sq), kappa, acc, ck,
                                   do.float(), torch.zeros_like(ls), bn, need_mu=False)   # (mu fixed, as in DKA-C's)

            smb, dkacb, dkab = timed(sm_step, 10), timed(dkac_step, 10), timed(dka_step, 10)
            print(f"{'':>6} fwd+bwd: softmax {smb:.2f} ms, DKA-C {dkacb:.2f}, DKA {dkab:.2f}; DKA/DKA-C "
                  f"{dkab / dkacb:.2f}, DKA/softmax {dkab / smb:.2f}", flush=True)


if __name__ == "__main__":
    main()

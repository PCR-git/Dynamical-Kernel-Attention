"""
Where the fused DKA kernel's time goes (the reference model's rare relevance with the lag-dependent variance), at the
124M models' head shape (12 heads of 64 channels) and 32,768 tokens per batch, bf16 inputs: the forward pass (with the
checkpoints, as in training) in full and with parts switched off (ablate: 1 the variance scan, 2 also the cumulative
sum), and the backward pass in full and with parts switched off (ablate bits: 1 the recomputed variance scan, 2 the
adjoint's reverse scan, 4 the atomic additions), against softmax attention (scaled_dot_product_attention). Switched-off
parts give wrong values: the times bound what removing or speeding up each part could save. Each variant is tuned on
first use; the time is the median of 20 runs. Pause any training on the GPU first.

    python benchmarks/bench_dka_breakdown.py [--lengths 1024 8192]
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dka.fused_dka import dka_fused_forward, dka_fused_backward  # noqa: E402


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
    p.add_argument("--lengths", type=int, nargs="+", default=[1024, 8192])
    p.add_argument("--tokens", type=int, default=32768)
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--width", type=int, default=64)
    cli = p.parse_args()
    H, P, dev = cli.heads, cli.width, "cuda"
    g = torch.Generator(device=dev).manual_seed(0)
    mu = 1 / torch.tensor([768, 768, 316, 100, 32, 10, 3, 1, 768, 316, 100, 32][:H], device=dev, dtype=torch.float32)
    v_inf = torch.full((H,), 0.5, device=dev)
    beta = torch.ones(H, device=dev)                       # rel mode: log_eta_sq holds beta, kappa holds c
    c = torch.full((H,), 1.0 / P, device=dev)
    for N in cli.lengths:
        B = max(1, cli.tokens // N)
        q, k, v = (torch.randn(B, H, N, P, device=dev, generator=g).mul(0.3).bfloat16() for _ in range(3))
        t = torch.arange(N, device=dev, dtype=torch.float32)[None]
        q_sq, k_sq = q.float().pow(2).sum(-1), k.float().pow(2).sum(-1)
        eta = torch.ones(1, H, N, device=dev)              # eta_j^2
        rel = (eta, torch.log(eta), torch.zeros(1, H, N, device=dev))   # (eta_j^2, lb_j = log eta_j^2 - b_j, zeta_i)
        do = torch.randn(B, H, N, P, device=dev, generator=g)
        qg, kg, vg = (x.clone().requires_grad_() for x in (q, k, v))

        def sm_fwd():
            F.scaled_dot_product_attention(q, k, v, is_causal=True)

        def sm_step():
            F.scaled_dot_product_attention(qg, kg, vg, is_causal=True).backward(do.bfloat16())

        def fwd(ablate):
            return lambda: dka_fused_forward(q, k, v, t, q_sq, k_sq, mu, v_inf, beta, c, checkpoints=True,
                                             ablate=ablate, rel=rel)

        acc, ls, ck, bn = dka_fused_forward(q, k, v, t, q_sq, k_sq, mu, v_inf, beta, c, checkpoints=True, rel=rel)
        dls = torch.zeros_like(ls)

        def bwd(ablate):
            return lambda: dka_fused_backward(q, k, v, t, q_sq, k_sq, mu, v_inf, beta, c, acc, ck, do, dls, bn,
                                              need_mu=False, ablate=ablate, rel=rel)

        r = {"softmax fwd": timed(sm_fwd), "softmax fwd+bwd": timed(sm_step, 10)}
        r.update({f"DKA fwd ablate={a}": timed(fwd(a)) for a in (0, 1, 2)})
        r.update({f"DKA bwd ablate={a}": timed(bwd(a)) for a in (0, 1, 2, 4, 7)})
        f0, b0 = r["DKA fwd ablate=0"], r["DKA bwd ablate=0"]
        print(f"\n== N = {N}, batch {B} x {H} heads x {P} channels (bf16)", flush=True)
        print(f"softmax: fwd {r['softmax fwd']:.2f} ms, fwd+bwd {r['softmax fwd+bwd']:.2f} ms")
        print(f"DKA: fwd {f0:.2f} ms, bwd {b0:.2f} ms, fwd+bwd {f0 + b0:.2f} ms "
              f"({(f0 + b0) / r['softmax fwd+bwd']:.2f}x softmax)")
        print(f"  forward without the variance scan: {r['DKA fwd ablate=1']:.2f} ms "
              f"(scan {f0 - r['DKA fwd ablate=1']:.2f} ms = {(f0 - r['DKA fwd ablate=1']) / f0:.0%} of the forward)")
        print(f"  forward without scan and cumulative sum: {r['DKA fwd ablate=2']:.2f} ms")
        for a, name in ((1, "recomputed variance scan"), (2, "adjoint reverse scan"), (4, "atomic additions"),
                        (7, "all three")):
            x = r[f"DKA bwd ablate={a}"]
            print(f"  backward without the {name}: {x:.2f} ms (saves {b0 - x:.2f} ms = {(b0 - x) / b0:.0%} of the "
                  f"backward, {(b0 - x) / (f0 + b0):.0%} of fwd+bwd)")
        sys.stdout.flush()


if __name__ == "__main__":
    main()

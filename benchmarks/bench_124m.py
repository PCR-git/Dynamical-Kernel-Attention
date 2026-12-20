"""
Training-step cost of the 124M models (the paper's Cost paragraph): a compiled training step (forward, backward,
AdamW) of the full model at 1024, 4096 and 8192 tokens with 8192 tokens per micro-batch, bf16 autocast, and the peak
memory, for RoPE (PyTorch's fused attention: cuDNN / flash), RoPE + ALiBi (FlexAttention), stick-breaking (the
official Triton kernel of Tan et al., github.com/shawntan/stickbreaking-attention, imported from its clone; see
dka/model/baselines/attention.py SB_REPO), DKA-C and DKA, each in the lean form (flat precision,
exponential weight) and in the reference form (the rare relevance with the background and the lag-dependent variance,
learned value-rotation rate), all on their fused kernels. The size is the 124M presets' (12 layers x 768, 12 heads of
64 channels, no lift, RMSNorm and SwiGLU). Each configuration runs in its own process; the time is the median of 8
steps after 4 warm-up steps. Pause any training on the GPU first.

    python benchmarks/bench_124m.py --out benchmarks/bench_124m_rtx5080.json
"""
import argparse
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REF = dict(dka_flat_precision=False, dka_lean_params=False, dka_weight="rare_relevance",
            dka_learn_value_rotation=True)
MODELS = {                                                   # name: (preset, overrides)
    "rope": ("B1.pp1024.nl", {}),
    "rope_alibi": ("B2.rope.pp1024.nl", {}),                # RoPE + ALiBi on FlexAttention
    "sb": ("B1.pp1024.nl", dict(use_rope=False, use_stick_breaking=True)),   # stick-breaking, official Triton kernel
    "dkac_lean": ("D3.b1.pp1024.nl", {}),
    "dkac_ref": ("D3.b1.pp1024.nl", _REF),
    "dka_lean": ("D3.b1.pp1024.nl", dict(attention_type="dka", dka_lean_params=False)),
    "dka_ref": ("D3.b1.pp1024.nl", dict(_REF, attention_type="dka")),
}
LENGTHS = (1024, 4096, 8192)
TOKENS = 8192


def child(spec):
    """One measurement (run in a subprocess); prints RESULT <json>."""
    import warnings
    import torch
    warnings.filterwarnings("ignore")
    sys.path.insert(0, REPO)
    from dka.training.presets import make_args, build_language_model
    dev = torch.device("cuda")
    preset, overrides = MODELS[spec["model"]]
    B, N = spec["batch"], spec["N"]
    torch.manual_seed(0)
    try:
        args = make_args(preset, device=dev, batch_size=B, seq_len=N, **overrides)
        model = build_language_model(args).to(dev)
        spec["params"] = sum(p.numel() for p in model.parameters())
        model.backbone.compile()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-6)
        ids = torch.randint(0, args.vocab_size, (B, N), device=dev)

        def step():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = model.loss(ids, ids, causal=True)
            loss.backward()
            opt.step()
            opt.zero_grad()

        for _ in range(4):
            step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        ts = []
        for _ in range(8):
            torch.cuda.synchronize()
            t0 = time.time()
            step()
            torch.cuda.synchronize()
            ts.append(time.time() - t0)
        ms, gb = 1000 * sorted(ts)[len(ts) // 2], torch.cuda.max_memory_allocated() / 2**30
        print("RESULT " + json.dumps(dict(spec, ms=ms, peak_gb=gb)), flush=True)
    except torch.OutOfMemoryError:
        print("RESULT " + json.dumps(dict(spec, error="out of memory")), flush=True)


def run(spec, timeout):
    try:
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", json.dumps(spec)],
                           capture_output=True, text=True, timeout=timeout, cwd=REPO)
    except subprocess.TimeoutExpired:
        return dict(spec, error="timeout")
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    tail = (p.stderr or p.stdout).strip().splitlines()[-3:]
    return dict(spec, error="crashed: " + " | ".join(tail)[:300])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=False)
    p.add_argument("--models", nargs="+", choices=sorted(MODELS), default=list(MODELS))
    p.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS))
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--child", default=None, help=argparse.SUPPRESS)
    cli = p.parse_args()
    if cli.child:
        return child(json.loads(cli.child))
    if not cli.out:
        p.error("--out is required")
    import torch
    res = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, tokens_per_step=TOKENS, rows=[])
    print(f"{res['gpu']}, torch {res['torch']}, {TOKENS} tokens per micro-batch", flush=True)
    for N in cli.lengths:
        for m in cli.models:
            r = run(dict(model=m, N=N, batch=max(1, TOKENS // N)), cli.timeout)
            res["rows"].append(r)
            print(f"  N={N:5d} {m:10s} " + (f"{r['ms']:8.1f} ms  {r['peak_gb']:6.2f} GB  ({r['params'] / 1e6:.2f}M)"
                                            if "ms" in r else r["error"]), flush=True)
            with open(cli.out, "w") as f:
                json.dump(res, f, indent=1)
    print("\nrelative to RoPE (step time, peak memory):")
    for N in cli.lengths:
        rope = next((r for r in res["rows"] if r["model"] == "rope" and r["N"] == N and "ms" in r), None)
        for r in res["rows"]:
            if r["N"] == N and "ms" in r and rope and r["model"] != "rope":
                print(f"  N={N:5d} {r['model']:10s} {r['ms'] / rope['ms']:.2f}x  {r['peak_gb'] / rope['peak_gb']:.2f}x")
    print(f"wrote {cli.out}")


if __name__ == "__main__":
    main()

"""
Training-step cost of the 124M models (the paper's Cost paragraph): a compiled training step (forward, backward,
AdamW) of the full model at 1024, 4096 and 8192 tokens with 8192 tokens per micro-batch, bf16 autocast, and the peak
memory, for RoPE (PyTorch's fused attention: cuDNN / flash), RoPE + ALiBi (FlexAttention), DKA-C and DKA, each in the lean form (flat precision,
exponential weight) and in the reference form (the rare relevance with the background and the lag-dependent variance,
learned value-rotation rate), all on their fused kernels. The size is the 124M presets' (12 layers x 768, 12 heads of
64 channels, no lift, RMSNorm and SwiGLU). Each configuration runs in its own process; the time is the median of
--steps steps after 4 warm-up steps, and with --repeats R each configuration is measured R times, the repeats
interleaved over the configurations, and the median of the R is reported with their range. Pause any training on the GPU
first.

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
# the horizon caps of the models (2026-12-22): DKA-C at 1.5 L, DKA at L (L = 1024); they set the windows (5 horizons)
_CAP_C, _CAP = dict(dka_decay_floor=1 / (1.5 * 1024)), dict(dka_decay_floor=1 / 1024)
_PA = dict(dka_split_dynamics=True, use_ss_process_noise=True)
MODELS = {                                                   # name: (preset, overrides)
    "rope": ("B1.pp1024.nl", {}),
    "rope_alibi": ("B2.rope.pp1024.nl", {}),                # RoPE + ALiBi on FlexAttention
    "dkac_lean": ("D3.b1.pp1024.nl", {}),
    "dkac_ref": ("D3.b1.pp1024.nl", dict(_REF, **_CAP_C)),
    "dkac_ref_win": ("D3.b1.pp1024.nl", dict(_REF, **_CAP_C, dka_window=True)),              # windows of 5 horizons
    "dka_lean": ("D3.b1.pp1024.nl", dict(attention_type="dka", dka_lean_params=False)),
    "dka_ref": ("D3.b1.pp1024.nl", dict(_REF, **_CAP, attention_type="dka")),
    "dka_ref_win": ("D3.b1.pp1024.nl", dict(_REF, **_CAP, attention_type="dka", dka_window=True)),   # windows of 5 horizons
    # stick-breaking attention as published (the ladder's last rung: keys j < i, no decay or rotation) on the SB mode
    # of DKA's fused kernel, so its cost is measured in the same implementation as DKA's
    "sb": ("D3.b1.pp1024.nl", dict(_REF, attention_type="dka", dka_variance="constant", dka_weight="dot",
                                   dka_output="filter_mean", dka_exclude_current=True, dka_zero_decay=True,
                                   zero_rotations=True, dka_step_gain=False)),
    # the current references (persistent addressing, 2026-12-23) and, for tiled DKA's bound (2026-12-24), DKA with the
    # per-pair recursion switched off (_ablate: the forward's variance scan and cumulative sum, the backward's two scans;
    # wrong values, the time tiled DKA approaches when most keys lie in pooled tiles)
    "dkac_pa": ("D3.b1.pp1024.nl", dict(_REF, **_CAP_C, **_PA)),
    "dkac_pa_win": ("D3.b1.pp1024.nl", dict(_REF, **_CAP_C, **_PA, dka_window=True)),
    "dka_pa": ("D3.b1.pp1024.nl", dict(_REF, **_CAP, **_PA, attention_type="dka")),
    "dka_pa_win": ("D3.b1.pp1024.nl", dict(_REF, **_CAP, **_PA, attention_type="dka", dka_window=True)),
    "dka_pa_noscan": ("D3.b1.pp1024.nl", dict(_REF, **_CAP, **_PA, attention_type="dka", _ablate=(2, 3))),
    "dka_pa_win_noscan": ("D3.b1.pp1024.nl", dict(_REF, **_CAP, **_PA, attention_type="dka", dka_window=True,
                                                  _ablate=(2, 3))),
    # tiled DKA (dka/fused_tiled_dka.py): the exact recursion over each row's last two tiles, earlier tiles pooled
    "dka_pa_tile32": ("D3.b1.pp1024.nl", dict(_REF, **_CAP, **_PA, attention_type="dka", dka_tile=32)),
    "dka_pa_tile64": ("D3.b1.pp1024.nl", dict(_REF, **_CAP, **_PA, attention_type="dka", dka_tile=64)),
    "dka_pa_tile32_win": ("D3.b1.pp1024.nl", dict(_REF, **_CAP, **_PA, attention_type="dka", dka_tile=32,
                                                  dka_window=True)),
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
    overrides = dict(overrides)
    ablate = overrides.pop("_ablate", None)
    if ablate:                                   # (forward, backward) ablate bits on every fused DKA call
        import functools
        import dka.fused_dka as fd
        fd.dka_fused_forward = functools.partial(fd.dka_fused_forward, ablate=ablate[0])
        fd.dka_fused_backward = functools.partial(fd.dka_fused_backward, ablate=ablate[1])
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
        for _ in range(spec.get("steps", 8)):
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
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--child", default=None, help=argparse.SUPPRESS)
    cli = p.parse_args()
    if cli.child:
        return child(json.loads(cli.child))
    if not cli.out:
        p.error("--out is required")
    import torch
    res = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, tokens_per_step=TOKENS, rows=[])
    print(f"{res['gpu']}, torch {res['torch']}, {TOKENS} tokens per micro-batch", flush=True)
    runs = {}
    for rep in range(cli.repeats):
        for N in cli.lengths:
            for m in cli.models:
                r = run(dict(model=m, N=N, batch=max(1, TOKENS // N), steps=cli.steps), cli.timeout)
                runs.setdefault((m, N), []).append(r)
                print(f"  [{rep + 1}/{cli.repeats}] N={N:5d} {m:12s} " + (
                    f"{r['ms']:8.1f} ms  {r['peak_gb']:6.2f} GB  ({r['params'] / 1e6:.2f}M)" if "ms" in r
                    else r["error"]), flush=True)
        res["rows"] = []
        for (m, N), rs in runs.items():
            ok = sorted((r for r in rs if "ms" in r), key=lambda r: r["ms"])
            if not ok:
                res["rows"].append(rs[-1])
                continue
            mid = dict(ok[len(ok) // 2])
            mid.update(ms_all=[r["ms"] for r in rs if "ms" in r], ms_min=ok[0]["ms"], ms_max=ok[-1]["ms"])
            res["rows"].append(mid)
        with open(cli.out, "w") as f:
            json.dump(res, f, indent=1)
    print("\nrelative to RoPE (step time, peak memory):")
    for N in cli.lengths:
        rope = next((r for r in res["rows"] if r["model"] == "rope" and r["N"] == N and "ms" in r), None)
        for r in res["rows"]:
            if r["N"] == N and "ms" in r and rope and r["model"] != "rope":
                print(f"  N={N:5d} {r['model']:12s} {r['ms'] / rope['ms']:.3f}x  {r['peak_gb'] / rope['peak_gb']:.2f}x"
                      + (f"  (range {r['ms_min'] / rope['ms']:.3f}-{r['ms_max'] / rope['ms']:.3f})"
                         if "ms_min" in r else ""))
    print(f"wrote {cli.out}")


if __name__ == "__main__":
    main()

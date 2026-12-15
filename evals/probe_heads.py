"""Per-head far-context probe: does each head's weight on keys beyond the training length help or hurt? (DKA-C, and the
baselines through their softmax, e.g. D15 = B5: rotary attention with the coupled decay bias.)

At test length N (default 4096), one head at a time (or one head index in every layer, a "band") drops every key at
lag >= T (default 512, the training length): its logits are set to -inf, so the keys leave both the numerator and
the information S, as in eviction. The change in NLL against full context, over tokens at positions >= T, is
reported in milli-nats per token (mean over test blocks, with its standard error over blocks):
    dNLL > 0   the head's far weight was helping;   dNLL < 0   it was hurting (the far gains came in spite of it).

--groups 0-3 4-7 also drops head indices 0-3 (and then 4-7) together, in every layer.
--keep 5-7 5 none ... the reverse: keeps the far keys only in the listed head indices (ranges joined by commas, e.g.
0-4,6; "none" = drop every head's far keys), dropping them in every other head of every layer, and reports the
perplexity over positions >= T; with --keep-only the drop-one table is skipped.

usage: python evals/probe_heads.py <out.txt> <name=run_dir> [...] [--blocks 32] [--length 4096] [--cut 512] [--bands-only]
       [--groups 0-3 4-7 ...] [--keep 5-7 5 none ...] [--keep-only]
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT, _os.path.join(_ROOT, "evals")]   # run from the repo root: python evals/probe_heads.py
import math
import sys
import torch
import eval_eviction as ev
from dka.dkac_attention import MultiheadIsotropicDKAC
from dka.model.baselines import MultiHeadAttentionLayer
from dka.training.lm_data import load_tokenizer
from dka.training.presets import build_language_model, checkpoint_args
from eval_extrapolation import test_blocks


def main():
    argv = sys.argv[1:]
    opt = {"--blocks": 32, "--length": 4096, "--cut": 512}
    bands_only = "--bands-only" in argv
    keep_only = "--keep-only" in argv
    argv = [a for a in argv if a not in ("--bands-only", "--keep-only")]
    keeps = []                                      # --keep spec ...: head index sets whose far keys stay
    if "--keep" in argv:
        j = argv.index("--keep")
        k = j + 1
        while k < len(argv) and not argv[k].startswith("--") and "=" not in argv[k]:
            heads = set()
            for part in ([] if argv[k] == "none" else argv[k].split(",")):
                lo, _, hi = part.partition("-")
                heads |= set(range(int(lo), int(hi or lo) + 1))
            keeps.append((argv[k], heads))
            k += 1
        del argv[j:k]
    groups = []                                     # --groups a-b ...: head index ranges dropped together
    if "--groups" in argv:
        j = argv.index("--groups")
        k = j + 1
        while k < len(argv) and not argv[k].startswith("--") and "=" not in argv[k] and "-" in argv[k]:
            lo, hi = map(int, argv[k].split("-"))
            groups.append(range(lo, hi + 1))
            k += 1
        del argv[j:k]
    for k in list(opt):
        if k in argv:
            j = argv.index(k)
            opt[k] = int(argv[j + 1])
            del argv[j:j + 2]
    out_path, runs = argv[0], [a.split("=", 1) for a in argv[1:]]
    N, T, dev = opt["--length"], opt["--cut"], torch.device("cuda")
    blocks = test_blocks("wikitext103", load_tokenizer(), N, "datasets", 4)[:opt["--blocks"]]
    lines = [f"Per-head far-context probe: drop keys at lag >= {T} in one head (or one head index in every layer) "
             f"at L = {N}, {len(blocks)} WikiText-103 test blocks; dNLL in milli-nats/token over positions >= {T} "
             f"(+ = the far keys helped), +- standard error over blocks"]
    print(lines[0], flush=True)
    for name, run_dir in runs:
        ckpt = torch.load(ev.latest(run_dir), map_location="cpu", weights_only=False)
        args = checkpoint_args(ckpt)
        args.device = dev
        model = build_language_model(args).to(dev)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        attn = [m for m in model.modules() if isinstance(m, (MultiheadIsotropicDKAC, MultiHeadAttentionLayer))]
        for m in attn:
            m.register_forward_pre_hook(lambda mod, inp: ev.CUT.update(layer=mod))
        H = attn[0].config.n_heads
        full = {m: torch.full((H,), N, dtype=torch.long) for m in attn}

        def probe(cut):                                        # cut: set of (layer, head) -> dNLL stats
            ev.CUT.update(policy="bound", T={m: torch.where(torch.tensor([(li, h) in cut for h in range(H)]),
                                                            T, full[m]) for li, m in enumerate(attn)})
            nll, _ = ev.run(model, blocks, dev)
            d = (nll - base)[:, T - 1:].mean(1) * 1000         # per block
            probe.ppl = math.exp(float(nll[:, T - 1:].mean()))
            return float(d.mean()), float(d.std() / math.sqrt(len(d)))

        ev.CUT.update(policy=None)
        base, _ = ev.run(model, blocks, dev)
        with torch.no_grad():                                  # 1 / mu (baselines: bias slopes 2 mu, else none)
            horizons = [(1 / m.sde_params()["mu"]).flatten().tolist() if isinstance(m, MultiheadIsotropicDKAC)
                        else (2 / m.bias_slopes.flatten()).tolist() if hasattr(m, "bias_slopes")
                        else [float("inf")] * H for m in attn]
        lines += ["", f"{name}: {ev.latest(run_dir)}", f"full context: ppl over positions >= {T} = "
                  f"{math.exp(base[:, T - 1:].mean()):.2f}",
                  "horizon 1/mu per head (layer 0): " + " ".join(f"{x:.0f}" for x in horizons[0])]
        print("\n".join(lines[-3:]), flush=True)

        s, e = probe({(li, h) for li in range(len(attn)) for h in range(H)})
        lines.append(f"every head: {s:+.1f} +- {e:.1f}")
        print(lines[-1], flush=True)
        for spec, heads in keeps:                              # far keys kept only in `heads`
            s, e = probe({(li, h) for li in range(len(attn)) for h in range(H) if h not in heads})
            lines.append(f"far keys kept only in heads {spec}: ppl {probe.ppl:.2f}  (dNLL vs full {s:+.1f} +- {e:.1f})")
            print(lines[-1], flush=True)
        if keep_only:
            ev.CUT.update(policy=None)
            del model
            torch.cuda.empty_cache()
            with open(out_path, "w") as f:
                f.write("\n".join(lines) + "\n")
            continue
        for g in groups:
            s, e = probe({(li, h) for li in range(len(attn)) for h in g})
            lines.append(f"heads {g.start}-{g.stop - 1}, every layer: {s:+.1f} +- {e:.1f}")
            print(lines[-1], flush=True)
        lines.append(f"{'band (head index, every layer)':<34}" + "".join(f"{h:>14}" for h in range(H)))
        row = []
        for h in range(H):
            s, e = probe({(li, h) for li in range(len(attn))})
            row.append(f"{s:+8.1f} +-{e:4.1f}")
        lines.append(f"{'':<34}" + "".join(f"{x:>14}" for x in row))
        print("\n".join(lines[-2:]), flush=True)
        if not bands_only:
            lines.append(f"{'single head (layer: heads 0..)':<34}" + "".join(f"{h:>14}" for h in range(H)))
            for li in range(len(attn)):
                row = []
                for h in range(H):
                    s, e = probe({(li, h)})
                    row.append(f"{s:+8.1f} +-{e:4.1f}")
                lines.append(f"{f'layer {li}':<34}" + "".join(f"{x:>14}" for x in row))
                print(lines[-1], flush=True)
        ev.CUT.update(policy=None)
        del model
        torch.cuda.empty_cache()
        with open(out_path, "w") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

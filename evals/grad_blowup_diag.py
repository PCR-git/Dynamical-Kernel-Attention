"""
Which parameters carry a training run's gradient blow-up: per-parameter gradient norms (unclipped) of two resume
checkpoints of one run on the same training batches, and the share of each parameter in Adam's second moment.

    python evals/grad_blowup_diag.py runs/pg19/K3.pa.sm.stall__2026-12-24/keep_epoch_10.pt \
        runs/pg19/K3.pa.sm.stall__2026-12-24/keep_epoch_11.pt --part 11 --batches 16

Every checkpoint is a train_lm.py resume file (model, optimizer, args). The batches are the first --batches of PG-19
training part --part (PartSampler, as in training), so each checkpoint sees exactly the data its run saw (or would
see) there. Prints the global norm per batch, then the parameters ranked by the ratio of their median gradient norm
(last checkpoint over first) and by their share of the last checkpoint's squared norm. --set overrides the
checkpoints' args (dka_kernel=explicit: the same weights through the explicit layer instead of the fused kernel).
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dka.training.lm_data import load_tokenizer, make_pg19_dataloaders   # noqa: E402
from dka.training.presets import build_language_model, checkpoint_args   # noqa: E402
from dka.training.train_utils_lm import _autocast                        # noqa: E402


def grad_norms(ckpt_path, batches, device, overrides=None):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = checkpoint_args(ckpt)
    args.device = device
    for key, value in (overrides or {}).items():
        setattr(args, key, value)
    model = build_language_model(args).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.train()
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    per = {n: [] for n in names}
    total, losses = [], []
    for batch in batches:
        model.zero_grad(set_to_none=True)
        input_ids, labels = batch["input_ids"].to(device), batch["labels"].to(device)
        with _autocast(args):
            loss, _ = model.loss(input_ids, labels, causal=True)
        loss.backward()
        sq = 0.0
        for n, p in model.named_parameters():
            if n in per:
                g = 0.0 if p.grad is None else p.grad.float().norm().item()
                per[n].append(g)
                sq += g * g
        total.append(sq ** 0.5)
        losses.append(loss.item())
    # Adam's second moment: sqrt(sum v) per parameter (the clipped gradients' recent scale)
    opt = ckpt.get("optimizer_state_dict", {})
    params = [p for p in model.parameters() if p.requires_grad]
    v = {}
    if opt:
        flat = [i for g in opt["param_groups"] for i in g["params"]]
        # the optimizer's parameter order: train_lm's groups (matrices first under weight decay) over model.parameters()
        if getattr(args, "train_weight_decay", 0.0):
            order = [p for p in params if p.dim() >= 2] + [p for p in params if p.dim() < 2]
        else:
            order = params
        name_of = {id(p): n for n, p in model.named_parameters()}
        for i, p in zip(flat, order):
            st = opt["state"].get(i)
            if st is not None:
                v[name_of[id(p)]] = st["exp_avg_sq"].float().sum().sqrt().item()
    del model
    torch.cuda.empty_cache()
    med = {n: sorted(x)[len(x) // 2] for n, x in per.items()}
    return med, total, losses, v, ckpt.get("history", {}).get("grad_norm", [])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ckpts", nargs="+")
    p.add_argument("--part", type=int, required=True, help="PG-19 training part (0-based epoch) to draw batches from")
    p.add_argument("--batches", type=int, default=16)
    p.add_argument("--data-dir", default="datasets")
    p.add_argument("--top", type=int, default=30)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override fields of the checkpoints' args, e.g. dka_kernel=explicit")
    cli = p.parse_args()
    overrides = dict(kv.split("=", 1) for kv in cli.set)
    device = torch.device("cuda")

    args0 = checkpoint_args(torch.load(cli.ckpts[0], map_location="cpu", weights_only=False))
    loaders = make_pg19_dataloaders(load_tokenizer(), args0.seq_len, args0.batch_size,
                                    getattr(args0, "train_epochs", None) or 15, cli.data_dir,
                                    max_tokens=getattr(args0, "train_max_tokens", None))
    loaders["train"].sampler.part = cli.part
    batches = []
    for b in loaders["train"]:
        batches.append(b)
        if len(batches) == cli.batches:
            break

    res = [grad_norms(c, batches, device, overrides) for c in cli.ckpts]
    for c, (med, total, losses, v, hist) in zip(cli.ckpts, res):
        print(f"== {c}: global grad norm per batch (median {sorted(total)[len(total) // 2]:.3g}):",
              " ".join(f"{x:.3g}" for x in total))
        print("   loss per batch:", " ".join(f"{x:.3f}" for x in losses))
        if hist:
            print(f"   logged grad_norm, last 2000 steps: median {sorted(hist[-2000:])[1000]:.3g}")
    first, last = res[0], res[-1]
    names = list(last[0])
    sq = sum(x * x for x in last[0].values())
    print(f"\nparameters by gradient-norm ratio (last / first checkpoint), median over {cli.batches} batches:")
    print(f"{'parameter':<60} {'shape':>14} {'first':>10} {'last':>10} {'ratio':>9} {'share':>7}")
    shapes = {}
    ck = torch.load(cli.ckpts[-1], map_location="cpu", weights_only=False)["model_state_dict"]
    for n in names:
        shapes[n] = tuple(ck[n].shape) if n in ck else ()
    rows = sorted(names, key=lambda n: -(last[0][n] / max(first[0][n], 1e-12)))
    for n in rows[:cli.top]:
        print(f"{n:<60} {str(shapes[n]):>14} {first[0][n]:>10.3g} {last[0][n]:>10.3g} "
              f"{last[0][n] / max(first[0][n], 1e-12):>9.3g} {last[0][n] ** 2 / sq:>7.1%}")
    print(f"\nparameters by share of the last checkpoint's squared gradient norm:")
    for n in sorted(names, key=lambda n: -last[0][n])[:cli.top]:
        print(f"{n:<60} {str(shapes[n]):>14} {first[0][n]:>10.3g} {last[0][n]:>10.3g} {last[0][n] ** 2 / sq:>7.1%}")
    if last[3]:
        tot_v = {i: sum(r[3].values()) for i, r in enumerate(res)}
        print("\nAdam second moment sqrt(sum v), by ratio last / first:")
        for n in sorted(last[3], key=lambda n: -(last[3][n] / max(first[3].get(n, 0), 1e-12)))[:cli.top]:
            print(f"{n:<60} {first[3].get(n, 0):>10.3g} {last[3][n]:>10.3g} "
                  f"{last[3][n] / max(first[3].get(n, 0), 1e-12):>9.3g}")
        print({i: f"{t:.3g}" for i, t in tot_v.items()}, "total sqrt(sum v) per checkpoint")


if __name__ == "__main__":
    main()

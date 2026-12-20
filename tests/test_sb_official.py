"""GPU check: stick-breaking on kernel='fused' (the official Triton kernel of Tan et al., imported from its clone at
dka/model/baselines/attention.py SB_REPO) matches the explicit stick-breaking layer, outputs and gradients, with and
without the remainder bias. Pause any training on the GPU first."""
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from dka.training.presets import make_args, build_backbone  # noqa: E402


def test_official_kernel_matches_explicit():
    dev = torch.device("cuda")
    for preset in ("B11", "B11.rbgn"):
        over = dict(device=dev, batch_size=2, d_e=128, d_k_total=128, d_v_total=128, n_heads=2, num_blocks=1)
        if preset == "B11.rbgn":
            over.update(sb_group_norm=False)                 # the fused path has no group norm
        torch.manual_seed(0)
        ref = build_backbone(make_args(preset, dka_kernel="explicit", **over)).to(dev)
        torch.manual_seed(0)
        fused = build_backbone(make_args(preset, dka_kernel="triton", **over)).to(dev)
        fused.load_state_dict(ref.state_dict())
        with torch.no_grad():                                # a nonzero remainder bias, to test it
            for m in (ref, fused):
                for n, p in m.named_parameters():
                    if n.endswith("remainder_bias"):
                        p.copy_(torch.linspace(-1, 1, p.numel(), device=dev).view_as(p))
        x = torch.randn(2, 300, 128, device=dev)
        outs = []
        for m in (ref, fused):
            xx = x.clone().requires_grad_(True)
            y, _ = m(xx)
            y.square().sum().backward()
            outs.append((y.detach(), xx.grad))
        (y0, g0), (y1, g1) = outs
        assert (y0 - y1).abs().max() < 2e-2 * y0.abs().max(), (preset, (y0 - y1).abs().max().item())
        assert (g0 - g1).abs().max() < 2e-2 * g0.abs().max(), (preset, (g0 - g1).abs().max().item())


if __name__ == "__main__":
    test_official_kernel_matches_explicit()
    print("[pass]  test_official_kernel_matches_explicit")

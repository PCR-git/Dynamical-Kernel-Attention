"""Separate address and value dynamics (split_dynamics; paper, Appendix "Block-Diagonal Dynamics and Separate
Projections"). CPU: with the address block tied to the value block (v_inf,a = v_f,a = v_inf, eta_a = eta) the split
layer is the shared one, for DKA-C and DKA; the address block alone sets the weight (changing it moves the output,
and with address_forcing='none' a far key's log-odds stay below the prior); gradients reach every new parameter.
GPU: the fused kernels match the explicit layer, untied, forward and backward."""
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from dka.training.presets import make_args, build_backbone  # noqa: E402
from dka.dkac_attention import MultiheadIsotropicDKAC  # noqa: E402

SMALL = dict(device="cpu", d_e=32, d_k_total=32, d_v_total=32, n_heads=2, num_blocks=1, dka_kernel="explicit")


def _layer(preset, dtype=torch.float64, **over):
    torch.manual_seed(0)
    bb = build_backbone(make_args(preset, **dict(SMALL, **over))).to(dtype)
    layer = next(m for m in bb.modules() if isinstance(m, MultiheadIsotropicDKAC))
    with torch.no_grad():                    # move the per-head scalars off their initial values
        layer.zeta.copy_(torch.tensor([-0.7, 0.4]))
        if layer.log_tau is not None:
            layer.log_tau.copy_(torch.tensor([0.3, -0.2]))
        layer.sigma_raw.add_(torch.tensor([0.3, -0.5]))
        layer.eta_raw.add_(torch.tensor([-0.2, 0.4]))
    return layer


def inv_softplus(v):
    return torch.log(torch.expm1(v))


def _tie(split, shared):
    """Copy the shared layer's weights into the split one, the address block equal to the value block."""
    split.load_state_dict(shared.state_dict(), strict=False)
    p = shared.sde_params()
    with torch.no_grad():
        v_inf = p["sigma_sq"] / (2 * p["mu"])
        split.v_inf_a_raw.copy_(inv_softplus(v_inf))
        split.eta_a_raw.copy_(shared.eta_raw)
        split.force_a_raw.copy_(inv_softplus(v_inf))


def test_tied_split_is_the_shared_model():
    for ref in ("D3.ref", "K3.ref"):
        shared = _layer(ref)
        split = _layer(ref, dka_split_dynamics=True, dka_address_forcing="learned")
        _tie(split, shared)
        Z = torch.randn(2, 19, 32, dtype=torch.float64)
        t = torch.cumsum(torch.rand(2, 19, dtype=torch.float64) * 2, dim=1)          # irregular times
        for tm in (None, t):
            a, _ = shared(Z, t_measure=tm)
            b, _ = split(Z, t_measure=tm)
            assert torch.allclose(a, b, atol=1e-11), (ref, (a - b).abs().max().item())


def test_address_block_sets_the_weight_and_learns():
    for ref in ("D3.ref", "K3.ref"):
        split = _layer(ref, dka_split_dynamics=True, dka_address_forcing="learned")
        Z = torch.randn(2, 17, 32, dtype=torch.float64)
        out, _ = split(Z)
        out.pow(2).sum().backward()
        for name in ("v_inf_a_raw", "eta_a_raw", "force_a_raw", "sigma_raw", "eta_raw"):
            g = getattr(split, name).grad
            assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, name
        with torch.no_grad():                    # a different address spread changes the output
            split.v_inf_a_raw.add_(1.0)
            out2, _ = split(Z)
        assert (out2 - out).abs().max() > 1e-6


def test_persistent_address_keeps_far_keys_below_the_prior():
    """address_forcing='none': s_a = eta_a^2 at every lag, so a key of typical background norm |K|^2 = d Sigma_inf,a
    at E -> 0 has rare log-odds zeta + beta (log x - (x - 1)) < zeta (x = Sigma_inf,a / eta_a^2 > 1)."""
    from dka.kernels import relevance_log_weight, dka_residual_norm_sq
    layer = _layer("D3.ref", dka_split_dynamics=True)
    p = layer.sde_params()
    assert (p["v_f_a"] == 0).all()
    d, H = layer.config.head_dim, 2
    lags = torch.tensor([1e6], dtype=torch.float64)[..., None]
    s_a, s_inf = layer._address_test(p, lags)
    assert torch.allclose(s_a, p["eta_sq_a"].expand_as(s_a))
    x = s_inf / p["eta_sq_a"]
    K = torch.randn(1, 1, H, d, 2, dtype=torch.float64)
    K = K / K.pow(2).sum(dim=(-1, -2), keepdim=True).sqrt() * (d * s_inf)[None, None, :, None, None].sqrt()
    Q = torch.randn(1, 1, H, d, 2, dtype=torch.float64)
    E = torch.zeros(1, 1, 1, H, dtype=torch.float64)
    R_sq = dka_residual_norm_sq(Q, K, E, E * E)
    K_sq = K.pow(2).sum(dim=(-1, -2))[:, None]
    zeta = torch.zeros(H, dtype=torch.float64)
    ell = relevance_log_weight(R_sq, K_sq, s_a, s_inf, d, zeta, None, rare=True)
    assert torch.allclose(ell.flatten(), (torch.log(x) - (x - 1)).flatten())
    assert (ell < 0).all()


def _gpu_check(ref, window=False):
    """The fused kernel against the explicit layer, float32, output and every gradient, with the address block untied
    from the value block (each forcing mode), regular and irregular times, and the windows of config.window."""
    import dataclasses
    import dka.fused_rel as fr
    torch.manual_seed(0)
    small = dict(SMALL, device="cuda", d_e=64, d_k_total=64, d_v_total=64, n_heads=4)
    for forcing in ("none", "learned"):
        bb = build_backbone(make_args(ref, **dict(small, dka_split_dynamics=True, dka_address_forcing=forcing)))
        ex = next(m for m in bb.float().cuda().modules() if isinstance(m, MultiheadIsotropicDKAC))
        if window:
            ex = type(ex)(dataclasses.replace(ex.config, window=True, window_horizons=2.0)).cuda()
        with torch.no_grad():                # untie the blocks and move the scalars off their initial values
            ex.v_inf_a_raw.add_(torch.tensor([0.5, -0.3, 1.0, 0.2], device="cuda"))
            ex.eta_a_raw.add_(torch.tensor([-0.4, 0.3, 0.1, -0.2], device="cuda"))
            ex.sigma_raw.add_(torch.tensor([0.2, -0.6, 0.4, 0.0], device="cuda"))
            ex.zeta.normal_(0, 0.5)
            ex.log_tau.normal_(0, 0.3)
            if ex.force_a_raw is not None:
                ex.force_a_raw.copy_(torch.tensor([-1.0, 0.5, -3.0, 0.0], device="cuda"))
        tr = type(ex)(dataclasses.replace(ex.config, kernel="triton")).cuda()
        tr.load_state_dict(ex.state_dict())
        g = torch.Generator().manual_seed(23)
        x = torch.randn(2, 300, 64, generator=g).cuda()
        w = torch.randn(2, 300, 64, generator=g).cuda()
        for irregular in (False, True):
            t = torch.cumsum(0.4 + torch.rand(2, 300, generator=g), 1).cuda() if irregular else None
            ex.zero_grad()
            tr.zero_grad()
            fr._TUNED.clear()
            fr._TUNED_BWD.clear()
            out_e, _ = ex(x, t_measure=t)
            out_t, _ = tr(x, t_measure=t)
            (out_e * w).sum().backward()
            (out_t * w).sum().backward()
            what = f"{ref} forcing={forcing} irregular={irregular} window={window}"
            err = (out_t - out_e).abs().max().item()
            assert err <= 2e-4 * max(1.0, out_e.abs().max().item()), f"output {what}: {err:.2e}"
            for (n, pe), (_, pt) in zip(ex.named_parameters(), tr.named_parameters()):
                if pe.grad is None:
                    assert pt.grad is None, n
                    continue
                err = (pt.grad - pe.grad).abs().max().item()
                assert err <= 3e-3 * max(1.0, pe.grad.abs().max().item()), f"grad {n} {what}: {err:.2e}"


def test_fused_dkac_matches_explicit_gpu():
    if not torch.cuda.is_available():
        print("        (skipped: no GPU)")
        return
    _gpu_check("D3.ref")
    _gpu_check("D3.ref", window=True)


def test_fused_dka_matches_explicit_gpu():
    if not torch.cuda.is_available():
        print("        (skipped: no GPU)")
        return
    _gpu_check("K3.ref")
    _gpu_check("K3.ref", window=True)


if __name__ == "__main__":
    failed = 0
    for name, fn in [(n, f) for n, f in globals().items() if n.startswith("test_")]:
        try:
            fn()
            print(f"[pass]  {name}")
        except Exception as e:
            failed += 1
            print(f"[FAIL]  {name}: {e!r}")
    print(f"\n{failed} failing test(s)")
    sys.exit(failed > 0)

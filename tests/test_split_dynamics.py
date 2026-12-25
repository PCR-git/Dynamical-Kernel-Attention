"""Separate address and value dynamics (split_dynamics; paper, Appendix "Block-Diagonal Dynamics and Separate
Projections"). CPU: with a shared address decay and the address block tied to the value block (v_inf,a = v_inf,
eta_a = eta) the split layer is the isotropic one, for DKA-C and DKA; persistent addressing (the reference, mu_a = 0)
scores the RoPE distance at a flat variance eta_a^2 against N(0, v_inf,a + eta_a^2) at every lag, so a far key's
log-odds keep their content; gradients reach every address parameter. GPU: the fused kernels match the explicit layer
with the blocks untied, for the reference, the direct key model, a shared lag-dependent address test, no background,
the flat value variance, and (DKA-C) static heads sharpened, every head sharpened, or static heads tempered.

    python tests/test_split_dynamics.py
"""
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from dka.training.presets import make_args, build_backbone  # noqa: E402
from dka.dkac_attention import MultiheadIsotropicDKAC  # noqa: E402
from dka.kernels import relevance_log_weight, dka_residual_norm_sq  # noqa: E402

SMALL = dict(device="cpu", d_e=32, d_k_total=32, d_v_total=32, n_heads=2, num_blocks=1, dka_kernel="explicit")


def inv_softplus(v):
    return torch.log(torch.expm1(v))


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


def test_tied_split_is_the_isotropic_model():
    """address_decay='shared' with the address block equal to the value block: the isotropic layer, DKA-C and DKA,
    regular and irregular times, under either parameterization of the forcing."""
    for ref in ("D3.ref", "K3.ref"):
        for ss in (False, True):
            shared = _layer(ref, use_ss_process_noise=ss)
            split = _layer(ref, use_ss_process_noise=ss, dka_split_dynamics=True, dka_address_decay="shared")
            split.load_state_dict(shared.state_dict(), strict=False)
            p = shared.sde_params()
            with torch.no_grad():
                split.v_inf_a_raw.copy_(inv_softplus(p["sigma_sq"] / (2 * p["mu"])))
                split.eta_a_raw.copy_(shared.eta_raw)
            Z = torch.randn(2, 19, 32, dtype=torch.float64)
            t = torch.cumsum(torch.rand(2, 19, dtype=torch.float64) * 2, dim=1)
            for tm in (None, t):
                a, _ = shared(Z, t_measure=tm)
                b, _ = split(Z, t_measure=tm)
                assert torch.allclose(a, b, atol=1e-11), (ref, ss, (a - b).abs().max().item())


def test_steady_state_parameterization():
    """The reference presets learn v_inf directly (use_ss_process_noise): softplus(sigma_raw) is v_inf,v, starting at
    the preset's v_inf in every head."""
    for ref in ("D3.pa.sm", "K3.pa.sm"):
        layer = _layer(ref, **{k: v for k, v in SMALL.items() if k != "dka_kernel"})
        c = layer.config
        assert c.process_noise == "steady_state" and c.split_dynamics and c.address_decay == "none"
        p = layer.sde_params()
        v_inf = p["sigma_sq"] / (2 * p["mu"])
        assert torch.allclose(v_inf, torch.nn.functional.softplus(layer.sigma_raw))
        assert torch.allclose(p["v_inf_a"], torch.full_like(p["mu"], c.init_steady_state_var))
        assert (p["mu_a"] == 0).all()


def test_persistent_addressing():
    """mu_a = 0: E_a = 1 and s_a = eta_a^2 at every lag, the residual is the RoPE distance |K~ - Q~|^2, and the
    log-odds are those of Appendix B at any lag: beta (|K|^2 / Sigma_inf,a - |K~ - Q~|^2 / eta_a^2) / d + beta log x
    (without the background, M15: -beta |K~ - Q~|^2 / (d eta_a^2))."""
    layer = _layer("D3.ref", dka_split_dynamics=True)
    p = layer.sde_params()
    d = layer.config.head_dim
    for lag in (0.0, 30.0, 1e6):
        lags = torch.tensor([lag], dtype=torch.float64)[..., None]
        E_a, s_a, s_inf = layer._address_terms(p, lags)
        assert (E_a == 1).all() and torch.allclose(s_a, p["eta_sq_a"].expand_as(s_a))
    Q, K = (torch.randn(1, 1, 2, d, 2, dtype=torch.float64) for _ in range(2))
    one = torch.ones(1, 1, 1, 2, dtype=torch.float64)
    R_sq = dka_residual_norm_sq(Q, K, one, one)
    assert torch.allclose(R_sq.flatten(), (K - Q).pow(2).sum(dim=(-1, -2)).flatten())
    K_sq = K.pow(2).sum(dim=(-1, -2))[:, None]
    ell = relevance_log_weight(R_sq, K_sq, s_a, s_inf, d, torch.zeros(2, dtype=torch.float64), None, rare=True)
    want = (K_sq / s_inf - R_sq / p["eta_sq_a"]) / d + torch.log(s_inf / p["eta_sq_a"])
    assert torch.allclose(ell, want)
    no_bg = relevance_log_weight(R_sq, K_sq, s_a, s_inf, d, torch.zeros(2, dtype=torch.float64), None, rare=True,
                                 background=False)
    assert torch.allclose(no_bg, -R_sq / (d * p["eta_sq_a"]))      # M15: the Welsch weight


def test_address_parameters_learn():
    """Gradients reach v_inf,a and eta_a^2 (and the value block's); changing the spread moves the output, except
    without the background (M15), where v_inf,a no longer enters and zeta is a zero buffer."""
    for ref in ("D3.ref", "K3.ref"):
        for over in (dict(), dict(dka_address_decay="shared", dka_address_lag_variance=False),
                     dict(dka_background=False)):
            split = _layer(ref, dka_split_dynamics=True, **over) if over.get("dka_background", True) else                 _layer_nozeta(ref, dka_split_dynamics=True, **over)
            Z = torch.randn(2, 17, 32, dtype=torch.float64)
            out, _ = split(Z)
            out.pow(2).sum().backward()
            bg = over.get("dka_background", True)
            for name in ("eta_a_raw", "sigma_raw", "eta_raw") + (("v_inf_a_raw",) if bg else ()):
                g = getattr(split, name).grad
                assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, (ref, over, name)
            if not bg:
                assert "zeta" not in dict(split.named_parameters())
            with torch.no_grad():
                split.v_inf_a_raw.add_(1.0)
                out2, _ = split(Z)
            assert ((out2 - out).abs().max() > 1e-6) == bg, (ref, over)


def _layer_nozeta(preset, dtype=torch.float64, **over):
    """_layer for background=False, whose zeta is a buffer that stays zero."""
    torch.manual_seed(0)
    bb = build_backbone(make_args(preset, **dict(SMALL, **over))).to(dtype)
    layer = next(m for m in bb.modules() if isinstance(m, MultiheadIsotropicDKAC))
    with torch.no_grad():
        layer.log_tau.copy_(torch.tensor([0.3, -0.2]))
        layer.sigma_raw.add_(torch.tensor([0.3, -0.5]))
        layer.eta_raw.add_(torch.tensor([-0.2, 0.4]))
    return layer


def _gpu_check(ref, window=False):
    """The fused kernel against the explicit layer, float32, output and every gradient, with the address block untied
    from the value block, for the reference (mu_a = 0), the direct key model (M13), a shared lag-dependent test, no
    background (M15), the learned noise and gain shared by both blocks (M4, M5, M7) and, for DKA-C, the flat value variance
    (M16), the sigmoid relevance (M1), the full model (M8) and the learned value decay (M12); regular and irregular
    times, and the windows of config.window."""
    import dataclasses
    import dka.fused_rel as fr
    torch.manual_seed(0)
    small = dict(SMALL, device="cuda", d_e=64, d_k_total=64, d_v_total=64, n_heads=4, use_ss_process_noise=True)
    cases = [dict(), dict(dka_address_decay="shared", dka_address_lag_variance=False),       # reference, M13
             dict(dka_address_decay="shared"), dict(dka_background=False),                      # lag test, M15
             dict(dka_key_noise="token"), dict(dka_obs_gain="free"), dict(dka_obs_gain="tied"),   # M4, M5, M7
             dict(dka_prior="none")]                                                            # M18
    if ref.startswith("D3"):
        cases += [dict(dka_flat_precision=True), dict(dka_weight="relevance"),                  # M16, M1
                  dict(dka_weight="relevance", dka_relevance_prior="query", dka_obs_gain="free",
                       dka_key_noise="token")]                                                  # M8
        if not window:
            cases.append(dict(dka_learn_decay=True))                                           # M12
            cases.append(dict(dka_static_heads=2, dka_length_temper="all"))   # every head sharpened (DKA-C only)
    if not window:
        # static heads (the slowest by the coupled decay) sharpened (one beta per row; DKA's run through DKA-C's
        # kernel, its exact recursion being DKA-C's pooling there), and tempered instead (the length prior)
        cases += [dict(dka_static_heads=1, dka_length_temper="static"),
                  dict(dka_static_heads=2, dka_length_temper="static"),
                  dict(dka_static_heads=2, dka_length_temper=None, dka_length_prior=True)]
    for case in cases:
        bb = build_backbone(make_args(ref, **dict(small, dka_split_dynamics=True, **case)))
        ex = next(m for m in bb.float().cuda().modules() if isinstance(m, MultiheadIsotropicDKAC))
        if window:
            ex = type(ex)(dataclasses.replace(ex.config, window=True, window_horizons=2.0)).cuda()
        with torch.no_grad():
            ex.v_inf_a_raw.add_(torch.tensor([0.5, -0.3, 1.0, 0.2], device="cuda"))
            ex.eta_a_raw.add_(torch.tensor([-0.4, 0.3, 0.1, -0.2], device="cuda"))
            ex.sigma_raw.add_(torch.tensor([0.2, -0.6, 0.4, 0.0], device="cuda"))
            if case.get("dka_background", True) and ex.zeta is not None:
                ex.zeta.normal_(0, 0.5)
            ex.log_tau.normal_(0, 0.3)
            if ex.temper_slope is not None:  # sharpening slopes s_h = softplus(raw) of order 1
                ex.temper_slope.normal_(0, 0.5)
            for prm in ex.parameters():      # move the token maps (gain, noise, prior) off their zero weights
                if prm.dim() == 2 and prm.abs().max() == 0:
                    prm.normal_(0, 0.05)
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
            what = f"{ref} {case} irregular={irregular} window={window}"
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


def test_fused_ladder_matches_explicit_gpu():
    """The stick-breaking ladder from the new reference DKA, rungs 3-6 on the fused kernel (the dot logit at the
    address block's E_a = 1 and eta_a^2) against the explicit layer, regular and irregular times."""
    if not torch.cuda.is_available():
        print("        (skipped: no GPU)")
        return
    import dataclasses
    from dka.dka_attention import MultiheadIsotropicDKA
    small = dict(SMALL, device="cuda", d_e=64, d_k_total=64, d_v_total=64, n_heads=4)
    for k in (3, 4, 5, 6):
        torch.manual_seed(0)
        bb = build_backbone(make_args(f"K3.pa.sbl{k}", **small))
        ex = next(m for m in bb.float().cuda().modules() if isinstance(m, MultiheadIsotropicDKA))
        with torch.no_grad():
            ex.zeta.normal_(0, 0.5)
            ex.eta_a_raw.add_(torch.tensor([-0.4, 0.3, 0.1, -0.2], device="cuda"))
            if ex.log_tau is not None:
                ex.log_tau.normal_(0, 0.3)
        tr = type(ex)(dataclasses.replace(ex.config, kernel="triton")).cuda()
        tr.load_state_dict(ex.state_dict())
        g = torch.Generator().manual_seed(5)
        x = torch.randn(2, 200, 64, generator=g).cuda()
        w = torch.randn(2, 200, 64, generator=g).cuda()
        for irregular in (False, True):
            t = torch.cumsum(0.4 + torch.rand(2, 200, generator=g), 1).cuda() if irregular else None
            ex.zero_grad()
            tr.zero_grad()
            out_e, _ = ex(x, t_measure=t)
            out_t, _ = tr(x, t_measure=t)
            (out_e * w).sum().backward()
            (out_t * w).sum().backward()
            err = (out_t - out_e).abs().max().item()
            assert err <= 2e-4 * max(1.0, out_e.abs().max().item()), f"output rung {k} irregular={irregular}: {err:.2e}"
            for (n, pe), (_, pt) in zip(ex.named_parameters(), tr.named_parameters()):
                if pe.grad is None and pt.grad is None:
                    continue
                ge = torch.zeros_like(pe) if pe.grad is None else pe.grad    # (a parameter the output does not use:
                gt = torch.zeros_like(pt) if pt.grad is None else pt.grad    # zero on one side, none on the other)
                err = (gt - ge).abs().max().item()
                assert err <= 3e-3 * max(1.0, ge.abs().max().item()), f"grad {n} rung {k}: {err:.2e}"


def test_fused_dka_matches_explicit_gpu():
    if not torch.cuda.is_available():
        print("        (skipped: no GPU)")
        return
    _gpu_check("K3.ref")
    _gpu_check("K3.ref", window=True)


def test_fused_dka_low_information_gpu():
    """No null slot (M18) with keys of almost no weight (zeta = -15, J ~ e^-15 against 1 / v_inf ~ 1): the fused
    kernel's J = u / Sigma (the explicit S = sum A_hat E) stays positive, where 1 / Sigma - 1 / v_inf cancelled to 0
    in float32 and the step 0 / 0 gave NaN (K3.pa.sm.M17, then M18; 2026-12-24); output and gradients match the explicit layer."""
    if not torch.cuda.is_available():
        print("        (skipped: no GPU)")
        return
    import dataclasses
    from dka.dka_attention import MultiheadIsotropicDKA
    small = dict(SMALL, device="cuda", d_e=64, d_k_total=64, d_v_total=64, n_heads=4)
    torch.manual_seed(0)
    bb = build_backbone(make_args("K3.pa.sm.M17", **small))
    ex = next(m for m in bb.float().cuda().modules() if isinstance(m, MultiheadIsotropicDKA))
    with torch.no_grad():
        ex.zeta.fill_(-15.0)
    tr = type(ex)(dataclasses.replace(ex.config, kernel="triton")).cuda()
    tr.load_state_dict(ex.state_dict())
    g = torch.Generator().manual_seed(7)
    x = torch.randn(2, 200, 64, generator=g).cuda()
    w = torch.randn(2, 200, 64, generator=g).cuda()
    out_e, _ = ex(x)
    out_t, _ = tr(x)
    assert torch.isfinite(out_t).all()
    err = (out_t - out_e).abs().max().item()
    assert err <= 2e-3 * max(1.0, out_e.abs().max().item()), f"output: {err:.2e}"
    (out_e * w).sum().backward()
    (out_t * w).sum().backward()
    for (n, pe), (_, pt) in zip(ex.named_parameters(), tr.named_parameters()):
        if pe.grad is None:
            continue
        assert torch.isfinite(pt.grad).all(), n
        err = (pt.grad - pe.grad).abs().max().item()
        assert err <= 1e-2 * max(1.0, pe.grad.abs().max().item()), f"grad {n}: {err:.2e}"


def test_fused_dka_gain_near_one_gpu():
    """A copy-previous-token head (K3.pa.sm, the fastest head: eta_v = 0.02, zeta = 6, v_inf = 5, so 1 - K ~ 1e-7, at
    float32's resolution): the fused kernel's 1 - K = 1 / (1 + Sigma^- / R) and its adjoint without the terms
    ~ K / (1 - K) give the explicit layer's gradients. With 1 - K = 1 - Sigma / R the backward gave this head's v_inf a
    gradient ~1e4 times too large, which took K3.pa.sm's training off course (2026-12-25)."""
    if not torch.cuda.is_available():
        print("        (skipped: no GPU)")
        return
    import dataclasses
    from dka.dka_attention import MultiheadIsotropicDKA
    small = dict(SMALL, device="cuda", d_e=64, d_k_total=64, d_v_total=64, n_heads=4)
    torch.manual_seed(0)
    bb = build_backbone(make_args("K3.pa.sm", **small))
    ex = next(m for m in bb.float().cuda().modules() if isinstance(m, MultiheadIsotropicDKA))
    h = int(ex.mu.argmax())                                    # the fastest head
    with torch.no_grad():
        ex.zeta[h] = 6.0
        ex.eta_raw[h] = inv_softplus(torch.tensor(0.02))
        ex.sigma_raw[h] = inv_softplus(torch.tensor(5.0))
    tr = type(ex)(dataclasses.replace(ex.config, kernel="triton")).cuda()
    tr.load_state_dict(ex.state_dict())
    g = torch.Generator().manual_seed(7)
    x = torch.randn(2, 200, 64, generator=g).cuda()
    w = torch.randn(2, 200, 64, generator=g).cuda()
    out_e, _ = ex(x)
    out_t, _ = tr(x)
    err = (out_t - out_e).abs().max().item()
    assert err <= 2e-3 * max(1.0, out_e.abs().max().item()), f"output: {err:.2e}"
    (out_e * w).sum().backward()
    (out_t * w).sum().backward()
    for (n, pe), (_, pt) in zip(ex.named_parameters(), tr.named_parameters()):
        if pe.grad is None:
            continue
        assert torch.isfinite(pt.grad).all(), n
        err = (pt.grad - pe.grad).abs().max().item()
        assert err <= 1e-2 * max(1.0, pe.grad.abs().max().item()), f"grad {n}: {err:.2e} (scale {pe.grad.abs().max():.2e})"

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

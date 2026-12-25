"""Tiled DKA (paper, Appendix "Tiled Filtering"; DKAConfig.tile), the explicit reference. CPU, float64: tile 1 and a
tile >= N are per-token DKA exactly (the reference DKA layer, persistent addressing, with irregular times and per-key
noise; either pooling rule); the weights from tiled_measurements and tiled_log_weights reproduce a direct run of Eq. block_update (the
pooled updates, then the exact tail), including Sigma, the mean and u = 1 - Sigma / v_inf; the three exact recursions
agree; gradients pass gradcheck.

    python tests/test_tiled_dka.py
"""
import math
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from dka.training.presets import make_args, build_backbone  # noqa: E402
from dka.dka_kernels import (step_noise, row_riccati_loop, kalman_log_weights, tiled_measurements,  # noqa: E402
                             tiled_log_weights)

SMALL = dict(device="cpu", d_e=32, d_k_total=32, d_v_total=32, n_heads=2, num_blocks=1, dka_kernel="explicit")


def _layer_out(tile, N=21, variance="loop", **over):
    torch.manual_seed(0)
    args = make_args("K3.pa", **SMALL, dka_variance=variance, dka_tile=tile, **over)
    net = build_backbone(args).double()
    for name, prm in net.named_parameters():          # move every scalar off its initial value
        if prm.dim() <= 1:
            with torch.no_grad():
                prm.add_(0.3 * torch.randn_like(prm))
    torch.manual_seed(1)
    x = torch.randn(2, N, 32, dtype=torch.float64)
    t = torch.cumsum(torch.rand(2, N, dtype=torch.float64) * 2 + 0.1, 1)        # irregular times
    attn = net.blocks[0].attn
    out, info = attn(x, t_measure=t)
    return out


def test_tile_limits():
    """tile = 1 and tile >= N give per-token DKA's output (reference layer, irregular times; also per-key noise M4),
    with either pooling rule."""
    for over in ({}, dict(dka_key_noise="token")):
        ref = _layer_out(None, **over)
        for pool in ("exact", "weighted"):
            for tile in (1, 21, 64):
                out = _layer_out(tile, dka_tile_pool=pool, **over)
                assert torch.allclose(out, ref, atol=1e-10, rtol=1e-9), (over, pool, tile, (out - ref).abs().max())


def test_tiled_differs_in_between():
    """An intermediate tile changes the output (the pooled tiles are not the exact filter), by a small amount."""
    ref = _layer_out(None, N=40)
    rels = []
    for pool in ("exact", "weighted"):
        out = _layer_out(4, N=40, dka_tile_pool=pool)
        rels.append(((out - ref).norm() / ref.norm()).item())
        assert 1e-8 < rels[-1] < 0.5, (pool, rels[-1])
    assert rels[0] != rels[1], rels


def test_variants_agree():
    """The loop, chunked and adjoint recursions give the same tiled output."""
    ref = _layer_out(4, N=40, variance="loop")
    for v in ("chunked", "adjoint"):
        out = _layer_out(4, N=40, variance=v)
        assert torch.allclose(out, ref, atol=1e-9, rtol=1e-8), (v, (out - ref).abs().max())


def _direct(i, tile, t, log_w, mu, v_inf, eta_sq, V, pool="exact"):
    """Row i of tiled DKA by Eq. block_update as written: (Sigma, m, u). pool 'exact': a_j = 1 / (R_j + v_inf
    (1 - E_ej^2)); 'weighted': a_j = w_j / s_ej, s_ej = v_inf (1 - E_ej^2) + eta^2."""
    sig, m, u, t_prev = v_inf, torch.zeros_like(V[0]), 0.0, t[0]
    q = i // tile
    for mm in range(max(q - 1, 0)):                                   # pooled tiles 0 .. q - 2
        e = (mm + 1) * tile - 1
        F = math.exp(-mu * (t[e] - t_prev))
        sm = F * F * sig + v_inf * (1 - F * F)
        js = range(mm * tile, e + 1)
        E = [math.exp(-mu * (t[e] - t[j])) for j in js]
        if pool == "exact":
            a = [1 / (eta_sq * math.exp(-log_w[j]) + v_inf * (1 - Ej * Ej)) for j, Ej in zip(js, E)]
        else:
            a = [math.exp(log_w[j]) / (v_inf * (1 - Ej * Ej) + eta_sq) for j, Ej in zip(js, E)]
        S = sum(aj * Ej * Ej for aj, Ej in zip(a, E))
        xh = sum(aj * Ej * V[j] for j, aj, Ej in zip(js, a, E)) / S
        K = sm * S / (1 + sm * S)
        sig, m, u, t_prev = (1 - K) * sm, (1 - K) * F * m + K * xh, (1 - K) * F * F * u + K, t[e]
    for j in range(max(q - 1, 0) * tile, i + 1):                    # the exact tail
        F = math.exp(-mu * (t[j] - t_prev))
        sm = F * F * sig + v_inf * (1 - F * F)
        K = sm / (sm + eta_sq * math.exp(-log_w[j]))
        sig, m, u, t_prev = (1 - K) * sm, (1 - K) * F * m + K * V[j], (1 - K) * F * F * u + K, t[j]
    return sig, m, u


def test_matches_direct_filter():
    """The weights alpha (tiled_measurements, the row recursion, kalman_log_weights, tiled_log_weights) reproduce the
    direct filter's Sigma_i, mean m_i = sum_j alpha_ij E_ij V_j and u_i = sum_j alpha_ij E_ij^2 = 1 - Sigma_i / v_inf,
    one head, irregular times."""
    torch.manual_seed(2)
    M, tile, D = 23, 4, 3
    mu, v_inf, eta_sq = 0.15, 0.7, 0.4
    t = torch.cumsum(torch.rand(M, dtype=torch.float64) * 1.5 + 0.2, 0)
    log_w = torch.randn(M, M, dtype=torch.float64)                  # row-dependent weights [rows, keys]
    V = torch.randn(M, D, dtype=torch.float64)
    muv, vinf = torch.tensor([mu], dtype=torch.float64), torch.tensor([v_inf], dtype=torch.float64)
    log_R = (math.log(eta_sq) - log_w)[None, :, :, None]           # [1, M, M, 1]
    lags = (t[:, None] - t[None, :]).abs()
    E = torch.exp(-mu * lags)
    pos = torch.arange(M)
    e = ((pos // tile + 1) * tile - 1).clamp(max=M - 1)
    lag_e = t[e] - t
    drift = v_inf * (1 - torch.exp(-2 * mu * lag_e))
    mu_bar, v1 = step_noise(muv, vinf, t[None])
    for pool in ("exact", "weighted"):          # the layer's two rules for log a
        if pool == "exact":
            log_a = -torch.log(eta_sq * torch.exp(-log_w) + drift[None, :])
        else:
            log_a = log_w - torch.log(drift + eta_sq)[None, :]
        log_Rt, log_share, pooled = tiled_measurements(log_R, log_a[None, :, :, None], (-mu * lag_e)[None, :, None],
                                                       tile)
        log_K, log_1mK, log_Sig = row_riccati_loop(log_Rt, mu_bar, v1, vinf)
        alpha = torch.exp(tiled_log_weights(kalman_log_weights(log_K, log_1mK), log_share, pooled, tile))[0, :, :, 0]
        for i in range(M):
            sig, m, u = _direct(i, tile, t.tolist(), log_w[i].tolist(), mu, v_inf, eta_sq, V, pool)
            assert abs(math.exp(log_Sig[0, i, 0]) - sig) < 1e-10 * v_inf, (pool, i, math.exp(log_Sig[0, i, 0]), sig)
            mi = (alpha[i, :, None] * E[i, :, None] * V).sum(0)
            assert torch.allclose(mi, m, atol=1e-10), (pool, i, mi, m)
            ui = (alpha[i] * E[i] ** 2).sum().item()
            assert abs(ui - u) < 1e-10 and abs(u - (1 - sig / v_inf)) < 1e-10, (pool, i, ui, u, 1 - sig / v_inf)


def test_layer_gradients_finite():
    """The layer's backward with tiles (exact pooling: the drift is 0 at each tile's last key) is finite, for every
    parameter, and reaches v_inf (sigma_raw) in every head."""
    torch.manual_seed(0)
    args = make_args("K3.pa", **SMALL, dka_variance="adjoint", dka_tile=4)
    attn = build_backbone(args).double().blocks[0].attn
    x = torch.randn(2, 30, 32, dtype=torch.float64)
    out, _ = attn(x)
    out.pow(2).sum().backward()
    for name, prm in attn.named_parameters():
        if prm.grad is not None:
            assert torch.isfinite(prm.grad).all(), name
    assert attn.sigma_raw.grad.abs().min() > 0, "no gradient reaches v_inf (the pooled drift)"   # mu is a buffer


def test_gradcheck():
    """Tiled weights: gradcheck through tiled_measurements, the recursion and tiled_log_weights (float64)."""
    torch.manual_seed(3)
    M, tile = 11, 3
    t = torch.cumsum(torch.rand(1, M, dtype=torch.float64) + 0.2, 1)
    muv, vinf = torch.tensor([0.2], dtype=torch.float64), torch.tensor([0.8], dtype=torch.float64)
    mu_bar, v1 = step_noise(muv, vinf, t)
    pos = torch.arange(M)
    e = ((pos // tile + 1) * tile - 1).clamp(max=M - 1)
    lag_e = (t[:, e] - t)[..., None]

    def f(log_R, log_a):
        log_Rt, log_share, pooled = tiled_measurements(log_R, log_a, -0.2 * lag_e, tile)
        log_K, log_1mK, log_Sig = row_riccati_loop(log_Rt, mu_bar, v1, vinf)
        la = tiled_log_weights(kalman_log_weights(log_K, log_1mK), log_share, pooled, tile)
        return torch.exp(la).masked_fill(torch.isinf(la), 0.0), log_Sig

    log_R = torch.randn(1, M, M, 1, dtype=torch.float64, requires_grad=True)
    log_a = torch.randn(1, M, M, 1, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(f, (log_R, log_a))


def test_fused_tiled_matches_explicit_gpu():
    """The fused tiled kernel (dka/fused_tiled_dka.py) against the explicit tiled layer, float32, output and every
    gradient: the reference (persistent addressing), M4 (token noise), M15 (no background), M18 (no null slot), a
    shared address decay (mu_a > 0), per-head windows (pooled tiles skipped before them, masked across them); tiles 16, 32 and 64, blocks of 1, 2 and 4 tiles of query rows (up to 128 rows),
    regular and irregular times, a partial last tile."""
    if not torch.cuda.is_available():
        print("        (skipped: no GPU)")
        return
    import dataclasses
    import dka.fused_tiled_dka as ft
    from dka.dka_attention import MultiheadIsotropicDKA
    configs = ft._configs
    small = dict(SMALL, device="cuda", d_e=64, d_k_total=64, d_v_total=64, n_heads=4, dka_variance="adjoint")
    for tile in (16, 32, 64):
        for case in (dict(), dict(dka_key_noise="token"), dict(dka_background=False), dict(dka_prior="none"),
                     dict(dka_address_decay="shared"),         # (mu_a > 0: the general, non-persistent path)
                     dict(dka_window=True),                    # per-head windows (5 horizons)
                     dict(dka_window=True, dka_window_horizons=1.0, dka_window_cap=45)):   # windows of a few tiles
            torch.manual_seed(0)
            bb = build_backbone(make_args("K3.pa", **small, dka_tile=tile, **case))
            ex = next(m for m in bb.float().cuda().modules() if isinstance(m, MultiheadIsotropicDKA))
            with torch.no_grad():
                ex.v_inf_a_raw.add_(torch.tensor([0.5, -0.3, 1.0, 0.2], device="cuda"))
                ex.eta_a_raw.add_(torch.tensor([-0.4, 0.3, 0.1, -0.2], device="cuda"))
                ex.sigma_raw.add_(torch.tensor([0.2, -0.6, 0.4, 0.0], device="cuda"))
                if case.get("dka_background", True):
                    ex.zeta.normal_(0, 0.5)
                ex.log_tau.normal_(0, 0.3)
                for prm in ex.parameters():
                    if prm.dim() == 2 and prm.abs().max() == 0:
                        prm.normal_(0, 0.05)
            tr = type(ex)(dataclasses.replace(ex.config, kernel="triton")).cuda()
            tr.load_state_dict(ex.state_dict())
            g = torch.Generator().manual_seed(23)
            N = 150
            x = torch.randn(2, N, 64, generator=g).cuda()
            w = torch.randn(2, N, 64, generator=g).cuda()
            for irregular in (False, True):
                t = torch.cumsum(0.4 + torch.rand(2, N, generator=g), 1).cuda() if irregular else None
                ex.zero_grad()
                out_e, _ = ex(x, t_measure=t)
                (out_e * w).sum().backward()
                for rr in (1, 2, 4):           # R tiles per block of query rows (every block shape the tuner tries)
                    if rr * tile > 128:
                        continue
                    ft._TUNED.clear()
                    ft._configs = lambda tile_, rr=rr: [(rr, 4, 2)]
                    tr.zero_grad()
                    try:
                        out_t, _ = tr(x, t_measure=t)
                        (out_t * w).sum().backward()
                    except RuntimeError as err:        # (128 rows of tile 64 exceed shared memory in float32)
                        if "no tiled DKA configuration fits" in str(err):
                            continue
                        raise
                    finally:
                        ft._configs, _ = configs, ft._TUNED.clear()
                    what = f"tile {tile} R={rr} {case} irregular={irregular}"
                    err = (out_t - out_e).abs().max().item()
                    assert err <= 2e-4 * max(1.0, out_e.abs().max().item()), f"output {what}: {err:.2e}"
                    for (n, pe), (_, pt) in zip(ex.named_parameters(), tr.named_parameters()):
                        ge = torch.zeros_like(pe) if pe.grad is None else pe.grad
                        gt = torch.zeros_like(pt) if pt.grad is None else pt.grad
                        err = (gt - ge).abs().max().item()
                        assert err <= 3e-3 * max(1.0, ge.abs().max().item()), f"grad {n} {what}: {err:.2e}"


if __name__ == "__main__":
    failed = 0
    for name, fn in [(n, f) for n, f in globals().items() if n.startswith("test_")]:
        try:
            fn()
            print(f"[pass]  {name}")
        except Exception as ex:            # noqa: BLE001
            failed += 1
            print(f"[FAIL]  {name}: {type(ex).__name__}: {ex}")
    sys.exit(1 if failed else 0)

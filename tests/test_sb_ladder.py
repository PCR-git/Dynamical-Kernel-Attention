"""The stick-breaking ladder (paper, Appendix "Stick-Breaking Ladder"; presets K3.ref.sbl1-6), CPU: every rung builds
and trains; from the filter-mean rung on, DKA's layer is stick-breaking attention with DKA's transport, checked against
the baseline layer's stick_breaking() on the same logits; the last rung is stick-breaking attention as published (keys
j < i, no transport)."""
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from dka.training.presets import make_args, build_backbone  # noqa: E402
from dka.dka_attention import MultiheadIsotropicDKA  # noqa: E402
from dka.kernels import cross_dot, rotate  # noqa: E402
from dka.model.baselines.attention import stick_breaking  # noqa: E402

SMALL = dict(device="cpu", d_e=32, d_k_total=32, d_v_total=32, n_heads=2, num_blocks=1)


def _layer(preset):
    torch.manual_seed(0)
    bb = build_backbone(make_args(preset, **SMALL)).double()
    layer = next(m for m in bb.modules() if isinstance(m, MultiheadIsotropicDKA))
    with torch.no_grad():                    # move zeta and tau off their initial values
        layer.zeta.copy_(torch.tensor([-0.7, 0.4], dtype=torch.float64))
        if layer.log_tau is not None:
            layer.log_tau.copy_(torch.tensor([0.3, -0.2], dtype=torch.float64))
    return layer


def test_filter_mean_rungs_are_stick_breaking_with_transport():
    """Rungs 3-6: out = W_o Phi+_i sum_j a_ij E_ij V~_j with a the stick-breaking weights of the logits
    zeta + tau 2 E Re<Q~, K~> / (d eta^2), over j <= i (rungs 3-5) or j < i (rung 6)."""
    for k in (3, 4, 5, 6):
        layer = _layer(f"K3.ref.sbl{k}")
        c = layer.config
        B, N = 2, 23
        Z = torch.randn(B, N, 32, dtype=torch.float64)
        out, _ = layer(Z)
        p = layer.sde_params()
        t = torch.arange(N, dtype=torch.float64)[None]
        cos, sin, Q, K, V, V_rot = layer._frame(p, Z, Z, Z, t)
        lags = (t[:, :, None] - t[:, None, :]).abs()[..., None]
        E = torch.exp(-p["mu"] * lags)                                       # [1, N, N, H]
        logit = layer.zeta + torch.exp(layer.log_tau) * 2 * E * cross_dot(Q, K) / (c.head_dim * p["eta_sq"])
        A = stick_breaking(logit.permute(0, 3, 1, 2), current=not c.exclude_current).permute(0, 2, 3, 1) * E
        M = torch.einsum("bijh,bjhdc->bihdc", A, V_rot)
        if c.rotate_values:
            M = rotate(M, cos, sin)
        want = layer.W_o(M.permute(0, 1, 4, 2, 3).reshape(B, N, -1))
        assert torch.allclose(out, want, atol=1e-10), (k, (out - want).abs().max().item())
        if k >= 5:
            assert (p["mu"] == 0).all()
        if k >= 4:
            assert (layer.omega == 0).all()


def test_rungs_change_the_layer_and_train():
    """Each rung changes the layer's output (cumulatively) and takes a finite training step on S1 and S4."""
    from dka.training.tracking import make_task, make_model, squared_error, to_device
    from dka.training import state_tasks
    Z = torch.randn(2, 17, 32, dtype=torch.float64)
    prev = None
    for k in range(0, 7):
        name = "K3.ref" if k == 0 else f"K3.ref.sbl{k}"
        torch.manual_seed(0)
        bb = build_backbone(make_args(name, **dict(SMALL, dka_kernel="explicit"))).double()
        out, _ = bb(Z)
        assert torch.isfinite(out).all(), name
        if prev is not None:
            assert not torch.allclose(out, prev), name
        prev = out
        if k == 0:
            continue
        args = make_args(f"{name}.trk2", **dict(SMALL, batch_size=2))
        task = make_task(args)
        model = make_model(task, build_backbone(args), args.d_e)
        b = to_device(task.sample(2, 40, np.random.default_rng(0)), "cpu")
        loss = squared_error(model(b["tokens"], b["values"].float()), b["target"].float())[b["is_query"]].mean()
        loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(q.grad).all() for q in model.parameters()
                                            if q.grad is not None), name
        args = make_args(f"{name}.pi", **dict(SMALL, batch_size=2))
        task = state_tasks.make_task(args)
        model = state_tasks.make_model(task, build_backbone(args), args.d_e)
        d = task.sample(2, 3, np.random.default_rng(0))
        loss = state_tasks.loss_fn(model([torch.as_tensor(x) for x in d["inputs"]]), torch.as_tensor(d["target"]))
        loss.backward()
        assert torch.isfinite(loss), name


def test_dka_c_rejects_the_ladder_options():
    from dka.config import DKACConfig
    for bad in (dict(weight="dot"), dict(output="filter_mean")):
        try:
            DKACConfig(d_model=32, n_heads=2, head_dim=16, **bad)
        except ValueError:
            continue
        raise AssertionError(f"DKA-C accepted {bad}")


def test_triton_sb_matches_explicit_gpu():
    """The fused stick-breaking kernel (kernel='triton', variance 'constant') equals the explicit layer in float32, output
    and every gradient: rung 3 (own key, decay and rotation; regular and irregular times) and rung 6 (keys j < i, no
    transport), with the forward's and the backward's row blocks of different sizes."""
    if not torch.cuda.is_available():
        print("  (no GPU, skipped)")
        return
    import dataclasses
    import dka.fused_dka as fd
    small = dict(SMALL, device="cuda", d_e=64, d_k_total=64, d_v_total=64, n_heads=4)

    def close(a, b, tol):
        err, scale = (a - b).abs().max().item(), b.abs().max().item()
        assert err <= tol * max(scale, 1.0), f"max abs error {err:.3e} > {tol:.1e} (scale {scale:.2e})"

    fwd_cfgs, bwd_cfgs = list(fd._CONFIGS), list(fd._BWD_CONFIGS)
    try:
        for preset in ("K3.ref.sbl3", "K3.ref.sbl6"):
            torch.manual_seed(0)
            bb = build_backbone(make_args(preset, **small)).float().cuda()
            ref = next(m for m in bb.modules() if isinstance(m, MultiheadIsotropicDKA))
            with torch.no_grad():
                ref.zeta.copy_(torch.tensor([-0.7, 0.4, 1.1, -2.0]))
                if ref.log_tau is not None:
                    ref.log_tau.copy_(torch.tensor([0.3, -0.2, 0.5, 0.0]))
            fused = MultiheadIsotropicDKA(dataclasses.replace(ref.config, kernel="triton")).float().cuda()
            fused.load_state_dict(ref.state_dict())
            g = torch.Generator().manual_seed(21)
            x = torch.randn(2, 300, 64, generator=g).cuda()
            w = torch.randn(2, 300, 64, generator=g).cuda()
            for irregular in ((False, True) if preset == "K3.ref.sbl3" else (False,)):
                t = torch.cumsum(0.4 + torch.rand(2, 300, generator=g), 1).cuda() if irregular else None
                for cfgs in (None, (((32, 32, 4, 2),), ((128, 8, 2),)), (((128, 32, 8, 2),), ((32, 4, 2),))):
                    if cfgs is not None:
                        fd._CONFIGS[:], fd._BWD_CONFIGS[:] = cfgs[0], cfgs[1]
                        fd._TUNED.clear()
                        fd._BWD_TUNED.clear()
                    outs, grads = [], []
                    for layer in (ref, fused):
                        layer.zero_grad()
                        out, _ = layer(x, t_measure=t)
                        (out * w).sum().backward()
                        outs.append(out.detach())
                        grads.append({n: p.grad.clone() for n, p in layer.named_parameters() if p.grad is not None})
                    close(outs[1], outs[0], 2e-4)
                    assert grads[0].keys() == grads[1].keys(), (grads[0].keys(), grads[1].keys())
                    for n in grads[0]:
                        close(grads[1][n], grads[0][n], 2e-3)
    finally:
        fd._CONFIGS[:], fd._BWD_CONFIGS[:] = fwd_cfgs, bwd_cfgs
        fd._TUNED.clear()
        fd._BWD_TUNED.clear()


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

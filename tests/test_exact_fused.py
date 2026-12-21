"""
Checks of the fused DKA kernel's specification, the blocked reference dka/fused_dka_reference.py (stage 0): its
forward against the DKA layer (dka/dka_attention.py, lean variant), its hand-written backward against automatic
differentiation of the same blocked forward, and the layer's gradients through it. Runs on the CPU.

    python tests/test_exact_fused.py
"""

import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from dka import DKAConfig, MultiheadIsotropicDKA
from dka.fused_dka_reference import BlockedDKA, blocked_dka_forward, blocked_dka_update

F64 = torch.float64
D_MODEL, H, D = 12, 3, 4


def close(a, b, tol):
    err = (a - b).abs().max().item()
    scale = b.abs().max().item()
    assert err <= tol * max(scale, 1.0), f"max abs error {err:.3e} > {tol:.1e} (scale {scale:.2e})"


def lean_layer(seed=0, mu=(0.08, 0.3, 0.7), **kw):
    """A float64 lean DKA layer with randomized per-head parameters."""
    torch.manual_seed(seed)
    cfg = dict(d_model=D_MODEL, n_heads=H, head_dim=D, temperature=True, flat_precision=True, robust_weight=False)
    cfg.update(kw)
    layer = MultiheadIsotropicDKA(DKAConfig(**cfg)).double()
    g = torch.Generator().manual_seed(seed + 100)
    rnd = lambda lo, hi: lo + (hi - lo) * torch.rand(H, generator=g, dtype=F64)
    with torch.no_grad():
        layer.mu.copy_(torch.tensor(mu, dtype=F64))
        layer.omega.copy_(torch.rand(layer.omega.shape, generator=g, dtype=F64) * 1.5)
        layer.sigma_raw.copy_(rnd(-1.5, 1.0))
        layer.eta_raw.copy_(rnd(-1.0, 1.0))
        layer.nu_raw.copy_(rnd(-1.0, 1.5))
        layer.log_c.copy_(rnd(-2.0, 1.0))
        layer.log_tau.copy_(rnd(-0.5, 0.8))
    return layer


def inputs(B=2, N=13, seed=1, irregular=True, dtype=F64):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, N, D_MODEL, generator=g, dtype=F64).to(dtype)
    t = torch.cumsum(0.4 + torch.rand(B, N, generator=g, dtype=F64), 1).to(dtype) if irregular else None
    return x, t


def blocked_dV(layer, x, t, bm, bn):
    """The layer's dV through the blocked reference (the layer's own projections and parameters)."""
    p = layer.sde_params()
    N = x.shape[1]
    tt = torch.arange(N, dtype=x.dtype)[None] if t is None else t
    cos, sin, Q, K, V, V_rot = layer._frame(p, x, x, x, tt)
    return blocked_dka_update(p, tt, Q, K, V, V_rot, cos, sin, layer.config, torch.exp(layer.log_tau), bm, bn)


def kernel_problem(BH=3, N=11, P=6, Dv=5, seed=2, irregular=True, reject=False):
    """Random kernel inputs: q, k [BH, N, P], v [BH, N, Dv], t, and per-head constants."""
    g = torch.Generator().manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, generator=g, dtype=F64)
    q, k, v = rnd(BH, N, P), rnd(BH, N, P), rnd(BH, N, Dv)
    t = (torch.cumsum(0.4 + torch.rand(BH, N, generator=g, dtype=F64), 1) if irregular
         else torch.arange(N, dtype=F64)[None].expand(BH, N).clone())
    mu = torch.tensor([0.05, 0.3, 1.2], dtype=F64)[:BH]
    v_inf = torch.tensor([0.7, 2.0, 0.4], dtype=F64)[:BH]
    log_eta = torch.tensor([0.0, -0.7, 0.4], dtype=F64)[:BH]
    kappa = torch.tensor([0.1, 0.4, 0.03], dtype=F64)[:BH] * (30.0 if reject else 1.0)
    return q, k, v, t, mu, v_inf, log_eta, kappa


# ---------------------------------------------------------------------------------------------------

def test_forward_matches_layer():
    """dV and the step through the blocked reference equal the lean DKA layer's (exact recursion), for block sizes
    that do and do not divide N, rows wider and narrower than the key tiles, and regular and irregular positions."""
    layer = lean_layer()
    for irregular in (True, False):
        x, t = inputs(irregular=irregular)
        _, meta = layer(x, t_measure=t, return_metadata=True)
        for bm, bn in ((4, 4), (5, 3), (3, 5), (16, 16), (13, 2)):
            dV, step, J = blocked_dV(layer, x, t, bm, bn)
            close(dV, meta["dV"], 1e-10)
            close(step, meta["step"], 1e-10)
            close(J, torch.exp(meta["log_evidence"]), 1e-9)


def test_forward_rejected_keys():
    """Keys whose reliability is ~0 (large kappa): the outputs equal a direct per-row filter (the layer's), and
    nothing overflows."""
    layer = lean_layer(seed=3)
    with torch.no_grad():
        layer.log_tau.fill_(4.0)                    # tau = e^4: most keys are rejected
    x, t = inputs(seed=4)
    _, meta = layer(x, t_measure=t, return_metadata=True)
    dV, step, _ = blocked_dV(layer, x, t, 4, 3)
    assert torch.isfinite(dV).all()
    close(dV, meta["dV"], 1e-10)
    close(step, meta["step"], 1e-10)


def test_backward_matches_autograd():
    """The hand-written backward equals automatic differentiation of the blocked forward, for every input and
    per-head constant, with both upstream gradients, several block shapes, and mostly rejected keys."""
    for reject in (False, True):
        for irregular in (True, False):
            args = kernel_problem(irregular=irregular, reject=reject)
            g = torch.Generator().manual_seed(9)
            for bm, bn in ((4, 4), (5, 3), (3, 5)):
                leaves = [a.clone().requires_grad_(i not in (3,)) for i, a in enumerate(args)]
                acc, log_sig = blocked_dka_forward(*leaves, bm, bn)
                w_acc = torch.randn(acc.shape, generator=g, dtype=F64)
                w_sig = torch.randn(log_sig.shape, generator=g, dtype=F64)
                loss = (acc * w_acc).sum() + (log_sig * w_sig).sum()
                ref = torch.autograd.grad(loss, [l for i, l in enumerate(leaves) if i != 3])
                leaves2 = [a.clone().requires_grad_(i not in (3,)) for i, a in enumerate(args)]
                acc2, log_sig2 = BlockedDKA.apply(*leaves2, bm, bn)
                close(acc2, acc, 1e-12)
                loss2 = (acc2 * w_acc).sum() + (log_sig2 * w_sig).sum()
                got = torch.autograd.grad(loss2, [l for i, l in enumerate(leaves2) if i != 3])
                names = ("q", "k", "v", "mu", "v_inf", "log_eta_sq", "kappa")
                for name, a, b in zip(names, got, ref):
                    try:
                        close(a, b, 1e-9)
                    except AssertionError as e:
                        raise AssertionError(f"d{name} (reject={reject}, irregular={irregular}, {bm}x{bn}): {e}")


def test_gradcheck():
    """Finite differences of the blocked reference agree with its backward (small problem, float64)."""
    args = kernel_problem(BH=2, N=6, P=4, Dv=3, seed=5)
    leaves = [a.clone().requires_grad_(i != 3) for i, a in enumerate(args)]
    assert torch.autograd.gradcheck(lambda *a: BlockedDKA.apply(*a, 4, 3), leaves, eps=1e-6, atol=1e-6)


def test_layer_gradients():
    """Gradients of a loss on dV through the blocked reference equal those through the layer's exact recursion,
    for every parameter of the layer (projections and per-head scalars)."""
    for irregular in (True, False):
        layer = lean_layer(seed=6)
        x, t = inputs(seed=7, irregular=irregular)
        w = torch.randn(2, 13, H, D, 2, generator=torch.Generator().manual_seed(8), dtype=F64)
        _, meta = layer(x, t_measure=t, return_metadata=True)
        (meta["dV"] * w).sum().backward()
        ref = {n: p.grad.clone() for n, p in layer.named_parameters() if p.grad is not None}
        layer.zero_grad()
        dV, _, _ = blocked_dV(layer, x, t, 5, 3)
        (dV * w).sum().backward()
        for n, p in layer.named_parameters():
            if n in ref:
                close(p.grad, ref[n], 1e-9)


def test_float32_long():
    """In float32 at N = 512 with fast and slow heads, the blocked reference is finite and agrees with float64."""
    args = kernel_problem(BH=3, N=512, P=8, Dv=4, seed=11)
    acc64, ls64 = blocked_dka_forward(*args, 32, 16)
    acc32, ls32 = blocked_dka_forward(*(a.float() for a in args), 32, 16)
    assert torch.isfinite(acc32).all() and torch.isfinite(ls32).all()
    close(acc32.double(), acc64, 1e-4)
    close(ls32.double(), ls64, 1e-5)



# --- The Triton forward kernel (dka/fused_dka.py), against the blocked reference; skipped without a GPU ---

def _gpu_problem(B, H_, N, P, Dv, seed, irregular=True, reject=False):
    g = torch.Generator().manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, generator=g, dtype=F64)
    q, k, v = rnd(B, H_, N, P), rnd(B, H_, N, P), rnd(B, H_, N, Dv)
    t = (torch.cumsum(0.4 + torch.rand(B, N, generator=g, dtype=F64), 1) if irregular
         else torch.arange(N, dtype=F64)[None].expand(B, N).clone())
    mu = torch.tensor([0.002, 0.05, 0.3, 1.2, 3.0], dtype=F64)[:H_]
    v_inf = torch.tensor([0.7, 2.0, 0.4, 1.0, 0.1], dtype=F64)[:H_]
    log_eta = torch.tensor([0.0, -0.7, 0.4, 0.2, -1.5], dtype=F64)[:H_]
    kappa = torch.tensor([0.1, 0.4, 0.03, 0.2, 0.05], dtype=F64)[:H_] * (30.0 if reject else 1.0)
    return q, k, v, t, mu, v_inf, log_eta, kappa


def _reference(q, k, v, t, mu, v_inf, log_eta, kappa, bn):
    """The blocked reference on [B, H, ...] inputs (float64, on the GPU), with its checkpoints for tiles of bn keys."""
    B, H_, N, _ = q.shape
    bh = lambda x: x.reshape(B * H_, *x.shape[2:])
    per = lambda x: x[None].expand(B, H_).reshape(B * H_)
    tt = t[:, None].expand(B, H_, N).reshape(B * H_, N)
    acc, ls, ck = blocked_dka_forward(bh(q), bh(k), bh(v), tt, per(mu), per(v_inf), per(log_eta), per(kappa),
                                      bn, bn, checkpoints=True)
    return acc.reshape(B, H_, N, -1), ls.reshape(B, H_, N), ck


def test_triton_forward():
    """The Triton forward (float32 inputs, IEEE products) equals the blocked reference: the mean, the log variance and
    the checkpoints, for every tile shape, N that is and is not a multiple of the tiles, regular and irregular
    positions, slow to fast heads, and mostly rejected keys."""
    if not torch.cuda.is_available():
        print("  (no GPU, skipped)")
        return
    from dka.fused_dka import dka_fused_forward, _CONFIGS
    for N, irregular, reject in ((64, True, False), (100, False, False), (257, True, False), (130, True, True)):
        prob = _gpu_problem(2, 5, N, 16, 8, seed=N, irregular=irregular, reject=reject)
        q, k, v, t, mu, v_inf, log_eta, kappa = (x.cuda() for x in prob)
        q_sq, k_sq = q.pow(2).sum(-1), k.pow(2).sum(-1)
        for cfg in _CONFIGS:
            bm, bn = cfg[:2]
            acc_r, ls_r, ck_r = _reference(q, k, v, t, mu, v_inf, log_eta, kappa, bn)
            acc, ls, ck, _ = dka_fused_forward(q.float(), k.float(), v.float(), t, q_sq, k_sq, mu, v_inf, log_eta,
                                               kappa, config=cfg, checkpoints=True)
            tag = f"N={N} irregular={irregular} reject={reject} cfg={cfg}"
            assert torch.isfinite(acc).all() and torch.isfinite(ls).all(), tag
            err = ((acc.double() - acc_r).abs().max() / acc_r.abs().max().clamp_min(1)).item()
            assert err < 2e-5, (tag, "acc", err)
            assert (ls.double() - ls_r).abs().max().item() < 2e-5, (tag, "log_sig")
            # checkpoints: the variance entering each key tile up to the row's own (the reference's, per row block
            # of bm = bn rows: tiles j0 < i1 of that block)
            for bi, starts in enumerate(ck_r):
                i0, i1 = bi * bn, min(bi * bn + bn, N)
                for ti, sig in enumerate(starts):
                    got = ck[:, :, i0:i1, ti].reshape(-1, i1 - i0).double()
                    rows = torch.arange(i0, i1, device=got.device)
                    own = rows >= ti * bn                        # tiles up to the row's own
                    d = (got - sig)[:, own].abs().max().item() if own.any() else 0.0
                    assert d < 2e-5 * max(1.0, sig.abs().max().item()), (tag, "ckpt", bi, ti, d)


def test_triton_forward_bf16():
    """bf16 q, k, v: finite, and close to the float32 kernel (the gains and scans are float32 either way)."""
    if not torch.cuda.is_available():
        print("  (no GPU, skipped)")
        return
    from dka.fused_dka import dka_fused_forward
    prob = _gpu_problem(2, 4, 512, 32, 32, seed=3)
    q, k, v, t, mu, v_inf, log_eta, kappa = (x.cuda() for x in prob)
    q, k, v = q.float() * 0.3, k.float() * 0.3, v.float()
    q_sq, k_sq = q.pow(2).sum(-1), k.pow(2).sum(-1)
    acc32, ls32 = dka_fused_forward(q, k, v, t, q_sq, k_sq, mu, v_inf, log_eta, kappa)
    acc16, ls16 = dka_fused_forward(q.bfloat16(), k.bfloat16(), v.bfloat16(), t, q_sq, k_sq, mu, v_inf, log_eta, kappa)
    assert torch.isfinite(acc16).all() and torch.isfinite(ls16).all()
    rel = ((acc16 - acc32).norm() / acc32.norm()).item()
    print(f"  bf16 relative error of acc {rel:.2e}, log_sig max error {(ls16 - ls32).abs().max().item():.2e}")
    assert rel < 3e-2


def test_triton_backward():
    """The Triton backward (float32, IEEE products) equals the blocked reference's gradients (float64) for q, k, v and
    the four per-head constants, with both upstream gradients, for every backward row block over each forward tile
    width, N that is and is not a multiple of the tiles, regular and irregular positions, and rejected keys. The mu
    gradient is checked to within 5e-5 of the v_inf gradient's scale as well: through log Sigma it is a difference of
    terms of that scale (Sigma^- - v_inf), near zero when most keys are rejected (the variance stays at v_inf), so
    float32 resolves it only to ~1e-5 of that scale (mu is fixed in every preset)."""
    if not torch.cuda.is_available():
        print("  (no GPU, skipped)")
        return
    from dka.fused_dka import dka_fused_forward, dka_fused_backward, _BWD_CONFIGS
    for N, irregular, reject in ((64, True, False), (100, False, False), (257, True, False), (130, True, True)):
        prob = _gpu_problem(2, 5, N, 16, 16, seed=N + 1, irregular=irregular, reject=reject)   # (tl.dot: K >= 16)
        q, k, v, t, mu, v_inf, log_eta, kappa = (x.cuda() for x in prob)
        g = torch.Generator(device="cuda").manual_seed(N)
        dacc = torch.randn(2, 5, N, 16, device="cuda", dtype=F64, generator=g)
        dls = torch.randn(2, 5, N, device="cuda", dtype=F64, generator=g)
        # the reference: autograd through BlockedDKA (its hand-written backward), on [B H, ...] inputs
        B, H_ = 2, 5
        leaves = [x.clone().requires_grad_() for x in (q, k, v, mu, v_inf, log_eta, kappa)]
        lq, lk, lv, lmu, lvi, le, lka = leaves
        per = lambda x: x[None].expand(B, H_).reshape(B * H_)
        acc_r, ls_r = BlockedDKA.apply(lq.reshape(B * H_, N, -1), lk.reshape(B * H_, N, -1), lv.reshape(B * H_, N, -1),
                                       t[:, None].expand(B, H_, N).reshape(B * H_, N), per(lmu), per(lvi), per(le),
                                       per(lka), 16, 16)
        loss = (acc_r * dacc.reshape(B * H_, N, -1)).sum() + (ls_r * dls.reshape(B * H_, N)).sum()
        ref = torch.autograd.grad(loss, leaves)
        names = ("q", "k", "v", "mu", "v_inf", "log_eta_sq", "kappa")
        for bn in (16, 32):
            acc, ls, ck, _ = dka_fused_forward(q.float(), k.float(), v.float(), t, q.float().pow(2).sum(-1),
                                               k.float().pow(2).sum(-1), mu, v_inf, log_eta, kappa,
                                               config=(max(bn, 32), bn, 4, 2), checkpoints=True)
            for cfg in _BWD_CONFIGS:
                if cfg[0] % bn:
                    continue
                got = dka_fused_backward(q.float(), k.float(), v.float(), t, q.float().pow(2).sum(-1),
                                         k.float().pow(2).sum(-1), mu, v_inf, log_eta, kappa, acc, ck, dacc.float(),
                                         dls.float(), bn, config=cfg)
                tag = f"N={N} irregular={irregular} reject={reject} bn={bn} cfg={cfg}"
                for name, a_, b_ in zip(names, got, ref):
                    scale = b_.abs().max().clamp_min(1e-3)
                    if name == "mu":
                        scale = torch.maximum(scale, 0.1 * ref[4].abs().max())
                    err = ((a_.double() - b_).abs().max() / scale).item()
                    assert err < 5e-4, (tag, name, err)


def test_triton_layer():
    """The lean DKA layer through the fused kernel (kernel="triton") equals the explicit layer in float32: output and
    the gradients of every parameter, with regular and irregular positions."""
    if not torch.cuda.is_available():
        print("  (no GPU, skipped)")
        return
    import dataclasses
    for irregular in (False, True):
        ref = lean_layer(seed=12, mu=(0.05, 0.3, 1.0), head_dim=8).float().cuda()
        fused = MultiheadIsotropicDKA(dataclasses.replace(ref.config, kernel="triton")).float().cuda()
        fused.load_state_dict(ref.state_dict())
        g = torch.Generator().manual_seed(13)
        x = torch.randn(2, 200, D_MODEL, generator=g).cuda()
        t = torch.cumsum(0.4 + torch.rand(2, 200, generator=g), 1).cuda() if irregular else None
        w = torch.randn(2, 200, D_MODEL, generator=g).cuda()
        outs, grads = [], []
        for layer in (ref, fused):
            layer.zero_grad()
            out, _ = layer(x, t_measure=t)
            (out * w).sum().backward()
            outs.append(out.detach())
            grads.append({n: p.grad.clone() for n, p in layer.named_parameters() if p.grad is not None})
        close(outs[1], outs[0], 2e-4)
        assert set(grads[0]) == set(grads[1])
        for n in grads[0]:
            close(grads[1][n], grads[0][n], 2e-3)


def test_triton_layer_key_noise():
    """Content-dependent noise (key_noise, ablation C3) through the fused kernel equals the explicit layer in float32:
    output and the gradients of every parameter (the noise projection's included), token and magnitude noise, regular
    and irregular positions, with a moderate and a wide spread of eta_j^2 (the latter reaching the log R clamp)."""
    if not torch.cuda.is_available():
        print("  (no GPU, skipped)")
        return
    import dataclasses
    for key_noise, spread in (("token", 0.5), ("token", 3.0), ("magnitude", 1.0)):
        for irregular in (False, True):
            ref = lean_layer(seed=14, mu=(0.05, 0.3, 1.0), head_dim=8, key_noise=key_noise).float()
            with torch.no_grad():                    # eta_j^2 off its init: every key's noise differs
                if ref.key_noise_proj is not None:
                    ref.key_noise_proj.weight.normal_(0, spread / D_MODEL ** 0.5)
                else:
                    ref.key_noise_b.normal_(0, spread)
            ref = ref.cuda()
            fused = MultiheadIsotropicDKA(dataclasses.replace(ref.config, kernel="triton")).float().cuda()
            fused.load_state_dict(ref.state_dict())
            g = torch.Generator().manual_seed(15)
            x = torch.randn(2, 200, D_MODEL, generator=g).cuda()
            t = torch.cumsum(0.4 + torch.rand(2, 200, generator=g), 1).cuda() if irregular else None
            w = torch.randn(2, 200, D_MODEL, generator=g).cuda()
            outs, grads = [], []
            for layer in (ref, fused):
                layer.zero_grad()
                out, _ = layer(x, t_measure=t)
                (out * w).sum().backward()
                outs.append(out.detach())
                grads.append({n: p.grad.clone() for n, p in layer.named_parameters() if p.grad is not None})
            tag = (key_noise, spread, irregular)
            close(outs[1], outs[0], 2e-4)
            assert set(grads[0]) == set(grads[1]), tag
            assert any("key_noise" in n for n in grads[0]), tag
            for n in grads[0]:
                close(grads[1][n], grads[0][n], 2e-3)


def test_triton_layer_value_rotation():
    """value_rotation = 0.5 through the fused kernel equals the explicit layer in float32: output and every parameter
    gradient, regular and irregular positions."""
    if not torch.cuda.is_available():
        print("  (no GPU, skipped)")
        return
    import dataclasses
    for irregular in (False, True):
        ref = lean_layer(seed=16, mu=(0.05, 0.3, 1.0), head_dim=8, value_rotation=0.5).float().cuda()
        fused = MultiheadIsotropicDKA(dataclasses.replace(ref.config, kernel="triton")).float().cuda()
        fused.load_state_dict(ref.state_dict())
        g = torch.Generator().manual_seed(17)
        x = torch.randn(2, 200, D_MODEL, generator=g).cuda()
        t = torch.cumsum(0.4 + torch.rand(2, 200, generator=g), 1).cuda() if irregular else None
        w = torch.randn(2, 200, D_MODEL, generator=g).cuda()
        outs, grads = [], []
        for layer in (ref, fused):
            layer.zero_grad()
            out, _ = layer(x, t_measure=t)
            (out * w).sum().backward()
            outs.append(out.detach())
            grads.append({n: p.grad.clone() for n, p in layer.named_parameters() if p.grad is not None})
        close(outs[1], outs[0], 2e-4)
        for n in grads[0]:
            close(grads[1][n], grads[0][n], 2e-3)


def test_triton_training():
    """A small lean-DKA language model trains the same for 60 Adam steps through the explicit layer and the fused
    kernel (float32): the loss curves agree to 1e-3."""
    if not torch.cuda.is_available():
        print("  (no GPU, skipped)")
        return
    from dka.training.presets import make_args, build_language_model
    losses = {}
    for kernel in ("explicit", "triton"):
        torch.manual_seed(0)
        args = make_args("K3.lean", d_e=64, d_k_total=64, d_v_total=64, n_heads=4, num_blocks=2, vocab_size=97,
                         dka_kernel=kernel)
        lm = build_language_model(args).cuda()
        opt = torch.optim.Adam(lm.parameters(), lr=3e-3)
        g = torch.Generator().manual_seed(1)
        losses[kernel] = []
        for _ in range(60):
            ids = torch.randint(0, 97, (4, 128), generator=g).cuda()
            loss, _ = lm.loss(ids, ids, causal=True)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses[kernel].append(loss.item())
    a, b = torch.tensor(losses["explicit"]), torch.tensor(losses["triton"])
    print(f"  loss at steps 1 / 30 / 60: explicit {a[0]:.4f} {a[29]:.4f} {a[-1]:.4f}, "
          f"triton {b[0]:.4f} {b[29]:.4f} {b[-1]:.4f}")
    assert ((a - b).abs() / a).max() < 1e-3, (a - b).abs().max()

def test_triton_window():
    """Per-head windows (config.window): the reference DKA (rare relevance) through the fused kernel equals the explicit
    layer with the same windows in float32, output and every gradient, with regular and irregular times, for windows
    shorter than the sequence (window_horizons 2: every head skips and masks tiles), and with the forward's and the
    backward's row blocks of different sizes (the backward then visits tiles the forward skipped for some rows)."""
    if not torch.cuda.is_available():
        print("  (no GPU, skipped)")
        return
    import dataclasses
    import dka.fused_dka as fd
    from dka.training.presets import make_args, build_backbone
    small = dict(d_e=64, d_k_total=64, d_v_total=64, n_heads=4, num_blocks=1)
    torch.manual_seed(0)
    bb = build_backbone(make_args("K3.ref", device="cuda", dka_kernel="explicit", **small)).float().cuda()
    lay = next(m for m in bb.modules() if isinstance(m, MultiheadIsotropicDKA))
    ref = MultiheadIsotropicDKA(dataclasses.replace(lay.config, window=True, window_horizons=2.0)).float().cuda()
    ref.load_state_dict(lay.state_dict())
    fused = MultiheadIsotropicDKA(dataclasses.replace(ref.config, kernel="triton")).float().cuda()
    fused.load_state_dict(ref.state_dict())
    g = torch.Generator().manual_seed(21)
    x = torch.randn(2, 300, 64, generator=g).cuda()
    w = torch.randn(2, 300, 64, generator=g).cuda()
    fwd_cfgs, bwd_cfgs = list(fd._CONFIGS), list(fd._BWD_CONFIGS)
    try:
        for irregular in (False, True):
            t = torch.cumsum(0.4 + torch.rand(2, 300, generator=g), 1).cuda() if irregular else None
            outs, grads = [], []
            for layer in (ref, fused):
                layer.zero_grad()
                out, _ = layer(x, t_measure=t)
                (out * w).sum().backward()
                outs.append(out.detach())
                grads.append({n: p.grad.clone() for n, p in layer.named_parameters() if p.grad is not None})
            close(outs[1], outs[0], 2e-4)
            for n in grads[0]:
                close(grads[1][n], grads[0][n], 2e-3)
            for fcfg, bcfg in (((32, 32, 4, 2), (128, 8, 2)), ((128, 32, 8, 2), (32, 4, 2))):
                fd._CONFIGS[:], fd._BWD_CONFIGS[:] = [fcfg], [bcfg]
                fd._TUNED.clear()
                fd._BWD_TUNED.clear()
                fused.zero_grad()
                out, _ = fused(x, t_measure=t)
                (out * w).sum().backward()
                close(out.detach(), outs[0], 2e-4)
                for n, p in fused.named_parameters():
                    if p.grad is not None:
                        close(p.grad, grads[0][n], 2e-3)
                fd._CONFIGS[:], fd._BWD_CONFIGS[:] = fwd_cfgs, bwd_cfgs
                fd._TUNED.clear()
                fd._BWD_TUNED.clear()
    finally:
        fd._CONFIGS[:], fd._BWD_CONFIGS[:] = fwd_cfgs, bwd_cfgs
        fd._TUNED.clear()
        fd._BWD_TUNED.clear()


def test_triton_rel_gains_at_one():
    """The rare relevance with a huge prior (zeta = 40: R = eta^2 e^-40, so K rounds to 1) through every forward tile
    configuration, in bf16 with gradients (the setting of K3.ref.sm's NaN at 128-row tiles, 2026-12-20): output and
    gradients finite, and the output close to the explicit layer's in float32 (1 - K floored at 2^-60: the key resets
    the row, the exact filter's limit)."""
    if not torch.cuda.is_available():
        print("  (no GPU, skipped)")
        return
    import dka.fused_dka as fd
    from dka.training.presets import make_args, build_backbone
    small = dict(d_e=64, d_k_total=64, d_v_total=64, n_heads=4, num_blocks=1)
    torch.manual_seed(0)
    ref = build_backbone(make_args("K3.ref", device="cuda", dka_kernel="explicit", **small)).cuda()
    fused = build_backbone(make_args("K3.ref", device="cuda", **small)).cuda()
    for m in (ref, fused):
        for n, p in m.named_parameters():
            if n.endswith("attn.zeta"):
                p.data.fill_(40.0)
    fused.load_state_dict(ref.state_dict())
    x = torch.randn(2, 300, 64, device="cuda")
    want, _ = ref(x)
    configs = list(fd._CONFIGS)
    try:
        for cfg in configs:
            fd._CONFIGS[:] = [cfg]
            fd._TUNED.clear()
            fd._BWD_TUNED.clear()
            fused.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out, _ = fused(x)
            out.float().square().sum().backward()
            assert torch.isfinite(out).all(), cfg
            assert all(torch.isfinite(p.grad).all() for p in fused.parameters() if p.grad is not None), cfg
            err = ((out.float() - want).abs().max() / want.abs().max()).item()
            assert err < 3e-2, (cfg, err)
    finally:
        fd._CONFIGS[:] = configs
        fd._TUNED.clear()
        fd._BWD_TUNED.clear()


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"[pass]  {name}")
            except Exception as e:
                failed += 1
                print(f"[FAIL]  {name}: {type(e).__name__}: {e}")
    print(f"\n{failed} failing test(s)")
    sys.exit(1 if failed else 0)

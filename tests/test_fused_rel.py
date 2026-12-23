"""
Checks of the fused kernels for the thread model's relevance (sigmoid and rare-relevance limit, lag-dependent variance):
DKA-C's (dka/fused_rel.py) and its specification (dka/fused_rel_reference.py), and exact DKA's (the REL mode of
dka/fused_dka.py). On the CPU: the hand-derived backward against autograd and the specification's logits against the
layer's. On a GPU: the Triton forward and backward against the specification, and both layers' fused kernel against
their explicit kernel.

    python tests/test_fused_rel.py
"""

import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from dka.fused_rel_reference import rel_forward, rel_backward, _pairs

F64 = torch.float64
NAMES = ("q", "k", "v", "mu", "v_inf", "eta", "beta", "c", "b", "z")
GRAD_INPUTS = (0, 1, 2, 4, 5, 6, 7, 8, 9, 10)                  # the inputs with a gradient (not t)


def close(a, b, tol, what=""):
    err = (a - b).abs().max().item()
    scale = b.abs().max().item()
    assert err <= tol * max(1.0, scale), f"{what}: max abs error {err:.3e} > {tol:.1e} (scale {scale:.2e})"


def problem(B=2, H=3, N=9, D2=8, DV=8, dtype=F64, device="cpu", irregular=True, seed=0):
    """Random inputs of the kernel: (q, k, v, t, mu, v_inf, eta, beta, c, b, z)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=F64)
    u = lambda *s: torch.rand(*s, generator=g, dtype=F64)
    q, k, v = r(B, H, N, D2), r(B, H, N, D2), r(B, H, N, DV)
    t = (torch.cumsum(0.4 + u(B, N), 1) if irregular else torch.arange(N, dtype=F64)[None])
    mu, v_inf = 0.05 + 0.6 * u(H), 0.3 + 2 * u(H)
    eta = 0.2 + u(B, H, N)
    beta = 0.5 + u(H)
    c = beta / D2
    b, z = 0.3 * r(B, H, N), r(B, H, N)
    return tuple(x.to(device=device, dtype=dtype) for x in (q, k, v, t, mu, v_inf, eta, beta, c, b, z))


def test_backward_matches_autograd():
    """The specification's hand-derived gradients equal autograd's: sigmoid and rare limit, causal and not, regular
    and irregular times."""
    for sigmoid in (True, False):
        for causal in (True, False):
            for irregular in (True, False):
                x = [y.clone().requires_grad_(i != 3) for i, y in enumerate(problem(irregular=irregular))]
                o1, lse1, lse2 = rel_forward(*x, causal=causal, sigmoid=sigmoid)
                g = torch.Generator().manual_seed(5)
                do, dl1, dl2 = (torch.randn(y.shape, generator=g, dtype=F64) for y in (o1, lse1, lse2))
                ((o1 * do).sum() + (lse1 * dl1).sum() + (lse2 * dl2).sum()).backward()
                mine = rel_backward(*[y.detach() for y in x], o1.detach(), lse1.detach(), lse2.detach(), do, dl1,
                                    dl2, causal=causal, sigmoid=sigmoid)
                for name, got, i in zip(NAMES, mine, GRAD_INPUTS):
                    close(got, x[i].grad, 1e-10, f"d{name} (sigmoid={sigmoid}, causal={causal}, irr={irregular})")


def test_spec_matches_layer_logits():
    """The specification's logits are the explicit layer's: w = L + log E with L = -log Sigma_n + log w_ij, for the
    relevance and its rare limit, with b_j the key-only part and z_i = zeta_i."""
    from dka.kernels import relevance_log_weight
    q, k, v, t, mu, v_inf, eta, beta, c, b, z = problem()
    B, H, N, D2 = q.shape
    s_inf = v_inf[None, :, None] + eta                                             # [B, H, N]
    k_sq = (k * k).sum(-1)
    b = beta[None, :, None] * (k_sq / (D2 * s_inf) + torch.log(s_inf))
    lag = (t[:, :, None] - t[:, None, :]).clamp(min=0)[..., None]                  # the layer's layout [B, nq, N, H]
    E = torch.exp(-mu * lag)
    Sigma = v_inf * (1 - E * E) + eta.transpose(1, 2)[:, None]
    R_sq = (k_sq.transpose(1, 2)[:, None] + E * E * (q * q).sum(-1).transpose(1, 2)[:, :, None]
            - 2 * E * torch.einsum("bhid,bhjd->bijh", q, k))
    keep = torch.ones(N, N, dtype=torch.bool).tril()[None, :, :, None].expand_as(R_sq)
    for sigmoid in (True, False):
        w = _pairs(q, k, t, mu, v_inf, eta, beta, c, b, z, True, sigmoid)[0]
        log_w = relevance_log_weight(R_sq, k_sq.transpose(1, 2)[:, None], Sigma, s_inf.transpose(1, 2)[:, None], D2,
                                     z.transpose(1, 2)[:, :, None, :], beta, rare=not sigmoid)
        L = -torch.log(Sigma) + log_w + torch.log(E)
        close(w.permute(0, 2, 3, 1)[keep], L[keep], 1e-12, f"logits (sigmoid={sigmoid})")


# ---------------------------------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------------------------------

def _gpu():
    return torch.cuda.is_available()


def test_triton_forward_backward_gpu():
    """DKA-C's Triton forward and backward equal the specification (float32; sigmoid and rare limit, causal and not,
    N not a multiple of the block, irregular times)."""
    if not _gpu():
        print("        (skipped: no GPU)")
        return
    from dka.fused_rel import rel_forward_triton, rel_backward_triton
    for sigmoid in (True, False):
        for causal in (True, False):
            for N in (37, 128):
                x = problem(B=2, H=3, N=N, D2=32, DV=32, dtype=torch.float32, device="cuda")
                ref = rel_forward(*[y.double() for y in x], causal=causal, sigmoid=sigmoid)
                got = rel_forward_triton(*x, causal=causal, sigmoid=sigmoid)
                tag = f"(sigmoid={sigmoid}, causal={causal}, N={N})"
                for name, g_, r_ in zip(("o1", "lse1", "lse2"), got, ref):
                    close(g_.double(), r_, 2e-4, f"{name} {tag}")
                gen = torch.Generator(device="cpu").manual_seed(1)
                do, dl1, dl2 = (torch.randn(y.shape, generator=gen).cuda() for y in ref)
                ref_g = rel_backward(*[y.double() for y in x], *ref, do.double(), dl1.double(), dl2.double(),
                                     causal=causal, sigmoid=sigmoid)
                got_g = rel_backward_triton(*x, *got, do, dl1, dl2, causal=causal, sigmoid=sigmoid)
                for name, g_, r_ in zip(NAMES, got_g, ref_g):
                    close(g_.double(), r_, 2e-3, f"d{name} {tag}")


def _layer_check(layer_cls, cfg_cls, weights, extra=()):
    torch.manual_seed(0)
    for weight in weights:
        for kw in (dict(), dict(relevance_prior="query"), dict(key_noise="token", obs_gain="free"),
                   dict(obs_gain="tied", relevance_prior="query", learn_value_rotation=True)) + extra:
            cfg = dict(d_model=64, n_heads=4, head_dim=16, weight=weight, robust_weight=False, temperature=True, **kw)
            ex = layer_cls(cfg_cls(**cfg)).cuda()
            tr = layer_cls(cfg_cls(**dict(cfg, kernel="triton"))).cuda()
            with torch.no_grad():
                for prm in ex.parameters():                  # move the scalar maps off their zero initialization
                    if prm.dim() == 2 and prm.abs().max() == 0:
                        prm.normal_(0, 0.05)
                ex.log_tau.normal_(0, 0.3)
            tr.load_state_dict(ex.state_dict())
            x = torch.randn(2, 100, 64, device="cuda")
            t = torch.cumsum(0.5 + torch.rand(2, 100, device="cuda"), 1)
            out_e, out_t = ex(x, t_measure=t)[0], tr(x, t_measure=t)[0]
            close(out_t, out_e, 2e-3, f"output {weight} {kw}")
            out_e.pow(2).sum().backward()
            out_t.pow(2).sum().backward()
            for (name, pe), (_, pt) in zip(ex.named_parameters(), tr.named_parameters()):
                if pe.grad is None:
                    assert pt.grad is None, name
                    continue
                close(pt.grad, pe.grad, 5e-3, f"grad {name} {weight} {kw}")


def test_dkac_layer_triton_matches_explicit_gpu():
    """DKA-C with the relevance (sigmoid) and its rare limit: kernel='triton' gives the explicit kernel's output and
    gradients, with zeta per head or per query, per-key noise, the observation gain and the tied form."""
    if not _gpu():
        print("        (skipped: no GPU)")
        return
    from dka import DKACConfig, MultiheadIsotropicDKAC
    _layer_check(MultiheadIsotropicDKAC, DKACConfig, ("relevance", "rare_relevance"))


def test_dka_layer_triton_matches_explicit_gpu():
    """Exact DKA with the relevance and its rare limit: kernel='triton' (the REL mode of dka/fused_dka.py) gives the
    explicit kernel's output and gradients, as for DKA-C."""
    if not _gpu():
        print("        (skipped: no GPU)")
        return
    from dka import DKAConfig, MultiheadIsotropicDKA
    _layer_check(MultiheadIsotropicDKA, DKAConfig, ("relevance", "rare_relevance"))


def test_windowed_dkac_triton_matches_explicit_gpu():
    """Per-head windows in DKA-C (config.window): the reference DKA-C (rare relevance) through the relevance kernel
    equals the explicit layer with the same windows in float32, output and every gradient, with regular and irregular
    times, windows of 2 horizons over 300 tokens (horizons 1000, 100, 10, 1: three heads skip key blocks), and with
    the forward's, the dK/dV kernel's and the dQ kernel's blocks of different sizes."""
    if not _gpu():
        print("        (skipped: no GPU)")
        return
    import dataclasses
    import dka.fused as fu
    import dka.fused_rel as fr
    from dka import MultiheadIsotropicDKAC
    from dka.training.presets import make_args, build_backbone
    small = dict(d_e=64, d_k_total=64, d_v_total=64, n_heads=4, num_blocks=1)
    torch.manual_seed(0)
    bb = build_backbone(make_args("D3.ref", device="cuda", dka_kernel="explicit", **small)).float().cuda()
    lay = next(m for m in bb.modules() if type(m) is MultiheadIsotropicDKAC)
    ex = MultiheadIsotropicDKAC(dataclasses.replace(lay.config, window=True, window_horizons=2.0)).float().cuda()
    ex.load_state_dict(lay.state_dict())
    tr = MultiheadIsotropicDKAC(dataclasses.replace(ex.config, kernel="triton")).float().cuda()
    tr.load_state_dict(ex.state_dict())
    g = torch.Generator().manual_seed(23)
    x = torch.randn(2, 300, 64, generator=g).cuda()
    w = torch.randn(2, 300, 64, generator=g).cuda()
    fwd, bwd = list(fu._CONFIGS), list(fu._BWD_CONFIGS)
    try:
        for irregular in (False, True):
            t = torch.cumsum(0.4 + torch.rand(2, 300, generator=g), 1).cuda() if irregular else None
            ex.zero_grad()
            out_e, _ = ex(x, t_measure=t)
            (out_e * w).sum().backward()
            grads = {n: p.grad.clone() for n, p in ex.named_parameters() if p.grad is not None}
            for cfgs in ((None, None), ([(32, 32, 4, 2)], [(64, 32, 4, 2), (32, 64, 4, 2)]),
                         ([(64, 16, 4, 2)], [(16, 64, 4, 2), (64, 16, 4, 2)])):
                if cfgs[0] is not None:
                    fu._CONFIGS[:], fu._BWD_CONFIGS[:] = cfgs
                fr._TUNED.clear()
                fr._TUNED_BWD.clear()
                tr.zero_grad()
                out_t, _ = tr(x, t_measure=t)
                (out_t * w).sum().backward()
                close(out_t, out_e, 2e-4, f"output irregular={irregular} {cfgs}")
                for n, p in tr.named_parameters():
                    if p.grad is not None:
                        close(p.grad, grads[n], 2e-3, f"grad {n} irregular={irregular} {cfgs}")
                fu._CONFIGS[:], fu._BWD_CONFIGS[:] = fwd, bwd
    finally:
        fu._CONFIGS[:], fu._BWD_CONFIGS[:] = fwd, bwd
        fr._TUNED.clear()
        fr._TUNED_BWD.clear()


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"[pass]  {name}")
            except Exception as e:
                failed += 1
                print(f"[FAIL]  {name}: {e!r}")
    print(f"\n{failed} failing test(s)")
    sys.exit(1 if failed else 0)

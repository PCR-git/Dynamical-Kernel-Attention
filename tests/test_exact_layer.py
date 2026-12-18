"""
Checks of the DKA attention layer (dka/dka_attention.py): against the literal reference (dka/dka_reference.py),
its relation to the DKA-C layer, configuration checks, gradients and numerics.

    python tests/test_exact_layer.py
"""

import math
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from dka import DKACConfig, DKAConfig, MultiheadIsotropicDKAC, MultiheadIsotropicDKA
from dka.kernels import rotate, rotation_angles
from dka import dka_reference as ref

C128, F64 = torch.complex128, torch.float64
D_MODEL, H, D = 12, 3, 4


def close(a, b, tol):
    a, b = (x if torch.is_tensor(x) else torch.tensor(x, dtype=F64) for x in (a, b))
    err = (a - b).abs().max().item()
    assert err <= tol, f"max abs error {err:.3e} > {tol:.1e}"


def cplx(x):
    return torch.complex(x[..., 0], x[..., 1])


def make_layer(seed=0, mu=(0.08, 0.3, 0.7), **kw):
    """A float64 DKA layer with randomized per-head parameters (so that no default value hides a mistake)."""
    torch.manual_seed(seed)
    layer = MultiheadIsotropicDKA(DKAConfig(d_model=D_MODEL, n_heads=H, head_dim=D, **kw)).double()
    g = torch.Generator().manual_seed(seed + 100)
    rnd = lambda lo, hi: lo + (hi - lo) * torch.rand(H, generator=g, dtype=F64)
    with torch.no_grad():
        layer.mu.copy_(torch.tensor(mu, dtype=F64))
        layer.omega.copy_(torch.rand(H, D // 2, generator=g, dtype=F64) * 1.5)
        layer.sigma_raw.copy_(rnd(-1.5, 1.0))
        layer.eta_raw.copy_(rnd(-1.0, 1.0))
        layer.nu_raw.copy_(rnd(-1.0, 1.5))
        if layer.config.prior == "tokens":
            layer.log_c.copy_(rnd(-2.0, 1.0))
        elif layer.config.prior == "direct":
            layer.gamma_raw.copy_(rnd(-0.5, 1.5))
        if layer.log_tau is not None:
            layer.log_tau.copy_(rnd(-0.5, 0.8))
    return layer


def inputs(B=2, N=7, seed=1, irregular=True):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, N, D_MODEL, generator=g, dtype=F64)
    t = torch.cumsum(0.4 + torch.rand(B, N, generator=g, dtype=F64), 1) if irregular else None
    return x, t


def head_params(layer, h):
    """The reference's parameters for head h of the layer."""
    p = layer.sde_params()
    mu = p["mu"][h].item()
    return dict(mu=mu, omega=p["omega"][h], var=p["sigma_sq"][h].item() / (2 * mu), eta_sq=p["eta_sq"][h].item(),
                gamma_sq=math.exp(-p["log_prior_precision"][h].item()), nu=p["nu"][h].item(),
                tau=1.0 if layer.log_tau is None else math.exp(layer.log_tau[h].item()),
                flat=layer.config.flat_precision, robust=layer.config.robust_weight)


# ---------------------------------------------------------------------------------------------------

def test_matches_reference():
    """dV of the layer equals the reference's update per head (scores, filter and proximal step), for both exact
    recursions, both priors, the temperature and irregular times."""
    for kw in (dict(), dict(variance="loop"), dict(prior="direct"), dict(temperature=True, chunk=3),
               dict(process_noise="steady_state", chunk=2),
               dict(temperature=True, flat_precision=True, robust_weight=False),      # lean
               dict(temperature=True, robust_weight=False), dict(flat_precision=True, variance="loop")):
        layer = make_layer(**kw)
        x, t = inputs()
        _, meta = layer(x, t_measure=t, return_metadata=True)
        Xq, Xk, Xv = (cplx(layer._project_in(W, x)) for W in (layer.W_q, layer.W_k, layer.W_v))
        for b in range(x.shape[0]):
            for h in range(H):
                r = ref.dka_update(Xq[b, :, h], Xk[b, :, h], Xv[b, :, h], t[b], head_params(layer, h))
                close(cplx(meta["dV"][b, :, h]), r["dV"], 1e-10)
                close(torch.exp(meta["log_evidence"][b, :, h]), r["J"], 1e-10)


def test_observation_variant_matches_reference():
    """The observation variant (Section 3.6) equals the reference's: the anchor is the row's last observation."""
    for kw in (dict(anchor="observation"), dict(anchor="observation", variance="loop", temperature=True)):
        layer = make_layer(**kw)
        x, t = inputs()
        _, meta = layer(x, t_measure=t, return_metadata=True)
        Xq, Xk, Xv = (cplx(layer._project_in(W, x)) for W in (layer.W_q, layer.W_k, layer.W_v))
        for b in range(x.shape[0]):
            for h in range(H):
                r = ref.dka_observation_update(Xq[b, :, h], Xk[b, :, h], Xv[b, :, h], t[b], head_params(layer, h))
                close(cplx(meta["dV"][b, :, h]), r["dV"], 1e-10)


def test_regular_positions():
    """t_measure=None means positions 0..N-1."""
    layer = make_layer()
    x, _ = inputs()
    t = torch.arange(x.shape[1], dtype=F64)[None].expand(x.shape[0], -1)
    close(layer(x)[0], layer(x, t_measure=t)[0], 1e-12)


def test_frozen_variance_runs():
    """The frozen variant runs, differs from the exact layer, and its step lies in (0, 1)."""
    exact, frozen = make_layer(), make_layer(variance="frozen")
    x, t = inputs()
    a, _ = exact(x, t_measure=t)
    b, meta = frozen(x, t_measure=t, return_metadata=True)
    assert (a - b).abs().max() > 1e-6
    assert ((meta["step"] > 0) & (meta["step"] < 1)).all()


def test_adjoint_matches_chunked():
    """variance="adjoint" gives the chunked layer's output and the same gradient for every parameter and the
    input, for both anchors, with irregular and regular positions."""
    for anchor in ("proximal", "observation"):
        for irregular in (True, False):
            x, t = inputs(N=11, irregular=irregular)
            res = {}
            for variance in ("chunked", "adjoint"):
                layer = make_layer(temperature=True, anchor=anchor, variance=variance, chunk=4)
                xx = x.clone().requires_grad_()
                out, _ = layer(xx, t_measure=t)
                out.pow(2).sum().backward()
                res[variance] = [out, xx.grad] + [p.grad for _, p in sorted(layer.named_parameters())]
            for a, b in zip(res["chunked"], res["adjoint"]):
                close(a, b, 1e-9 * (1 + a.abs().max().item()))


def test_output_projection_and_metadata():
    """out = W_o dV; dV = sum_j attn Phi+ V~_j - step V; step + null share = 1; posterior variance = 1/(gamma^-2 + S)."""
    layer = make_layer()
    x, t = inputs()
    out, meta = layer(x, t_measure=t, return_metadata=True)
    B, N = x.shape[:2]
    close(out, layer.W_o(meta["dV"].permute(0, 1, 4, 2, 3).reshape(B, N, -1)), 1e-12)
    cos, sin = rotation_angles(layer.sde_params()["omega"], t)
    V = layer._project_in(layer.W_v, x)
    agg = rotate(torch.einsum("bijh,bjhdc->bihdc", meta["attn_mat"], rotate(V, cos, -sin)), cos, sin)
    close(meta["dV"], agg - meta["step"][..., None, None] * V, 1e-12)
    close(meta["step"] + meta["null_share"], 1.0, 1e-12)
    prior_precision = torch.exp(layer.sde_params()["log_prior_precision"])
    close(meta["posterior_var"], 1 / (prior_precision + torch.exp(meta["log_evidence"])), 1e-10)


def test_shares_dka_parameters():
    """DKA has exactly DKA-C's parameters: a DKA-C checkpoint loads into a DKA layer (strict), and with one token
    (the query's own, lag 0) the two layers give the same output."""
    cfg = dict(d_model=D_MODEL, n_heads=H, head_dim=D, temperature=True)
    torch.manual_seed(3)
    dkac = MultiheadIsotropicDKAC(DKACConfig(**cfg)).double()
    dka = MultiheadIsotropicDKA(DKAConfig(**cfg)).double()
    dka.load_state_dict(dkac.state_dict(), strict=True)
    x, _ = inputs(N=1)
    close(dka(x)[0], dkac(x)[0], 1e-12)
    x, _ = inputs(N=6)
    assert (dka(x)[0] - dkac(x)[0]).abs().max() > 1e-6


def test_one_agreeing_token_takes_the_prior_step():
    """With prior="tokens", one fully agreeing token (the self-pair with W_k = W_q) takes the step 1 / (1 + c_h),
    as in DKA-C: gamma^-2 = c_h / eta^2 and the token's information is 1 / eta^2."""
    layer = make_layer()
    with torch.no_grad():
        layer.W_k.load_state_dict(layer.W_q.state_dict())
    _, meta = layer(inputs(N=1)[0], return_metadata=True)
    close(meta["step"], (1 / (1 + torch.exp(layer.log_c))).expand_as(meta["step"]), 1e-12)


def test_config_checks():
    """DKA rejects the DKA-C-only options, zero-decay heads and non-causal use; it accepts content-dependent noise (C3)
    with the explicit and the fused kernel."""
    base = dict(d_model=D_MODEL, n_heads=H, head_dim=D)
    DKAConfig(**base, key_noise="token")
    DKAConfig(**base, key_noise="token", kernel="triton", flat_precision=True, robust_weight=False)
    for bad in (dict(zero_decay_frac=0.25), dict(inflation=0.3), dict(saturation=1.0), dict(prior="window"),
                dict(anchor="observation", prior="none"), dict(variance="scan"), dict(chunk=0),
                dict(static_heads=1), dict(kernel="flex"), dict(anchor="observation", flat_precision=True),
                dict(flat_precision=True, robust_weight=False, temperature=True, lean_params=True),
                dict(residual="dot"), dict(clock="shared"), dict(far_evidence=True),
                dict(anchor="observation", output="estimate")):
        try:
            DKAConfig(**base, **bad)
        except ValueError:
            continue
        raise AssertionError(f"DKAConfig accepted {bad}")
    try:
        MultiheadIsotropicDKA(DKACConfig(**base))
        raise AssertionError("accepted a DKACConfig")
    except TypeError:
        pass
    try:
        make_layer()(inputs()[0], causal=False)
        raise AssertionError("accepted causal=False")
    except ValueError:
        pass


def test_step_gain_and_output():
    """As in DKA-C: the step gain alpha_h scales dV before W_o, and output="estimate" returns W_o (V + dV)."""
    x, t = inputs()
    base = make_layer(seed=5, temperature=True)
    gain = make_layer(seed=5, temperature=True, step_gain=True)
    est = make_layer(seed=5, temperature=True, output="estimate")
    with torch.no_grad():
        gain.step_gain.copy_(torch.tensor([0.5, 2.0, -1.0], dtype=F64))
    _, m0 = base(x, t_measure=t, return_metadata=True)
    dV = m0["dV"]
    proj = lambda layer, X: layer.W_o(X.permute(0, 1, 4, 2, 3).reshape(X.shape[0], X.shape[1], -1))
    close(gain(x, t_measure=t)[0], proj(gain, dV * gain.step_gain[:, None, None]), 1e-12)
    V = base._project_in(base.W_v, x)
    close(est(x, t_measure=t)[0], proj(est, dV + V), 1e-12)


def test_query_blocks():
    """With query_chunk (evaluation), rows i0..i1-1 over the keys before i1 give the same output as all rows at
    once, for every row recursion and the observation variant, with blocks that do and do not divide N."""
    x, t = inputs(N=11)
    for kw in (dict(), dict(variance="loop"), dict(variance="adjoint"), dict(variance="frozen"),
               dict(anchor="observation"), dict(chunk=3), dict(flat_precision=True, robust_weight=False)):
        layer = make_layer(seed=6, temperature=True, **kw)
        with torch.no_grad():
            full = layer(x, t_measure=t)[0]
            for qc in (4, 5):
                layer.query_chunk = qc
                close(layer(x, t_measure=t)[0], full, 1e-12)
            layer.query_chunk = None


def test_gradients_reach_every_parameter():
    """The loss is differentiable with finite, nonzero gradients for every learned parameter."""
    for kw in (dict(temperature=True), dict(temperature=True, anchor="observation"), dict(variance="frozen"),
               dict(temperature=True, variance="adjoint"), dict(temperature=True, step_gain=True),
               dict(temperature=True, flat_precision=True, robust_weight=False, variance="adjoint"),
               dict(temperature=True, key_noise="token"), dict(key_noise="token", variance="frozen"),
               dict(temperature=True, flat_precision=True, robust_weight=False, key_noise="magnitude")):
        layer = make_layer(**kw)
        if layer.key_noise_proj is not None:        # (zero weights: a gradient for w needs u to move off its init)
            with torch.no_grad():
                layer.key_noise_proj.weight.normal_(0, 0.3)
        x, t = inputs()
        out, _ = layer(x, t_measure=t)
        out.pow(2).sum().backward()
        for name, prm in layer.named_parameters():
            assert prm.grad is not None and torch.isfinite(prm.grad).all(), name
            assert prm.grad.abs().max() > 0, name


def test_value_rotation():
    """value_rotation gamma in DKA: gamma = 1 is the default layer, gamma = 0 the layer without value rotation, and
    in between the output depends on the times only through lags (a common shift of every time changes nothing) and
    differs from both ends; in the exact and the frozen recursion."""
    x, t = inputs(N=9, seed=3)
    for kw in (dict(temperature=True), dict(variance="frozen")):
        full = make_layer(seed=2, **kw)
        none, half = make_layer(seed=2, rotate_values=False, **kw), make_layer(seed=2, value_rotation=0.5, **kw)
        g1, g0 = make_layer(seed=2, value_rotation=1.0, **kw), make_layer(seed=2, value_rotation=0.0, **kw)
        for m in (none, half, g1, g0):
            m.load_state_dict(full.state_dict())
        close(g1(x, t_measure=t)[0], full(x, t_measure=t)[0], 1e-12)
        close(g0(x, t_measure=t)[0], none(x, t_measure=t)[0], 1e-12)
        out = half(x, t_measure=t)[0]
        close(half(x, t_measure=t + 37.25)[0], out, 1e-10)
        assert (out - full(x, t_measure=t)[0]).abs().max() > 1e-4
        assert (out - none(x, t_measure=t)[0]).abs().max() > 1e-4


def test_key_noise_reduces_to_parent():
    """C3 with every eta_j^2 equal to the head's eta^2 is the parent layer, for every row recursion, with and without
    flat precision (the per-key path through the test, R_ij and the frozen filter)."""
    x, t = inputs(N=9, seed=7)
    for kw in (dict(temperature=True), dict(variance="loop"), dict(variance="frozen"), dict(chunk=3),
               dict(temperature=True, flat_precision=True, robust_weight=False, variance="adjoint")):
        parent = make_layer(seed=3, **kw)
        layer = make_layer(seed=3, key_noise="token", **kw)
        layer.load_state_dict(parent.state_dict(), strict=False)
        eta_h = parent.sde_params()["eta_sq"].detach()
        layer._key_noise = lambda p, Z_k, K: eta_h.expand(Z_k.shape[0], Z_k.shape[1], -1)
        close(layer(x, t_measure=t)[0], parent(x, t_measure=t)[0], 1e-12)


def test_key_noise_ignores_a_noisy_key():
    """A key with huge noise eta_j^2 carries no information: changing its token leaves every other row's output
    unchanged (its own row changes: its query moves), in the exact and the frozen recursion."""
    x, t = inputs(B=1, N=8, seed=8)
    for kw in (dict(temperature=True), dict(variance="frozen"), dict(flat_precision=True, robust_weight=False)):
        layer = make_layer(seed=4, key_noise="token", **kw)
        eta_h = layer.sde_params()["eta_sq"].detach()

        def noisy(p, Z_k, K, j=3):
            eta = eta_h.expand(Z_k.shape[0], Z_k.shape[1], -1).clone()
            eta[:, j] = 1e40
            return eta
        layer._key_noise = noisy
        x2 = x.clone()
        x2[:, 3] += torch.randn(D_MODEL, generator=torch.Generator().manual_seed(9), dtype=F64)
        a, b = layer(x, t_measure=t)[0], layer(x2, t_measure=t)[0]
        rows = [i for i in range(8) if i != 3]
        close(a[:, rows], b[:, rows], 1e-12)
        assert (a[:, 3] - b[:, 3]).abs().max() > 1e-3


def test_float32():
    """In float32 at N = 256 the layer is finite in both passes and agrees with float64."""
    layer = make_layer(temperature=True)
    x, _ = inputs(B=1, N=256, seed=5)
    out64, _ = layer(x)
    layer32 = layer.float()
    x32 = x.float().requires_grad_()
    out32, _ = layer32(x32)
    assert torch.isfinite(out32).all()
    rel = ((out32.double() - out64).abs().max() / out64.abs().max()).item()
    assert rel < 1e-4, rel
    out32.pow(2).sum().backward()
    assert torch.isfinite(x32.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in layer32.parameters() if p.grad is not None)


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

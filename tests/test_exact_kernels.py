"""
Checks of the vectorized DKA kernels in dka/dka_kernels.py against the literal reference (dka/dka_reference.py),
the variance recursions against each other, gradients (including the adjoint backward of row_riccati_adjoint),
and numerical behavior in float32.

    python tests/test_exact_kernels.py
"""

import math
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from dka.kernels import rotate, rotation_angles, pairwise_lags, dkac_covariance, dka_residual_norm_sq
from dka.dka_kernels import (log_reliability, log_measurement_variance, step_noise, row_riccati_loop,
                             row_riccati_chunked, row_riccati_adjoint, row_riccati_frozen, kalman_log_weights,
                             frozen_predicted_variance, frozen_predicted_variance_loop,
                             dka_update)
from dka import dka_reference as ref

C128, F64 = torch.complex128, torch.float64

# Per-head parameters (decaying heads only)
MU = torch.tensor([0.05, 0.3, 0.9], dtype=F64)
V_INF = torch.tensor([0.8, 1.6, 0.4], dtype=F64)
ETA_SQ = torch.tensor([0.5, 0.25, 0.9], dtype=F64)
GAMMA_SQ = torch.tensor([1.5, 0.7, 2.5], dtype=F64)
NU = torch.tensor([3.0, 6.0, 12.0], dtype=F64)
TAU = torch.tensor([1.0, 2.0, 0.6], dtype=F64)
H = len(MU)
RECURSIONS = {"loop": row_riccati_loop, "chunked": row_riccati_chunked, "adjoint": row_riccati_adjoint}


def close(a, b, tol=1e-12):
    a, b = (x if torch.is_tensor(x) else torch.tensor(x, dtype=F64) for x in (a, b))
    err = (a - b).abs().max().item()
    assert err <= tol, f"max abs error {err:.3e} > {tol:.1e}"


def problem(B=2, N=9, D=2, seed=0, irregular=True, dtype=F64):
    """Random queries, keys, values [B, N, H, D, 2], times [B, N] and frequencies [H, D]."""
    g = torch.Generator().manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, generator=g, dtype=dtype)
    steps = 0.5 + torch.rand(B, N, generator=g, dtype=dtype) if irregular else torch.ones(B, N, dtype=dtype)
    t = torch.cumsum(steps, 1) - steps[:, :1]
    omega = torch.rand(H, D, generator=g, dtype=dtype) * 1.5
    return rnd(B, N, H, D, 2), rnd(B, N, H, D, 2), rnd(B, N, H, D, 2), t, omega


def random_log_w(B, N, seed=1, zero_frac=0.15, dtype=F64):
    """Log-reliabilities in (-inf, 0], with exact zeros (log w = -inf) and ones."""
    g = torch.Generator().manual_seed(seed)
    w = torch.rand(B, N, N, H, generator=g, dtype=dtype) ** 2
    w[torch.rand(B, N, N, H, generator=g) < zero_frac] = 0.0
    w[torch.rand(B, N, N, H, generator=g) < 0.1] = 1.0
    return torch.log(w)


def forward(log_w, V, t, omega, recursion="loop", chunk=4, dtype=F64):
    """The kernel pipeline from reliabilities to the update. Returns dict with dV, S, log_Sigma, log_alpha, ..."""
    p = dict(mu=MU.to(dtype), v_inf=V_INF.to(dtype), eta_sq=ETA_SQ.to(dtype))
    cos, sin = rotation_angles(omega, t)
    E = torch.exp(-p["mu"] * pairwise_lags(t))
    log_R = log_measurement_variance(log_w, p["eta_sq"])
    mu_bar, v1 = step_noise(p["mu"], p["v_inf"], t)
    if recursion == "loop":
        log_K, log_1mK, log_Sigma = row_riccati_loop(log_R, mu_bar, v1, p["v_inf"])
    elif recursion in ("chunked", "adjoint"):
        log_K, log_1mK, log_Sigma = RECURSIONS[recursion](log_R, mu_bar, v1, p["v_inf"], chunk=chunk)
    else:
        log_K, log_1mK, log_Sigma = row_riccati_frozen(log_R, mu_bar, v1, p["v_inf"], p["eta_sq"])
    log_alpha = kalman_log_weights(log_K, log_1mK)
    dV, A_hat, S = dka_update(log_alpha, log_Sigma, E, V, rotate(V, cos, -sin), cos, sin,
                              -torch.log(GAMMA_SQ.to(dtype)))
    return dict(dV=dV, S=S, log_Sigma=log_Sigma, log_alpha=log_alpha, log_K=log_K, log_1mK=log_1mK)


def cplx(x):
    return torch.complex(x[..., 0], x[..., 1])


def head_params(h, omega):
    return dict(mu=MU[h].item(), omega=omega[h], var=V_INF[h].item(), eta_sq=ETA_SQ[h].item(),
                gamma_sq=GAMMA_SQ[h].item(), nu=NU[h].item(), tau=TAU[h].item())


# ---------------------------------------------------------------------------------------------------

def test_reliability_matches_reference():
    """log w from DKA-C's residual and covariance kernels equals the reference's scores, temperature included."""
    Q, K, V, t, omega = problem()
    cos, sin = rotation_angles(omega, t)
    lags = pairwise_lags(t)
    E = torch.exp(-MU * lags)
    R_sq = dka_residual_norm_sq(rotate(Q, cos, -sin), rotate(K, cos, -sin), E, E * E)
    Sigma_n = dkac_covariance(MU, 2 * MU * V_INF, ETA_SQ, lags)
    log_w = log_reliability(R_sq, Sigma_n, NU, Q.shape[-2], TAU)
    for b in range(Q.shape[0]):
        for h in range(H):
            w_ref = ref.reliabilities(cplx(Q[b, :, h]), cplx(K[b, :, h]), t[b], head_params(h, omega))
            close(torch.exp(log_w[b, :, :, h]).tril(), w_ref, 1e-12)
    # the lean variant: flat precision (Sigma_n = eta^2) and the exponential weight
    log_w = log_reliability(R_sq, ETA_SQ.expand(E.shape), NU, Q.shape[-2], TAU, robust=False)
    for b in range(Q.shape[0]):
        for h in range(H):
            p = dict(head_params(h, omega), flat=True, robust=False)
            w_ref = ref.reliabilities(cplx(Q[b, :, h]), cplx(K[b, :, h]), t[b], p)
            close(torch.exp(log_w[b, :, :, h]).tril(), w_ref, 1e-12)


def test_update_matches_reference():
    """dV and the information S of the loop and chunked recursions equal the reference's dV and J, for irregular
    times and reliabilities with exact zeros and ones."""
    Q, K, V, t, omega = problem()
    log_w = random_log_w(*t.shape)
    for name in RECURSIONS:
        out = forward(log_w, V, t, omega, name)
        for b in range(V.shape[0]):
            for h in range(H):
                Xv = cplx(V[b, :, h])     # the reliabilities are given, so the queries and keys are not used
                r = ref.dka_update(Xv, Xv, Xv, t[b], head_params(h, omega), w=torch.exp(log_w[b, :, :, h]).tril())
                close(cplx(out["dV"][b, :, h]), r["dV"], 1e-10)
                close(out["S"][b, :, h], r["J"], 1e-10)


def test_information_identity():
    """Lemma 2 in the fast path: S_i = 1 / Sigma_i - 1 / v_inf."""
    Q, K, V, t, omega = problem(N=12, seed=2)
    out = forward(random_log_w(*t.shape, seed=3), V, t, omega, "chunked")
    close(out["S"], torch.exp(-out["log_Sigma"]) - 1 / V_INF, 1e-10)


def test_chunked_matches_loop():
    """The chunked scan reproduces the loop for every chunk size, including sizes that do not divide N."""
    Q, K, V, t, omega = problem(N=13, seed=4)
    log_w = random_log_w(*t.shape, seed=5)
    a = forward(log_w, V, t, omega, "loop")
    for chunk in (1, 2, 4, 5, 13, 32):
        b = forward(log_w, V, t, omega, "chunked", chunk=chunk)
        for key in ("log_K", "log_1mK", "log_Sigma"):
            close(b[key].tril() if b[key].dim() == 4 else b[key], a[key].tril() if a[key].dim() == 4 else a[key], 1e-10)
        close(b["dV"], a["dV"], 1e-10)


def test_frozen_variance():
    """The frozen variance is exact when every reliability is one, and differs otherwise."""
    Q, K, V, t, omega = problem(seed=6)
    ones = torch.zeros(*t.shape, t.shape[1], H, dtype=F64)
    close(forward(ones, V, t, omega, "frozen")["dV"], forward(ones, V, t, omega, "loop")["dV"], 1e-12)
    log_w = random_log_w(*t.shape, seed=7)
    assert (forward(log_w, V, t, omega, "frozen")["dV"] - forward(log_w, V, t, omega, "loop")["dV"]).abs().max() > 1e-4


def test_frozen_scan_matches_loop():
    """The frozen variance's log-depth scan gives the sequential recursion's values and gradients, at regular and
    irregular times and lengths that are and are not powers of two."""
    for M, regular in ((2, True), (7, False), (512, True), (1000, False)):
        g = torch.Generator().manual_seed(M)
        t = (torch.arange(M, dtype=F64)[None] if regular
             else torch.cumsum(torch.rand(2, M, generator=g, dtype=F64) * 3, 1))
        eta = (torch.rand(H, generator=g, dtype=F64) * 3 + 0.01).requires_grad_()
        mu_bar, v1 = step_noise(MU, V_INF, t)
        eta_k = (torch.rand(2, M, H, generator=g, dtype=F64) * 3 + 0.01).requires_grad_()   # per key (key_noise)
        for e in (eta, eta_k):
            a, b = frozen_predicted_variance(mu_bar, v1, V_INF, e), frozen_predicted_variance_loop(mu_bar, v1, V_INF, e)
            close(a, b, 1e-12)
            close(torch.autograd.grad(a.log().sum(), e)[0], torch.autograd.grad(b.log().sum(), e)[0], 1e-10)


def test_gradients():
    """Autograd through the loop and chunked recursions passes gradcheck, and the two give the same gradients."""
    Q, K, V, t, omega = problem(B=1, N=5, seed=8)
    log_w = (random_log_w(1, 5, seed=9, zero_frac=0.0) - 0.1).clamp(min=-6).requires_grad_()
    V = V.clone().requires_grad_()
    for name in RECURSIONS:
        fn = lambda lw, v, name=name: forward(lw, v, t, omega, name, chunk=2)["dV"]
        assert torch.autograd.gradcheck(fn, (log_w, V), eps=1e-6, atol=1e-6)
    Q, K, V, t, omega = problem(N=11, seed=10)
    log_w = random_log_w(*t.shape, seed=11).clamp(min=-30).requires_grad_()
    V = V.clone().requires_grad_()
    grads = {}
    for name in RECURSIONS:
        loss = (forward(log_w, V, t, omega, name, chunk=3)["dV"] ** 2).sum()
        grads[name] = torch.autograd.grad(loss, (log_w, V))
    for name in ("chunked", "adjoint"):
        for ga, gb in zip(grads["loop"], grads[name]):
            close(ga, gb, 1e-9)


def test_gradients_dynamics():
    """Gradients with respect to v_inf and mu pass gradcheck through every recursion, including the first step
    (dt = 0, so v1 = 0) and the padding of a chunk size that does not divide N."""
    Q, K, V, t, omega = problem(B=1, N=5, seed=14)
    log_w = random_log_w(1, 5, seed=15, zero_frac=0.0).clamp(min=-6)
    for name, chunk in (("loop", 1), ("chunked", 2), ("adjoint", 2), ("frozen", 1)):
        def fn(v_inf, mu):
            mu_bar, v1 = step_noise(mu, v_inf, t)
            log_R = log_measurement_variance(log_w, ETA_SQ)
            if name == "loop":
                out = row_riccati_loop(log_R, mu_bar, v1, v_inf)
            elif name in ("chunked", "adjoint"):
                out = RECURSIONS[name](log_R, mu_bar, v1, v_inf, chunk=chunk)
            else:
                out = row_riccati_frozen(log_R, mu_bar, v1, v_inf, ETA_SQ)
            return kalman_log_weights(*out[:2]).exp(), out[2]
        args = (V_INF.clone().requires_grad_(), MU.clone().requires_grad_())
        assert torch.autograd.gradcheck(fn, args, eps=1e-6, atol=1e-6), name


def test_float32_long_context():
    """At N = 512 in float32, with log-reliabilities down to -300 and exact zeros, the chunked recursion stays
    finite in the forward and backward passes and agrees with float64."""
    B, N = 1, 512
    Q, K, V, t, omega = problem(B=B, N=N, seed=12, irregular=False)
    g = torch.Generator().manual_seed(13)
    log_w = -300 * torch.rand(B, N, N, H, generator=g, dtype=F64) ** 8
    log_w[torch.rand(B, N, N, H, generator=g) < 0.05] = float("-inf")
    ref64 = forward(log_w, V, t, omega, "chunked", chunk=16)["dV"]
    lw32 = log_w.float().requires_grad_()
    out32 = forward(lw32, V.float(), t.float(), omega.float(), "chunked", chunk=16, dtype=torch.float32)["dV"]
    assert torch.isfinite(out32).all()
    rel = ((out32.double() - ref64).abs().max() / ref64.abs().max()).item()
    assert rel < 1e-4, rel
    out32.pow(2).sum().backward()
    assert torch.isfinite(lw32.grad).all()


def recursion_inputs(B=2, N=13, seed=20, shared_times=False, dtype=F64):
    """log R [B, N, N, H] (with clamped rejections and very small variances), mu_bar, v1 [B|1, N, H] from
    irregular times (dt = 0 on the first step), and v_inf [H], all requiring gradients."""
    g = torch.Generator().manual_seed(seed)
    steps = 0.5 + torch.rand(1 if shared_times else B, N, generator=g, dtype=dtype)
    t = torch.cumsum(steps, 1) - steps[:, :1]
    log_w = random_log_w(B, N, seed=seed + 1, dtype=dtype)
    log_R = log_measurement_variance(log_w, ETA_SQ.to(dtype))
    log_R = log_R - 8 * (torch.rand(log_R.shape, generator=g, dtype=dtype) < 0.05)     # some R << Sigma^-
    mu_bar, v1 = step_noise(MU.to(dtype), V_INF.to(dtype), t)
    return [x.detach().clone().requires_grad_() for x in (log_R, mu_bar, v1, V_INF.to(dtype))]


def test_adjoint_matches_chunked():
    """row_riccati_adjoint gives the chunked scan's values and, for random upstream gradients on all three
    outputs (above the diagonal too), its gradients for log R, mu_bar, v1 and v_inf, for batch-specific and
    shared time grids and chunk sizes that do and do not divide N."""
    for shared in (False, True):
        inputs = recursion_inputs(shared_times=shared)
        g = torch.Generator().manual_seed(21)
        for chunk in (1, 3, 4, 13, 32):
            outs, grads = {}, {}
            for name in ("chunked", "adjoint"):
                outs[name] = RECURSIONS[name](*inputs, chunk=chunk)
                if name == "chunked":
                    up = [torch.randn(o.shape, generator=g, dtype=F64) for o in outs[name]]
                loss = sum((o * u).sum() for o, u in zip(outs[name], up))
                grads[name] = torch.autograd.grad(loss, inputs)
            for a, b in zip(outs["chunked"], outs["adjoint"]):
                close(a, b, 0.0)
            for a, b in zip(grads["chunked"], grads["adjoint"]):
                close(a / (1 + a.abs()), b / (1 + a.abs()), 1e-9)


def test_adjoint_gradcheck():
    """The adjoint backward passes gradcheck directly on the recursion (log R, mu_bar, v1, v_inf)."""
    inputs = recursion_inputs(B=2, N=6, seed=22)
    fn = lambda *x: row_riccati_adjoint(*x, chunk=4)
    assert torch.autograd.gradcheck(fn, inputs, eps=1e-6, atol=1e-6)
    inputs = recursion_inputs(B=2, N=5, seed=23, shared_times=True)
    assert torch.autograd.gradcheck(lambda *x: row_riccati_adjoint(*x, chunk=2), inputs, eps=1e-6, atol=1e-6)


def test_adjoint_float32_long_context():
    """At N = 512 in float32, with log-reliabilities down to -300 and exact zeros, the adjoint backward is finite
    and matches the chunked scan's float64 gradients (relative to their largest entry)."""
    B, N = 1, 512
    Q, K, V, t, omega = problem(B=B, N=N, seed=12, irregular=False)
    g = torch.Generator().manual_seed(13)
    log_w = -300 * torch.rand(B, N, N, H, generator=g, dtype=F64) ** 8
    log_w[torch.rand(B, N, N, H, generator=g) < 0.05] = float("-inf")
    grads = {}
    for name, dtype in (("chunked", F64), ("adjoint", torch.float32)):
        lw = log_w.to(dtype).detach().clone().requires_grad_()
        out = forward(lw, V.to(dtype), t.to(dtype), omega.to(dtype), name, chunk=16, dtype=dtype)["dV"]
        out.pow(2).sum().backward()
        grads[name] = lw.grad.double()
    assert torch.isfinite(grads["adjoint"]).all()
    rel = ((grads["adjoint"] - grads["chunked"]).abs().max() / grads["chunked"].abs().max()).item()
    assert rel < 1e-4, rel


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

"""
Specification of the fused DKA-C kernel for the thread model's relevance with the lag-dependent variance
(dka/fused_rel.py), as dense PyTorch: the forward pass and the hand-derived backward pass that the Triton kernels
transcribe, checked against autograd in tests/test_fused_rel.py.

Per pair (natural log), with E = e^{-mu lag}, s = v_inf (1 - E^2) + eta_j^2, R^2 = |k_j|^2 + E^2 |q_i|^2 - 2 E q_i.k_j
and the log-odds of the relevance (dka.kernels.relevance_log_weight, Gaussian f)

    x_ij = z_i + b_j - c R^2 / s - beta log s,

where z_i = zeta_i, c = beta / d, and b_j = beta (|K_j|^2 / (d Sigma_inf,j) + log Sigma_inf,j), Sigma_inf,j =
v_inf + eta_j^2 (the key-only part, formed outside the kernel, where it is differentiable), the logit is

    w_ij = log E - log s + log rel(x),   log rel(x) = -softplus(-x) (sigmoid)  or  x (the rare-relevance limit).

The outputs are those of the lean kernel: o1 = sum_j p_ij v_j (p = softmax_j w), lse1 = logsumexp_j w,
lse2 = logsumexp_j (w + log E).

Backward, from the upstream gradients (dO, dlse1, dlse2), with D_i = dO_i . o1_i, r_i = e^{lse1 - lse2} and
g = d log rel / dx (sigmoid(-x), or 1 in the rare limit):
    G_w = P (dO . v - D + dlse1 + dlse2 r E)          (dL/dw; the last term is lse2's weights Q = P E r)
    G_x = g G_w,   G_R2 = -c G_x / s   (0 where R^2 was clamped),   G_s = (-G_w + G_x (c R^2 / s - beta)) / s
    G_qk = -2 E G_R2,   dlogE = G_w + dlse2 Q + E (G_R2 (2 E |q|^2 - 2 q.k) - 2 v_inf E G_s)
    dq = sum_j G_qk k_j + 2 q sum_j G_R2 E^2,   dk = sum_i G_qk q_i + 2 k sum_i G_R2,   dv = P^T dO
    dmu = -sum dlogE lag,  dv_inf = sum G_s (1 - E^2),  deta_j = sum_i G_s,  dbeta = -sum G_x log s,
    dc = -sum G_x R^2 / s,  db_j = sum_i G_x,  dz_i = sum_j G_x.
"""

import torch
import torch.nn.functional as F


def _pairs(q, k, t, mu, v_inf, eta, beta, c, b, z, causal, sigmoid):
    """The pair terms [B, H, N, N]: (w, log E, E, s, R^2 (clamped), kept, q.k, lag, valid, x)."""
    N = q.shape[2]
    lag = t[:, None, :, None] - t[:, None, None, :]                        # [B|1, 1, N, N]
    lag = lag.clamp(min=0) if causal else lag.abs()
    col = lambda x: x.view(1, -1, 1, 1)                                     # [H] -> [1, H, 1, 1]
    log_e = -col(mu) * lag
    e = torch.exp(log_e)
    s = col(v_inf) * (1 - e * e) + eta[:, :, None, :]
    qk = q @ k.transpose(-1, -2)
    r2_raw = (k * k).sum(-1)[:, :, None, :] + e * e * (q * q).sum(-1)[:, :, :, None] - 2 * e * qk
    kept = r2_raw > 0
    r2 = torch.where(kept, r2_raw, torch.zeros_like(r2_raw))
    x = z[:, :, :, None] + b[:, :, None, :] - col(c) * r2 / s - col(beta) * torch.log(s)
    w = log_e - torch.log(s) + (-F.softplus(-x) if sigmoid else x)
    valid = torch.ones(N, N, dtype=torch.bool, device=q.device)
    if causal:
        valid = valid.tril()
    w = w.masked_fill(~valid, float("-inf"))
    return w, log_e, e, s, r2, kept, qk, lag, valid, x


def rel_forward(q, k, v, t, mu, v_inf, eta, beta, c, b, z, causal=True, sigmoid=False):
    """(o1, lse1, lse2). q, k: [B, H, N, 2D]; v: [B, H, N, Dv]; t: [B|1, N]; mu, v_inf, beta, c: [H]; eta, b, z:
    [B, H, N] (b per key, z per query)."""
    w, log_e, *_ = _pairs(q, k, t, mu, v_inf, eta, beta, c, b, z, causal, sigmoid)
    lse1 = torch.logsumexp(w, -1)
    lse2 = torch.logsumexp(w + log_e, -1)
    o1 = torch.softmax(w, -1) @ v
    return o1, lse1, lse2


def rel_backward(q, k, v, t, mu, v_inf, eta, beta, c, b, z, o1, lse1, lse2, do, dlse1, dlse2, causal=True,
                 sigmoid=False):
    """The hand-derived gradients (dq, dk, dv, dmu, dv_inf, deta, dbeta, dc, db, dz) of rel_forward (module
    docstring)."""
    w, log_e, e, s, r2, kept, qk, lag, valid, x = _pairs(q, k, t, mu, v_inf, eta, beta, c, b, z, causal, sigmoid)
    col = lambda x: x.view(1, -1, 1, 1)
    P = torch.exp(w - lse1[..., None])
    r12 = torch.exp(lse1 - lse2)[..., None]
    dp = do @ v.transpose(-1, -2)
    D = (do * o1).sum(-1)[..., None]
    G_w = P * (dp - D + dlse1[..., None] + dlse2[..., None] * r12 * e)
    G_x = G_w * torch.sigmoid(-x) if sigmoid else G_w
    G_r2 = torch.where(kept, -col(c) * G_x / s, torch.zeros_like(G_w))
    G_s = (-G_w + G_x * (col(c) * r2 / s - col(beta))) / s
    G_qk = -2 * e * G_r2
    dlog_e = G_w + dlse2[..., None] * P * e * r12 + e * (G_r2 * (2 * e * (q * q).sum(-1)[..., None] - 2 * qk)
                                                         - 2 * col(v_inf) * e * G_s)
    zero = lambda x: torch.where(valid, x, torch.zeros_like(x))          # masked pairs carry no gradient
    G_w, G_x, G_r2, G_s, G_qk, dlog_e = (zero(x) for x in (G_w, G_x, G_r2, G_s, G_qk, dlog_e))
    dq = G_qk @ k + 2 * q * (G_r2 * e * e).sum(-1)[..., None]
    dk = G_qk.transpose(-1, -2) @ q + 2 * k * G_r2.sum(-2)[..., None]
    dv = zero(P).transpose(-1, -2) @ do
    dmu = -(dlog_e * lag).sum(dim=(0, 2, 3))
    dv_inf = (G_s * (1 - e * e)).sum(dim=(0, 2, 3))
    deta = G_s.sum(-2)
    dbeta = -(G_x * torch.log(s)).sum(dim=(0, 2, 3))
    dc = -(G_x * r2 / s).sum(dim=(0, 2, 3))
    db = G_x.sum(-2)
    dz = G_x.sum(-1)
    return dq, dk, dv, dmu, dv_inf, deta, dbeta, dc, db, dz

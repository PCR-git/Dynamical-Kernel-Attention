"""
Fused DKA kernel, stage 0: the specification, and a blocked PyTorch reference that computes exactly what the kernel
will, tile by tile, with a hand-written backward pass. The lean variant only (flat precision, exponential weight),
the form the kernel computes; dka/dka_attention.py is the ground truth it must reproduce.

Per batch element and head, with q, k: [N, 2D] (the rotated queries and keys flattened to real vectors, so that
s_ij = q_i . k_j = Re<Q~_i, K~_j>), v: [N, Dv] (the rotated values), increasing positions t, and per-head constants
mu, v_inf = sigma^2 / (2 mu), log eta^2 and kappa = tau / (nu eta^2), each pair j <= i has

    lag = t_i - t_j,   E = e^{-mu lag},   R^2 = max(|k_j|^2 + E^2 |q_i|^2 - 2 E s_ij, 0)
    log R_ij = min(log eta^2 + kappa R^2, LOG_R_MAX)          (R = eta^2 / w, w = e^{-tau R^2 / (nu eta^2)})

and each key step mu_bar_j = e^{-2 mu dt_j}, v1_j = v_inf (1 - mu_bar_j), dt_j = t_j - t_{j-1} (dt_0 = 0).

Row i runs the Kalman filter over its keys j = 0..i from Sigma = v_inf. Key j's map is the predict-then-update
f_j(Sigma) = (mu_bar R Sigma + v1 R) / (mu_bar Sigma + v1 + R), a Moebius map; its gain is K_ij = Sigma_ij / R_ij,
where Sigma_ij = f_j(Sigma_i,j-1) is the posterior after key j (Sigma = K R), and 1 - K = R / (Sigma^- + R) >=
eta^2 / (v_inf + eta^2), so log(1 - K) = log1p(-K) loses nothing. The outputs are

    acc_i = sum_{j <= i} alpha_ij E_ij v_j,   alpha_ij = K_ij prod_{j < tau <= i} (1 - K_i tau),   log Sigma_ii,

the filter's mean in the stationary frame and its posterior variance; the layer forms the update from them
(blocked_dka_update: J_i = 1 / Sigma_ii - 1 / v_inf, dV_i = (Phi+_i acc_i / Sigma_ii - J_i V_i) / (gamma^-2 + J_i)).

Forward. One pass per block of rows over the key tiles in order, carrying per row the posterior variance Sig and the
running mean acc (the filter's estimate at the last key processed, in the stationary frame). In a tile, with
ell_j = log(1 - K_ij) - mu dt_j and D_c = sum_{c' <= c} ell (in-tile cumulative sums), the row's last key e in the tile
(the tile's last, or i), and Sigma_j from the composite of the tile's maps applied to Sig:

    acc_i <- e^{D_e} acc_i + sum_{c <= e} K_ic e^{D_e - D_c} v_c,      Sig <- Sigma_ie.

Every weight is at most 1 and every exponent sums at most one tile's terms: no running maximum or rescaling, and no
difference of long cumulative sums. Sig at the start of every tile is kept for the backward pass (checkpoints).

Backward. With upstream gradients dacc_i [Dv] and dlogSig_i, G_ij = (dacc_i . v_j) alpha_ij E_ij is the gradient of
the log of pair (i, j)'s weight. Then, per pair,

    d log K_ij   = G_ij
    d ell_i tau  = sum_{j < tau} G_ij = Gtot_i - sum_{j >= tau} G_ij,   Gtot_i = dacc_i . acc_i
    dSigma_ij    = d log K / Sigma - d log(1 - K) K / (Sigma (1 - K))      (+ dlogSig_i / Sigma_ii at j = i)
    dlog R_ij    = -d log K + d log(1 - K) K / (1 - K)   (holding Sigma_ij)

and the adjoint lam_j = dL/dSigma_ij runs backward along the row,

    lam_j = dSigma_ij + mu_bar_{j+1} (1 - K_i,j+1)^2 lam_{j+1},

adding lam_j K_ij Sigma_ij to dlog R_ij, lam_j (1 - K_ij)^2 Sigma_i,j-1 to d mu_bar_j and lam_j (1 - K_ij)^2 to d v1_j;
the initial variance v_inf receives mu_bar_0 (1 - K_i0)^2 lam_0. The tiles are visited from the last to the first,
carrying per row the adjoint entering from the right, the suffix sum of G, and r_i = the sum of ell over the later
tiles, so that alpha_ij E_ij = K_ij e^{r_i + D_e - D_c} again sums only short runs. Then, as in DKA-C's kernel, through
log R = log eta^2 + kappa R^2 to R^2, E (mu), s (q, k) and the squared norms.
"""

import torch

LOG_R_MAX = 60.0          # as dka/dka_kernels.py: measurement variances above e^60 are treated as e^60
BLOCK_M, BLOCK_N = 32, 16


def _steps(t, mu, v_inf):
    """Per key: dt [BH|1, N], mu_bar and v1 [BH, N]."""
    dt = torch.diff(t, dim=-1, prepend=t[..., :1])
    mb = torch.exp(-2 * mu[:, None] * dt)
    return dt, mb, -v_inf[:, None] * torch.expm1(-2 * mu[:, None] * dt)


def _pairs(q, k, t, q_sq, k_sq, mu, log_eta_sq, kappa, i0, i1, j0, j1):
    """Tile quantities [BH, n, m]: s, lag, E, R^2 (and whether it was clamped), log R (and whether it was clamped)."""
    s = q[:, i0:i1] @ k[:, j0:j1].transpose(1, 2)
    lag = (t[:, i0:i1, None] - t[:, None, j0:j1]).clamp_min(0)          # future keys are masked by the caller
    E = torch.exp(-mu[:, None, None] * lag)
    R2_raw = k_sq[:, None, j0:j1] + E * E * q_sq[:, i0:i1, None] - 2 * E * s
    R2 = R2_raw.clamp_min(0)
    logR_raw = log_eta_sq[:, None, None] + kappa[:, None, None] * R2
    logR = logR_raw.clamp(max=LOG_R_MAX)
    return s, lag, E, R2, R2_raw > 0, logR, logR_raw < LOG_R_MAX


def _tile_scan(Sig, mb, v1, logR):
    """
    The tile's posterior variances Sigma [BH, n, m] from the variance entering it, Sig [BH, n]: the prefix
    composites of the normalized Moebius matrices [[mb (1 - v1 rho), v1 (1 - v1 rho)], [mb rho, 1]], rho = 1 / (v1 + R)
    (as dka_kernels.row_riccati_chunked), applied to Sig. The kernel computes the same prefixes with an associative
    scan; here they are composed one column at a time. mb, v1: [BH, m].
    """
    m = logR.shape[-1]
    a, b = torch.ones_like(Sig), torch.zeros_like(Sig)
    c, d = torch.zeros_like(Sig), torch.ones_like(Sig)
    out = []
    for col in range(m):
        rho = 1 / (v1[:, None, col] + torch.exp(logR[..., col]))
        one_m = 1 - v1[:, None, col] * rho
        m11, m12, m21 = mb[:, None, col] * one_m, v1[:, None, col] * one_m, mb[:, None, col] * rho
        a, b, c, d = m11 * a + m12 * c, m11 * b + m12 * d, m21 * a + c, m21 * b + d
        n = torch.maximum(torch.maximum(a, b), torch.maximum(c, d))
        a, b, c, d = a / n, b / n, c / n, d / n
        out.append((a * Sig + b) / (c * Sig + d))
    return torch.stack(out, -1)


def _tile_forward(q, k, t, q_sq, k_sq, mu, log_eta_sq, kappa, dt, mb, v1, Sig, i0, i1, j0, j1):
    """Everything the forward and the backward need about one tile, given the variance Sig [BH, n] entering it."""
    s, lag, E, R2, R2_pos, logR, logR_free = _pairs(q, k, t, q_sq, k_sq, mu, log_eta_sq, kappa, i0, i1, j0, j1)
    rows = torch.arange(i0, i1, device=q.device)
    cols = torch.arange(j0, j1, device=q.device)
    e = torch.minimum(rows, torch.tensor(j1 - 1, device=q.device)) - j0           # the row's last key in the tile
    valid = (cols[None, :] - j0 <= e[:, None])[None]                               # [1, n, m]
    at_e = (cols[None, :] - j0 == e[:, None])[None]
    active = (e >= 0)[None]                                                        # [1, n]
    logR = torch.where(valid, logR, torch.full_like(logR, LOG_R_MAX))   # (masked keys: rejected, never read)
    Sigma = _tile_scan(Sig, mb[:, j0:j1], v1[:, j0:j1], logR)
    K = Sigma * torch.exp(-logR)
    ell = torch.log1p(-K) - mu[:, None, None] * dt[:, None, j0:j1]
    D = torch.cumsum(torch.where(valid, ell, torch.zeros_like(ell)), -1)
    D_e = (D * at_e).sum(-1)                                                       # [BH, n] (0 for inactive rows)
    W = torch.where(valid, K * torch.exp(D_e[..., None] - D), torch.zeros_like(K))
    Sig_out = torch.where(active, (Sigma * at_e).sum(-1), Sig)
    return dict(s=s, lag=lag, E=E, R2=R2, R2_pos=R2_pos, logR=logR, logR_free=logR_free & valid, Sigma=Sigma, K=K,
                ell=ell, D=D, D_e=D_e, W=W, valid=valid, at_e=at_e, active=active, Sig_out=Sig_out)


def blocked_dka_forward(q, k, v, t, mu, v_inf, log_eta_sq, kappa, bm=None, bn=None, checkpoints=False):
    """
    q, k [BH, N, P]; v [BH, N, Dv]; t [BH|1, N]; mu, v_inf, log_eta_sq, kappa [BH]. Causal. Returns acc [BH, N, Dv]
    and log_sig [BH, N] (and, with checkpoints=True, per row block the variances entering each key tile).
    """
    bm, bn = bm or BLOCK_M, bn or BLOCK_N
    BH, N, _ = q.shape
    q_sq, k_sq = q.pow(2).sum(-1), k.pow(2).sum(-1)
    dt, mb, v1 = _steps(t, mu, v_inf)
    acc = torch.zeros_like(v)
    log_sig = torch.zeros(BH, N, dtype=q.dtype, device=q.device)
    ckpt = []
    for i0 in range(0, N, bm):
        i1 = min(i0 + bm, N)
        Sig = v_inf[:, None].expand(BH, i1 - i0).clone()
        a = torch.zeros(BH, i1 - i0, v.shape[-1], dtype=v.dtype, device=v.device)
        starts = []
        for j0 in range(0, i1, bn):
            j1 = min(j0 + bn, i1)
            starts.append(Sig)
            f = _tile_forward(q, k, t, q_sq, k_sq, mu, log_eta_sq, kappa, dt, mb, v1, Sig, i0, i1, j0, j1)
            a = torch.where(f["active"][..., None], torch.exp(f["D_e"])[..., None] * a + f["W"] @ v[:, j0:j1], a)
            Sig = f["Sig_out"]
        acc[:, i0:i1], log_sig[:, i0:i1] = a, torch.log(Sig)
        ckpt.append(starts)
    return (acc, log_sig, ckpt) if checkpoints else (acc, log_sig)


def blocked_dka_backward(q, k, v, t, mu, v_inf, log_eta_sq, kappa, acc, ckpt, dacc, dlog_sig, bm=None, bn=None):
    """Gradients of blocked_dka_forward's (acc, log_sig) for upstream (dacc, dlog_sig): (dq, dk, dv, dmu, dv_inf,
    dlog_eta_sq, dkappa). The tiles of each row block are visited from the last to the first."""
    bm, bn = bm or BLOCK_M, bn or BLOCK_N
    BH, N, _ = q.shape
    q_sq, k_sq = q.pow(2).sum(-1), k.pow(2).sum(-1)
    dt, mb, v1 = _steps(t, mu, v_inf)
    dq, dk, dv = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
    dq_sq, dk_sq = torch.zeros_like(q_sq), torch.zeros_like(k_sq)
    dmb, dv1 = torch.zeros_like(mb), torch.zeros_like(v1)
    dmu, dv_inf, dlog_eta, dkappa = (torch.zeros_like(mu) for _ in range(4))
    for bi, i0 in enumerate(range(0, N, bm)):
        i1 = min(i0 + bm, N)
        g_acc = dacc[:, i0:i1]
        G_tot = (g_acc * acc[:, i0:i1]).sum(-1)                                    # [BH, n]
        r = torch.zeros_like(G_tot)            # sum of ell over the later tiles' keys (up to the row's own)
        suf = torch.zeros_like(G_tot)          # sum of G over the later tiles' keys
        lam_in = torch.zeros_like(G_tot)       # gradient reaching Sigma at this tile's last key from the later keys
        tiles = list(range(0, i1, bn))
        for ti in reversed(range(len(tiles))):
            j0 = tiles[ti]
            j1 = min(j0 + bn, i1)
            Sig_in = ckpt[bi][ti]
            f = _tile_forward(q, k, t, q_sq, k_sq, mu, log_eta_sq, kappa, dt, mb, v1, Sig_in, i0, i1, j0, j1)
            valid, at_e = f["valid"], f["at_e"]
            K, Sigma, zero = f["K"], f["Sigma"], torch.zeros_like(f["K"])
            vt = v[:, j0:j1]
            aE = torch.where(valid, K * torch.exp(r[..., None] + f["D_e"][..., None] - f["D"]), zero)
            G = torch.where(valid, (g_acc @ vt.transpose(1, 2)) * aE, zero)
            dv[:, j0:j1] += aE.transpose(1, 2) @ g_acc
            # d ell_tau = Gtot - sum_{j >= tau} G (suffix within the tile, plus the later tiles')
            suffix = suf[..., None] + torch.flip(torch.cumsum(torch.flip(G, [-1]), -1), [-1])
            g_ell = torch.where(valid, G_tot[..., None] - suffix, zero)
            g_K, g_1mK = G, g_ell
            dmu -= (g_ell * dt[:, None, j0:j1]).sum((1, 2))
            one_m = 1 - K
            direct_S = torch.where(valid, g_K / Sigma - g_1mK * K / (Sigma * one_m), zero)
            ends = at_e & (torch.arange(i0, i1, device=q.device)[None, :, None] < j1)   # the row's own key is here
            direct_S = direct_S + torch.where(ends, dlog_sig[:, i0:i1, None] / Sigma, zero)
            # adjoint along the tile, from its last column (entering from the later tiles) to its first
            m = j1 - j0
            lam = torch.zeros_like(K)
            nxt = lam_in
            for col in reversed(range(m)):
                # lam_col = dSigma + f'_{col+1} lam_{col+1}: from the next key, or at the tile's last key from the
                # later tiles; nothing follows the row's own key, and keys after it are not the row's (lam = 0)
                cont = valid[..., col] & ~(at_e[..., col] & ends[..., col])
                none = torch.zeros_like(nxt)
                lam_col = torch.where(valid[..., col], direct_S[..., col] + torch.where(cont, nxt, none), none)
                lam[..., col] = lam_col
                coef = mb[:, None, j0 + col] * one_m[..., col] ** 2                 # f'_col
                nxt = torch.where(valid[..., col], coef * lam_col, nxt)
            # nxt now holds mu_bar_j0 (1 - K_j0)^2 lam_j0: the gradient of the variance entering the tile
            Sig_prev = torch.cat([Sig_in[..., None], Sigma[..., :-1]], -1)
            dlogR = torch.where(valid, -g_K + g_1mK * K / one_m + lam * K * Sigma, zero)
            dSm = lam * one_m ** 2                                                  # dL/dSigma^- of each step
            dmb[:, j0:j1] += (dSm * Sig_prev).sum(1)
            dv1[:, j0:j1] += dSm.sum(1)
            lam_in = torch.where(f["active"], nxt, lam_in)
            r = r + torch.where(f["active"], f["D_e"], torch.zeros_like(r))
            suf = suf + G.sum(-1)
            # through log R = min(log eta^2 + kappa R^2, LOG_R_MAX) and R^2 = max(|k|^2 + E^2 |q|^2 - 2 E s, 0)
            dlogR = torch.where(f["logR_free"], dlogR, zero)
            dlog_eta += dlogR.sum((1, 2))
            dkappa += (dlogR * f["R2"]).sum((1, 2))
            dR2 = torch.where(f["R2_pos"], kappa[:, None, None] * dlogR, zero)
            E, s = f["E"], f["s"]
            dk_sq[:, j0:j1] += dR2.sum(1)
            dq_sq[:, i0:i1] += (dR2 * E * E).sum(-1)
            ds = -2 * E * dR2
            dE = dR2 * (2 * E * q_sq[:, i0:i1, None] - 2 * s)
            dmu -= (dE * E * f["lag"]).sum((1, 2))
            dq[:, i0:i1] += ds @ k[:, j0:j1]
            dk[:, j0:j1] += ds.transpose(1, 2) @ q[:, i0:i1]
        dv_inf += lam_in.sum(-1)                                   # the variance entering the first tile is v_inf
    dq += 2 * q * dq_sq[..., None]
    dk += 2 * k * dk_sq[..., None]
    # mu_bar = e^{-2 mu dt}, v1 = v_inf (1 - mu_bar)
    dmb_total = dmb - v_inf[:, None] * dv1
    dmu -= 2 * (dmb_total * mb * dt).sum(-1)
    dv_inf += (dv1 * (1 - mb)).sum(-1)
    return dq, dk, dv, dmu, dv_inf, dlog_eta, dkappa


class BlockedDKA(torch.autograd.Function):
    """(acc, log_sig) = blocked_dka_forward(...), with the hand-written backward. No gradient for t."""

    @staticmethod
    def forward(ctx, q, k, v, t, mu, v_inf, log_eta_sq, kappa, bm, bn):
        acc, log_sig, ckpt = blocked_dka_forward(q, k, v, t, mu, v_inf, log_eta_sq, kappa, bm, bn, checkpoints=True)
        ctx.save_for_backward(q, k, v, t, mu, v_inf, log_eta_sq, kappa, acc)
        ctx.ckpt, ctx.blocks = ckpt, (bm, bn)
        return acc, log_sig

    @staticmethod
    def backward(ctx, dacc, dlog_sig):
        q, k, v, t, mu, v_inf, log_eta_sq, kappa, acc = ctx.saved_tensors
        dacc = torch.zeros_like(acc) if dacc is None else dacc
        dlog_sig = torch.zeros_like(acc[..., 0]) if dlog_sig is None else dlog_sig
        grads = blocked_dka_backward(q, k, v, t, mu, v_inf, log_eta_sq, kappa, acc, ctx.ckpt, dacc, dlog_sig,
                                     *ctx.blocks)
        dq, dk, dv, dmu, dv_inf, dlog_eta, dkappa = grads
        return dq, dk, dv, None, dmu, dv_inf, dlog_eta, dkappa, None, None


def blocked_dka_update(p, t, Q, K, V, V_rot, cos, sin, config, tau, bm=None, bn=None):
    """
    The lean DKA layer's dV and step through BlockedDKA, with dka_attention's arguments: Q, K, V, V_rot
    [B, N, H, D, 2] (rotated queries, keys and values; V the current estimate), cos, sin [B|1, N, H, D], t [B|1, N],
    tau [H] or None. The update from the kernel's outputs: J = 1 / Sigma - 1 / v_inf,
    dV = (Phi+ acc / Sigma - J V) / (gamma^-2 + J). Returns (dV, step [B, N, H], J).
    """
    from .kernels import rotate
    B, N, H, D, _ = Q.shape
    f32 = torch.promote_types(Q.dtype, torch.float32)
    flat = lambda X: X.flatten(-2).transpose(1, 2).reshape(B * H, N, 2 * D).to(f32)    # [B H, N, 2D]
    q, k, v = flat(Q), flat(K), flat(V_rot)
    per_bh = lambda x: x.to(f32)[None].expand(B, H).reshape(B * H)
    mu, eta_sq, nu = p["mu"], p["eta_sq"], p["nu"]
    v_inf = p["sigma_sq"] / (2 * mu)
    kappa = (torch.ones_like(nu) if tau is None else tau) / (nu * eta_sq)
    tt = t.to(f32).expand(B, N)[:, None].expand(B, H, N).reshape(B * H, N)
    acc, log_sig = BlockedDKA.apply(q, k, v, tt, per_bh(mu), per_bh(v_inf), per_bh(torch.log(eta_sq)),
                                    per_bh(kappa), bm, bn)
    acc = acc.reshape(B, H, N, D, 2).transpose(1, 2)                                   # [B, N, H, D, 2]
    log_sig = log_sig.reshape(B, H, N).transpose(1, 2)                                  # [B, N, H]
    J = torch.exp(-log_sig) - 1 / v_inf.to(f32)
    M = rotate(acc, cos.to(f32), sin.to(f32)) * torch.exp(-log_sig)[..., None, None]
    null = torch.exp(p["log_prior_precision"].to(f32))
    dV = (M - J[..., None, None] * V.to(f32)) / (null + J)[..., None, None]
    return dV, J / (null + J), J

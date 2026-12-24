"""
Pure functions implementing DKA, the exact estimator (Dynamical_Kernel_Attention.tex, Section "Exact Estimator (DKA)";
equation, section, lemma and proposition numbers below refer to its derivation, Kalman Kernel Attention.tex, where it
was called KKA), on batched tensors.

Layout conventions (as in dka/kernels.py):
    complex vectors     [..., D, 2]   (last dim = real, imaginary)
    pairwise tensors    [B, N, N, H]  (query i, key j, head h; B may be 1 for shared time grids)
    per-step tensors    [B, N, H]     (indexed by key position tau; the same for every row)

Each row i runs its own scalar variance recursion over the keys tau = 0..N-1 with measurement variances
R[i, tau] = eta^2 / w[i, tau]. Steps beyond the diagonal are computed but never used: the row's posterior is
read at tau = i and the weights are masked to j <= i, so no gradient reaches them. Everything is in log space
for the measurement variances, so rejected tokens (w -> 0) never overflow.

Decaying heads only (mu > 0): the stationary prior starts every row at v_inf. Zero-decay heads need the diffuse
prior and the information form of dka/dka_reference.py; they are not supported here.
"""

import torch
import torch.nn.functional as F

from .kernels import rotate

LOG_R_MAX = 60.0     # measurement variances above e^60 (gain < e^-60 v_inf) are treated as e^60
# Log-weights above LOG_W_MAX are treated as LOG_W_MAX (R >= eta^2 e^-10). Only the rare relevance's unbounded weight
# e^{zeta + l} reaches it: a key 2e4 times more likely relevant than not is as good as certain, and beyond about e^20
# the fused kernel's variance scan breaks down in float32 (2026-12-20); both kernels apply the same cap
LOG_W_MAX = 10.0


def log_reliability(R_sq, Sigma_n, nu, d, tau=None, robust=True):
    """
    log w = -tau kappa log(1 + R^2 / (nu Sigma_n)), kappa = (nu + d) / d (Eq. estep), with R^2 DKA-C's key-frame
    residual (dka_residual_norm_sq) and Sigma_n = v_inf (1 - E^2) + eta^2 DKA-C's conditioned covariance
    (dkac_covariance), or eta^2 with flat precision: the score is DKA-C's content term. robust=False: the
    exponential weight, log w = -tau R^2 / (nu Sigma_n), as DKA-C's (dka.kernels.robust_logits).
    R_sq, Sigma_n [B, N, N, H]; nu, tau [H] (tau None = 1).
    """
    x = R_sq / (nu * Sigma_n)
    if not robust:
        return -x if tau is None else -tau * x
    kappa = (nu + d) / d if tau is None else tau * (nu + d) / d
    return -kappa * torch.log1p(x)


def log_measurement_variance(log_w, eta_sq):
    """log R = log eta^2 - min(log w, LOG_W_MAX), clamped above at LOG_R_MAX. log_w [B, N, N, H], eta_sq [H]."""
    return (torch.log(eta_sq) - log_w.clamp(max=LOG_W_MAX)).clamp(max=LOG_R_MAX)


def step_noise(mu, v_inf, t):
    """
    Per-step variance decay and forcing between consecutive keys, mu_bar_tau = e^{-2 mu (t_tau - t_{tau-1})} and
    v1_tau = v_inf (1 - mu_bar_tau), with dt_0 = 0 (the first step is a pure measurement update of the prior).
    mu, v_inf: [H]; t: [B, N]. Returns (mu_bar, v1), each [B, N, H].
    """
    dt = torch.diff(t, dim=1, prepend=t[:, :1])[..., None]
    x = -2 * mu * dt
    return torch.exp(x), -v_inf * torch.expm1(x)


# ---------------------------------------------------------------------------------------------------
# The variance recursion along each row
# ---------------------------------------------------------------------------------------------------

def _gains(Sigma_minus, log_R):
    """log K and log(1 - K) of K = Sigma^- / (Sigma^- + R), from log Sigma^- and log R."""
    log_Sm = torch.log(Sigma_minus)
    log_den = torch.logaddexp(log_Sm, log_R)
    return log_Sm - log_den, log_R - log_den


def _diagonal(x, i0=0):
    """[B, n, M, H] -> [B, n, H], the entries [:, r, i0 + r, :] (row r is query i0 + r; its own key)."""
    return torch.diagonal(x, offset=i0, dim1=1, dim2=2).transpose(1, 2)


def row_riccati_loop(log_R, mu_bar, v1, v_inf, i0=0):
    """
    The recursion of every row, one key at a time (all rows vectorized). Reference for the faster versions.

        Sigma^-_tau = mu_bar_tau Sigma_{tau-1} + v1_tau,   K = Sigma^- / (Sigma^- + R),   Sigma_tau = (1 - K) Sigma^-

    log_R [B, n, M, H]: rows i0 .. i0 + n - 1 (all N rows by default) over keys 0 .. M - 1; mu_bar, v1 [B|1, M, H];
    v_inf [H]. Returns (log_K, log_1mK) [B, n, M, H] and log_Sigma [B, n, H], the log posterior variance of row i
    at tau = i.
    """
    B, n, M, H = log_R.shape
    Sigma = v_inf.expand(B, n, H)
    log_K, log_1mK, log_Sig = [], [], []
    for tau in range(M):
        Sm = mu_bar[:, tau, None, :] * Sigma + v1[:, tau, None, :]
        lk, l1 = _gains(Sm, log_R[:, :, tau])
        Sigma = Sm * torch.exp(l1)
        log_K.append(lk)
        log_1mK.append(l1)
        log_Sig.append(torch.log(Sigma))
    return torch.stack(log_K, 2), torch.stack(log_1mK, 2), _diagonal(torch.stack(log_Sig, 2), i0)


def row_riccati_chunked(log_R, mu_bar, v1, v_inf, chunk=16, i0=0):
    """
    The same recursion in about 2 chunk + N / chunk sequential steps, each acting on whole N x N tensors.

    The update over one key is the Moebius map Sigma -> (mu_bar R Sigma + v1 R) / (mu_bar Sigma + v1 + R), of the
    matrix [[mu_bar R, v1 R], [mu_bar, v1 + R]]. Divided by v1 + R (a Moebius map is unchanged by scaling), with
    rho = 1 / (v1 + R) its entries are mu_bar (1 - v1 rho), v1 (1 - v1 rho), mu_bar rho and 1, all bounded.
      1. compose each chunk's maps, in parallel over chunks (chunk steps, renormalized by the largest entry);
      2. carry the variance across chunk boundaries (N / chunk steps on [B, N, H]);
      3. rerun the direct recursion inside every chunk from its boundary value, in parallel over chunks.
    Same arguments and returns as row_riccati_loop.
    """
    B, n, M, H = log_R.shape
    c = min(chunk, M)
    pad = (-M) % c
    if pad:   # identity steps: no forcing (mu_bar = 1, v1 = 0) and a rejected measurement
        log_R = F.pad(log_R, (0, 0, 0, pad), value=LOG_R_MAX)
        mu_bar = F.pad(mu_bar, (0, 0, 0, pad), value=1.0)
        v1 = F.pad(v1, (0, 0, 0, pad), value=0.0)
    n_chunks = (M + pad) // c
    lR = log_R.reshape(B, n, n_chunks, c, H)
    mb = mu_bar.reshape(mu_bar.shape[0], 1, n_chunks, c, H)
    vv = v1.reshape(v1.shape[0], 1, n_chunks, c, H)

    # 1. Normalized composite map of each chunk
    a = torch.ones(B, n, n_chunks, H, dtype=log_R.dtype, device=log_R.device)
    b, cc, d = torch.zeros_like(a), torch.zeros_like(a), torch.ones_like(a)
    for k in range(c):
        rho = 1 / (vv[..., k, :] + torch.exp(lR[..., k, :]))   # R <= e^60; no log v1, since v1 = 0 at dt = 0
        one_m = 1 - vv[..., k, :] * rho
        m11, m12, m21 = mb[..., k, :] * one_m, vv[..., k, :] * one_m, mb[..., k, :] * rho
        a, b, cc, d = m11 * a + m12 * cc, m11 * b + m12 * d, m21 * a + cc, m21 * b + d
        s = torch.maximum(torch.maximum(a, b), torch.maximum(cc, d))
        a, b, cc, d = a / s, b / s, cc / s, d / s

    # 2. Variance entering each chunk
    Sigma = v_inf.expand(B, n, H)
    starts = []
    for k in range(n_chunks):
        starts.append(Sigma)
        Sigma = (a[:, :, k] * Sigma + b[:, :, k]) / (cc[:, :, k] * Sigma + d[:, :, k])
    Sigma = torch.stack(starts, 2)                                     # [B, n, n_chunks, H]

    # 3. Direct recursion inside every chunk
    log_K, log_1mK, log_Sig = [], [], []
    for k in range(c):
        Sm = mb[..., k, :] * Sigma + vv[..., k, :]
        lk, l1 = _gains(Sm, lR[..., k, :])
        Sigma = Sm * torch.exp(l1)
        log_K.append(lk)
        log_1mK.append(l1)
        log_Sig.append(torch.log(Sigma))
    unchunk = lambda xs: torch.stack(xs, 3).reshape(B, n, M + pad, H)[:, :, :M]
    return unchunk(log_K), unchunk(log_1mK), _diagonal(unchunk(log_Sig), i0)


def frozen_predicted_variance_loop(mu_bar, v1, v_inf, eta_sq):
    """The unit-reliability filter's predicted variance Sigma^-_tau, one key at a time (reference for
    frozen_predicted_variance). mu_bar, v1 [B|1, M, H]; v_inf [H]; eta_sq [H], or [B, M, H] per key (key_noise).
    Returns [B|1, M, H] ([B, M, H] with per-key noise)."""
    batch = mu_bar.shape[0] if eta_sq.dim() == 1 else max(mu_bar.shape[0], eta_sq.shape[0])
    Sigma = v_inf.expand(batch, -1)
    Sigma_minus = []
    for tau in range(mu_bar.shape[1]):                       # [B|1, H] per step
        eta = eta_sq if eta_sq.dim() == 1 else eta_sq[:, tau]
        Sm = mu_bar[:, tau] * Sigma + v1[:, tau]
        Sigma_minus.append(Sm)
        Sigma = Sm * eta / (Sm + eta)
    return torch.stack(Sigma_minus, 1)


def frozen_predicted_variance(mu_bar, v1, v_inf, eta_sq):
    """
    The same values as frozen_predicted_variance_loop in log2(M) parallel steps. One key maps the posterior variance
    by the Moebius map Sigma -> eta^2 (mu_bar Sigma + v1) / (mu_bar Sigma + v1 + eta^2), of the matrix
    [[eta^2 mu_bar, eta^2 v1], [mu_bar, v1 + eta^2]], divided by v1 + eta^2 (as row_riccati_chunked); an inclusive
    scan (Hillis-Steele, renormalized by the largest entry) composes the maps of keys 0..tau, and
    Sigma^-_tau = mu_bar_tau Sigma_{tau-1} + v1_tau with Sigma_{-1} = v_inf.
    """
    M = mu_bar.shape[1]
    rho = 1 / (v1 + eta_sq)
    a, b = eta_sq * mu_bar * rho, eta_sq * v1 * rho
    c, d = mu_bar * rho, torch.ones_like(mu_bar)
    shift = 1
    while shift < M:                                         # [t] <- [t] o [t - shift], the identity before key 0
        pa, pd = (F.pad(x[:, :-shift], (0, 0, shift, 0), value=1.0) for x in (a, d))
        pb, pc = (F.pad(x[:, :-shift], (0, 0, shift, 0)) for x in (b, c))
        a, b, c, d = a * pa + b * pc, a * pb + b * pd, c * pa + d * pc, c * pb + d * pd
        s = torch.maximum(torch.maximum(a, b), torch.maximum(c, d))
        a, b, c, d = a / s, b / s, c / s, d / s
        shift *= 2
    Sigma = (a * v_inf + b) / (c * v_inf + d)                # posterior after keys 0..tau
    before = torch.cat([v_inf.expand(Sigma.shape[0], 1, -1), Sigma[:, :-1]], 1)
    return mu_bar * before + v1


def row_riccati_frozen(log_R, mu_bar, v1, v_inf, eta_sq, i0=0):
    """
    Frozen variance (Section 4): every row uses the predicted variance of the unit-reliability filter (R = eta^2),
    which is the same for all rows, so each gain depends only on its own pair and no recursion runs along the rows.
    Each row's posterior variance is taken as (1 - K_ii) Sigma^-_i. Exact when all reliabilities equal one;
    otherwise Lemma 2 does not hold and S_i is DKA-C-like: an estimate normalized by sum_j alpha_ij h_ij, with a
    step size set by this approximate variance.
    Same arguments and returns as row_riccati_loop, plus eta_sq [H] (or [B, M, H], per-key noise: key_noise). Costs
    one scalar recursion per sequence.
    """
    B, n, M, H = log_R.shape
    Sigma_minus = frozen_predicted_variance(mu_bar, v1, v_inf, eta_sq)   # [B|1, M, H]
    log_K, log_1mK = _gains(Sigma_minus[:, None], log_R)
    log_Sigma = torch.log(Sigma_minus[:, i0:i0 + n]) + _diagonal(log_1mK, i0)
    return log_K, log_1mK, log_Sigma


def _reverse_linear_scan(alpha, beta, chunk=16):
    """
    lam_tau = beta_tau + alpha_tau lam_{tau+1} for tau = T-1, ..., 0, with lam_T = 0, along dim 2 of [B, N, T, H]
    tensors, in about 2 chunk + T / chunk sequential steps (as row_riccati_chunked, with affine maps in place of
    Moebius maps). alpha is in [0, 1] here, so the composed maps need no renormalization.
    """
    B, N, T, H = beta.shape
    c = min(chunk, T)
    pad = (-T) % c
    if pad:   # steps after the end: lam = 0 there, whatever the map
        alpha, beta = F.pad(alpha, (0, 0, 0, pad)), F.pad(beta, (0, 0, 0, pad))
    n_chunks = (T + pad) // c
    al = alpha.expand(B, N, T + pad, H).reshape(B, N, n_chunks, c, H)
    be = beta.reshape(B, N, n_chunks, c, H)

    # 1. Composite map of each chunk, lam_start = Bc + Ac lam_after
    Ac, Bc = torch.ones_like(be[..., 0, :]), torch.zeros_like(be[..., 0, :])
    for k in reversed(range(c)):
        Bc = be[..., k, :] + al[..., k, :] * Bc
        Ac = al[..., k, :] * Ac

    # 2. Adjoint leaving each chunk
    lam = torch.zeros_like(Bc[:, :, 0])
    after = [None] * n_chunks
    for k in reversed(range(n_chunks)):
        after[k] = lam
        lam = Bc[:, :, k] + Ac[:, :, k] * lam
    lam = torch.stack(after, 2)

    # 3. Direct recursion inside every chunk
    out = [None] * c
    for k in reversed(range(c)):
        lam = be[..., k, :] + al[..., k, :] * lam
        out[k] = lam
    return torch.stack(out, 3).reshape(B, N, T + pad, H)[:, :, :T]


class _RowRiccatiAdjoint(torch.autograd.Function):
    """The exact row recursion (row_riccati_chunked) with its backward written as the adjoint recursion.

    Forward, per row: Sigma^-_tau = mu_bar_tau Sigma_{tau-1} + v1_tau (Sigma_{-1} = v_inf), K_tau = Sigma^-_tau /
    (Sigma^-_tau + R_tau), Sigma_tau = K_tau R_tau. With lam_tau = dL/dSigma_tau and rho_tau = dL/dSigma^-_tau,

        rho_tau = c_tau + (1 - K_tau)^2 lam_tau,     lam_tau = d_tau + mu_bar_{tau+1} rho_{tau+1},

    where c_tau = (g_K (1 - K) - g_1mK K) / Sigma^-_tau is the gradient reaching Sigma^- through log K and
    log(1 - K), and d_tau = g_Sigma / Sigma_tau at tau = i (the row's posterior). The adjoint is a linear
    recursion with coefficients in [0, 1], run backward along each row by _reverse_linear_scan. Then

        dL/dlog R = -g_K (1 - K) + g_1mK K + lam K Sigma,   dL/dmu_bar = sum_i rho Sigma_{tau-1},
        dL/dv1 = sum_i rho,   dL/dv_inf = sum_i mu_bar_0 rho_0.

    Only log R and log Sigma^- are saved, two [B, N, N, H] tensors, instead of every intermediate of the scan.
    """

    @staticmethod
    def forward(ctx, log_R, mu_bar, v1, v_inf, chunk):
        log_K, log_1mK, log_Sigma = row_riccati_chunked(log_R, mu_bar, v1, v_inf, chunk=chunk)
        ctx.save_for_backward(log_R, log_K - log_1mK + log_R, mu_bar, v1, v_inf)   # log Sigma^- = log(K R / (1-K))
        ctx.chunk = chunk
        return log_K, log_1mK, log_Sigma

    @staticmethod
    def backward(ctx, g_K, g_1mK, g_Sigma):
        log_R, log_Sm, mu_bar, v1, v_inf = ctx.saved_tensors
        B, N, _, H = log_R.shape
        zero = torch.zeros_like(log_R)
        g_K = zero if g_K is None else g_K
        g_1mK = zero if g_1mK is None else g_1mK
        g_Sigma = torch.zeros_like(log_R[:, :, 0]) if g_Sigma is None else g_Sigma

        log_den = torch.logaddexp(log_Sm, log_R)                      # log(Sigma^- + R)
        K, one_m = torch.exp(log_Sm - log_den), torch.exp(log_R - log_den)
        Sigma = torch.exp(log_Sm + log_R - log_den)                   # posterior after each step
        c = g_K * torch.exp(log_R - log_den - log_Sm) - g_1mK * torch.exp(-log_den)
        d = torch.diagonal_scatter(zero, (g_Sigma / _diagonal(Sigma)).transpose(1, 2), dim1=1, dim2=2)
        a = one_m * one_m                                             # dSigma_tau / dSigma^-_tau

        mb = mu_bar[:, None]                                          # [B|1, 1, N, H]
        nxt = lambda x: F.pad(x[:, :, 1:], (0, 0, 0, 1))              # x_{tau+1}, zero after the last step
        lam = _reverse_linear_scan(nxt(mb * a), d + nxt(mb * c), ctx.chunk)
        rho = c + a * lam

        g_log_R = g_1mK * K - g_K * one_m + lam * K * Sigma
        Sigma_prev = torch.cat([v_inf.expand(B, N, 1, H), Sigma[:, :, :-1]], 2)
        g_mu_bar = (rho * Sigma_prev).sum(1).sum_to_size(mu_bar.shape)
        g_v1 = rho.sum(1).sum_to_size(v1.shape)
        g_v_inf = (mb[:, :, 0] * rho[:, :, 0]).sum_to_size(v_inf.shape)
        return g_log_R, g_mu_bar, g_v1, g_v_inf, None


def row_riccati_adjoint(log_R, mu_bar, v1, v_inf, chunk=16):
    """
    row_riccati_chunked with a hand-written backward (the adjoint recursion, _RowRiccatiAdjoint): the same values,
    but the backward pass keeps two [B, N, N, H] tensors per layer instead of every intermediate of the scan.
    Same arguments and returns as row_riccati_chunked.
    """
    return _RowRiccatiAdjoint.apply(log_R, mu_bar, v1, v_inf, chunk)


# ---------------------------------------------------------------------------------------------------
# Weights and update
# ---------------------------------------------------------------------------------------------------

def kalman_log_weights(log_K, log_1mK, i0=0):
    """
    log alpha_ij = log K_ij + sum_{j < tau <= i} log(1 - K_i tau) for j <= i, and -inf above the diagonal
    (Eq. unrolled). alpha <= 1, so the weights need no stabilization. Rows i0 .. i0 + n - 1 of [B, n, M, H].
    """
    n, M = log_K.shape[1:3]
    C = torch.cumsum(log_1mK, dim=2)
    log_alpha = log_K + _diagonal(C, i0)[:, :, None, :] - C
    future = torch.arange(M, device=log_K.device)[None, :] > torch.arange(i0, i0 + n, device=log_K.device)[:, None]
    return log_alpha.masked_fill(future[None, :, :, None], float("-inf"))


def tiled_measurements(log_R, log_a, log_E_e, tile, i0=0):
    """
    Tiled DKA (Appendix "Tiled Filtering", Eq. block_update): the measurements of each row's filter when the keys are
    split into tiles of width `tile` on the grid of absolute key positions (tile m holds keys m*tile .. (m+1)*tile - 1)
    and the row's tile q and tile q - 1 run the exact recursion, while every earlier tile m is pooled into one
    measurement at its last key e: precision S_im = sum_{j in m} a_ij E_ej^2 (log R = -log S_im at e), and no
    measurement at its other keys (log R = LOG_R_MAX: K ~ 0, the prediction only). The row recursion then gives
    Sigma^- = E_ee'^2 Sigma + v_inf (1 - E_ee'^2) before each pooled update, as in the equation.
    log_R [B, n, M, H] (rows i0 .. i0 + n - 1); log_a [B, n, M, H]: log a_ij = log w_ij - log s_ej; log_E_e [B|1, M, H]:
    log E_ej = -mu (t_e - t_j), the decay from each key to its tile's last key. Returns (log_R_tiled, log_share, pooled):
    log_share [B, n, M, H] = log a_ij - log S_im, each pooled key's share of its tile's update, and pooled [n, M] (bool)
    the keys each row pools; tiled_log_weights finishes the weights. log R is clamped at LOG_R_MAX, so every log a is
    finite and an empty tile (all keys windowed out) has S >= e^-LOG_R_MAX: no infinities reach the gradients.
    """
    B, n, M, H = log_R.shape
    dev = log_R.device
    n_t = -(-M // tile)
    pos = torch.arange(M, device=dev)
    q = torch.arange(i0, i0 + n, device=dev) // tile
    pooled = (pos // tile)[None, :] <= q[:, None] - 2                          # [n, M]
    x = log_a + 2 * log_E_e[:, None]
    x = F.pad(x, (0, 0, 0, n_t * tile - M), value=float("-inf")).reshape(B, n, n_t, tile, H)
    log_S = torch.logsumexp(x, dim=3).clamp(min=-LOG_R_MAX)                    # [B, n, n_t, H]
    log_S = log_S.repeat_interleave(tile, dim=2)[:, :, :M]                     # each key's tile's
    end = (pos % tile == tile - 1)[None, :] & pooled                           # the pooled tiles' last keys
    log_R_tiled = torch.where(pooled[None, :, :, None], torch.full_like(log_R, LOG_R_MAX), log_R)
    log_R_tiled = torch.where(end[None, :, :, None], -log_S, log_R_tiled)
    return log_R_tiled, log_a - log_S, pooled


def tiled_log_weights(log_alpha, log_share, pooled, tile):
    """
    The weights of tiled DKA from kalman_log_weights on tiled_measurements' log_R: a pooled key j of tile m (last key
    e) enters the row's mean through the tile's update, log alpha_ij = log alpha_ie + log a_ij - log S_im (the update's
    gain and the later (1 - K) factors are alpha_ie's; E_ej E_ie = E_ij), and every other key keeps its own weight.
    log_alpha, log_share [B, n, M, H]; pooled [n, M]. Returns [B, n, M, H].
    """
    M = log_alpha.shape[2]
    pos = torch.arange(M, device=log_alpha.device)
    e = ((pos // tile + 1) * tile - 1).clamp(max=M - 1)                        # each key's tile's last key
    at_end = log_alpha.index_select(2, e)
    return torch.where(pooled[None, :, :, None], at_end + log_share, log_alpha)


def dka_update(log_alpha, log_Sigma, E, V, V_rot, cos, sin, log_prior_precision):
    """
    The proximal update (Eq. layer_update):

        A_hat_ij = alpha_ij E_ij / Sigma_i,   S_i = sum_j A_hat_ij E_ij  (= J_i, Lemma 2),
        dV_i = (Phi+_i * sum_j A_hat_ij V~_j - S_i V_i) / (gamma^-2 + S_i).

    log_alpha [B, N, N, H]; log_Sigma [B, N, H]; E [B|1, N, N, H]; V, V_rot [B, N, H, D, 2] (current estimate and
    its rotation into the stationary frame); cos, sin [B|1, N, H, D] (the counter-rotation Phi+), or None when the
    values are not rotated (rotate_values=False); log_prior_precision [H] (log gamma^-2).
    Returns (dV [B, N, H, D, 2], A_hat, S [B, N, H]).
    """
    A_hat = torch.exp(log_alpha - log_Sigma[:, :, None, :]) * E
    S = (A_hat * E).sum(dim=2)
    M = torch.einsum("bijh,bjhdc->bihdc", A_hat, V_rot)
    if cos is not None:
        M = rotate(M, cos, sin)
    dV = (M - S[..., None, None] * V) / (torch.exp(log_prior_precision) + S)[..., None, None]
    return dV, A_hat, S

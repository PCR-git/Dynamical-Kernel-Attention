"""
Fused DKA kernel (Triton), forward pass: the lean DKA update specified in dka/fused_dka_reference.py (flat precision,
exponential weight; causal).

One program per block of BLOCK_M queries of one (batch, head) visits the key tiles in order, up to the diagonal,
carrying per row the posterior variance Sig and the filter's running mean acc (in the stationary frame). For each tile
it computes the pair terms in registers (the cross term by a matrix product), the tile's posterior variances by an
associative scan of the key steps' Moebius matrices along the keys, the gains K = Sigma / R and their log-complements,
their cumulative sums, and the weights K e^{D_e - D_c} <= 1 of the values (a second matrix product). Below the
diagonal every pair is visible and no masks are applied; the diagonal tiles mask the keys after each row's own.

Each key's normalized Moebius matrix [[a, b], [c, 1]] (a = mu_bar (1 - v1 rho), b = v1 (1 - v1 rho), c = mu_bar rho,
rho = 1 / (v1 + R)) has a lower-right entry 1, and a product of such matrices has one >= 1, so dividing by it keeps
the form: the scan carries (a, b, c), and Sigma = (a Sig + b) / (c Sig + 1).

Outputs: acc [B, H, N, Dv] (float32), log Sigma_ii [B, H, N], and optionally the variance entering every key tile,
[B, H, N, cdiv(N, BLOCK_N)] (the backward pass's checkpoints). q, k, v are read in their own dtype (bf16 under
autocast); the matrix products accumulate in float32 and everything elementwise is float32.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from triton.runtime.errors import OutOfResources

LOG_R_MAX = tl.constexpr(60.0)   # as dka/dka_kernels.py and dka/fused_dka_reference.py
LOG2E = tl.constexpr(1.4426950408889634)
# Floor of 1 - K. With weights <= 1, 1 - K >= eta^2 / (v_inf + eta^2); the rare relevance's weight e^{zeta + l} is
# unbounded, so a strongly relevant key drives R -> 0 and K -> 1, where 1 - K = 1 - sigma / R cancels to 0 or below
# in float32 (log2 -> -inf or NaN; 2026-12-20, K3.ref.sm at 128-row tiles). The floor makes such a key reset the row
# (earlier weights times 2^-60), the limit of the exact filter, and the backward takes the floored value's derivative
OMK_MIN = tl.constexpr(8.673617379884035e-19)   # 2^-60
LOG_W_MAX = tl.constexpr(10.0)   # as dka/dka_kernels.py: the rare relevance's log-weight capped, R >= eta_j^2 e^-10


@triton.jit
def _moebius_combine(a1, b1, c1, a2, b2, c2):
    """The composite of an earlier map (a1, b1, c1) and a later one (a2, b2, c2): M2 M1, renormalized to d = 1."""
    inv = libdevice.fast_dividef(1.0, c2 * b1 + 1.0)
    return (a2 * a1 + b2 * c1) * inv, (a2 * b1 + b2) * inv, (c2 * a1 + c1) * inv


@triton.jit
def _prev_combine(l1, s1, f1, l2, s2, f2):
    """Segments (last value, the value before it, has two or more): the concatenation's. As an associative scan from
    (v_j, fill, 0) it gives each column the previous column's value (the fill at the first); reversed, the next's."""
    return l2, tl.where(f2 > 0.0, s2, l1), f1 * 0.0 + 1.0


@triton.jit
def _shift(v, fill, REVERSE: tl.constexpr):
    """v [M, N] shifted by one column along N: v[:, j - 1] (REVERSE: v[:, j + 1]), fill [M] at the edge; exact."""
    _, out, _ = tl.associative_scan((v, tl.zeros_like(v) + fill[:, None], tl.zeros_like(v)), 1, _prev_combine,
                                    reverse=REVERSE)
    return out


@triton.jit
def _fwd_tile(acc, sig, u, ck_ptr, q, q_sq, t_q, offs_m, start_n, K, V, KSQ, T, k_base, v_base, kn_base, t_base,
              skn, svn, N, mu, v_inf, vfa, ea, mua, log_eta, kappa, CS, LB, zr, win,
              D2: tl.constexpr, DV: tl.constexpr, BLOCK_N: tl.constexpr, MASK: tl.constexpr, IEEE: tl.constexpr,
              CKPT: tl.constexpr, ABLATE: tl.constexpr = 0, COLK: tl.constexpr = False, REL: tl.constexpr = False,
              SIG: tl.constexpr = False, WINDOW: tl.constexpr = False, SB: tl.constexpr = 0,
              SPLIT: tl.constexpr = False, PERSIST: tl.constexpr = False):
    """One key tile: the variances by a scan along the keys, then the update of sig and acc. SB (stick-breaking, the
    ladder's constant variance with the dot-product logit): no variance, K = sigmoid(x), x = zeta_h + kappa_h E s with
    log_eta holding zeta_h; SB = 2 also leaves the row's own key out (keys j < i), SB = 1 keeps it. MASK: the diagonal tiles
    (keys after a row's own, and beyond N). COLK: each key's precision scale cs_j and log bias lb_j [B, H, N]
    (content-dependent noise eta_j^2: cs = eta^2 / eta_j^2, lb = log(eta_j^2 / eta^2)), log R = log eta^2 + lb_j +
    kappa cs_j R^2. REL (the rare relevance with the lag-dependent variance): CS holds each key's eta_j^2, LB its bias
    lb_j = log eta_j^2 - b_j, zr [BLOCK_M] the rows' zeta_i, and log_eta, kappa the head's beta and c = beta / d:
    log R = lb_j - zeta_i + c R^2 / s + beta log s, s = v_inf (1 - E^2) + eta_j^2. REL with SIG (the relevance,
    w = sigmoid(x)): LB holds b_j and log R = log eta_j^2 + softplus(-x), x = zeta_i + b_j - c R^2 / s - beta log s."""
    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D2)
    offs_v = tl.arange(0, DV)
    if CKPT:
        tl.store(ck_ptr, sig, mask=offs_m < N)                                  # the variance entering the tile
    if MASK:
        col_ok = offs_n < N
        k = tl.load(K + k_base + offs_n[:, None] * skn + offs_d[None, :], mask=col_ok[:, None], other=0.0)
        v = tl.load(V + v_base + offs_n[:, None] * svn + offs_v[None, :], mask=col_ok[:, None], other=0.0)
        k_sq = tl.load(KSQ + kn_base + offs_n, mask=col_ok, other=0.0)
        t_k = tl.load(T + t_base + offs_n, mask=col_ok, other=0.0)
        t_km1 = tl.load(T + t_base + tl.maximum(offs_n - 1, 0), mask=col_ok, other=0.0)
        if COLK or REL:
            cs = tl.load(CS + kn_base + offs_n, mask=col_ok, other=1.0)
            lb = tl.load(LB + kn_base + offs_n, mask=col_ok, other=0.0)
    else:
        k = tl.load(K + k_base + offs_n[:, None] * skn + offs_d[None, :])
        v = tl.load(V + v_base + offs_n[:, None] * svn + offs_v[None, :])
        k_sq = tl.load(KSQ + kn_base + offs_n)
        t_k = tl.load(T + t_base + offs_n)
        t_km1 = tl.load(T + t_base + tl.maximum(offs_n - 1, 0))
        if COLK or REL:
            cs = tl.load(CS + kn_base + offs_n)
            lb = tl.load(LB + kn_base + offs_n)

    # key steps: mu_bar = e^{-2 mu dt}, v1 = v_inf (1 - mu_bar), dt_0 = 0 (the first key is a pure measurement);
    # exponentials in base 2 (mu2 = mu log2 e)
    mu2 = mu * LOG2E
    dt = t_k - t_km1
    decay = tl.exp2(-mu2 * dt)                                                  # e^{-mu dt}
    mb = decay * decay
    v1 = -v_inf * libdevice.expm1(-2.0 * mu * dt)

    # pair terms: E = e^{-mu lag}, R^2 = |k|^2 + E^2 |q|^2 - 2 E s, log R = min(log eta^2 + kappa R^2, LOG_R_MAX)
    if IEEE:                                                                    # float32 inputs: no TF32
        s = tl.dot(q, tl.trans(k), input_precision="ieee")
    else:
        s = tl.dot(q, tl.trans(k))
    if MASK:
        lag = tl.maximum(t_q[:, None] - t_k[None, :], 0.0)
        e = tl.exp2(-mu2 * lag)
    else:
        # below the diagonal every key precedes every query: with t_ref the tile's last key, both factors of
        # E = e^{-mu (t_i - t_ref)} e^{-mu (t_ref - t_j)} are <= 1, and E is an outer product (no per-pair exp)
        t_ref = tl.max(t_k, 0)
        e = tl.exp2(-mu2 * (t_q - t_ref))[:, None] * tl.exp2(-mu2 * (t_ref - t_k))[None, :]
    if SPLIT and PERSIST:    # persistent addressing (mu_a = 0): E_a = 1, so s_a = eta_a,j^2 per key ([1, BLOCK_N])
        ek = tl.zeros_like(t_k)[None, :] + 1.0
    elif SPLIT:     # the address block's E_a = e^{-mu_a lag} in the residual and the test (the filter keeps E)
        mua2 = mua * LOG2E
        if MASK:
            ek = tl.exp2(-mua2 * lag)
        else:
            ek = tl.exp2(-mua2 * (t_q - t_ref))[:, None] * tl.exp2(-mua2 * (t_ref - t_k))[None, :]
    else:
        ek = e
    if SB > 0:      # gain sigmoid(x) and log2(1 - K) = -softplus(x) / ln 2, in units of log2; no scan, no variance
        if MASK:
            if SB == 2:
                valid = col_ok[None, :] & (offs_n[None, :] < offs_m[:, None])
            else:
                valid = col_ok[None, :] & (offs_n[None, :] <= offs_m[:, None])
        x2 = (log_eta + kappa * ek * s) * LOG2E
        kg = 1.0 / (1.0 + tl.exp2(-x2))
        ell = -(tl.maximum(x2, 0.0) + tl.log2(1.0 + tl.exp2(-tl.abs(x2)))) - mu2 * dt[None, :]
    else:
        r2 = tl.maximum(k_sq[None, :] + ek * ek * q_sq[:, None] - 2.0 * ek * s, 0.0)
        if REL and SIG:                              # log R = log eta_j^2 + softplus(-x), in units of log2
            sv = v_inf * (1.0 - e * e) + cs[None, :]
            x2 = (zr[:, None] + lb[None, :]) * LOG2E - (kappa * LOG2E) * (r2 / sv) - log_eta * tl.log2(sv)
            log2_r = tl.minimum(tl.log2(cs)[None, :] + tl.maximum(-x2, 0.0) + tl.log2(1.0 + tl.exp2(-tl.abs(x2))),
                                LOG_R_MAX * LOG2E)
        elif REL:                                    # log R = lb_j - zeta_i + c R^2 / s + beta log s
            if SPLIT:                                # the test at the address block's s_a = v_f,a (1 - E_a^2) + eta_a,j^2
                sv = vfa * (1.0 - ek * ek) + tl.load(ea + kn_base + offs_n, mask=offs_n < N, other=1.0)[None, :]
            else:
                sv = v_inf * (1.0 - e * e) + cs[None, :]
            log2_r = tl.minimum(tl.maximum((lb[None, :] - zr[:, None]) * LOG2E + (kappa * LOG2E) * (r2 * (1.0 / sv))
                                           + log_eta * tl.log2(sv), tl.log2(cs)[None, :] - LOG_W_MAX * LOG2E),
                                LOG_R_MAX * LOG2E)
        elif COLK:                                   # log R = log eta_j^2 + kappa (eta^2 / eta_j^2) R^2
            log2_r = tl.minimum((log_eta * LOG2E + lb[None, :] * LOG2E) + (kappa * LOG2E) * (r2 * cs[None, :]),
                                LOG_R_MAX * LOG2E)
        else:
            log2_r = tl.minimum(log_eta * LOG2E + (kappa * LOG2E) * r2, LOG_R_MAX * LOG2E)
        if MASK:
            valid = col_ok[None, :] & (offs_n[None, :] <= offs_m[:, None])
            if WINDOW:                               # keys older than the row's window: not observed (R = e^60)
                valid = valid & (t_q[:, None] - t_k[None, :] <= win)
            log2_r = tl.where(valid, log2_r, LOG_R_MAX * LOG2E)                     # never read: rejected keys
        inv_r = tl.exp2(-log2_r)                                                    # 1 / R (one exp per pair)

        # the tile's posterior variances: prefix composites of the key maps, applied to the entering variance
        one_m = 1.0 / (v1[None, :] * inv_r + 1.0)                                  # R / (v1 + R), no cancellation
        rho = inv_r * one_m                                                         # 1 / (v1 + R)
        a = mb[None, :] * one_m
        b = v1[None, :] * one_m
        c = mb[None, :] * rho
        if ABLATE == 0:               # (ABLATE, benchmarking only: 1 skips this scan, 2 also the cumulative sum)
            a, b, c = tl.associative_scan((a, b, c), 1, _moebius_combine)
        sigma = libdevice.fast_dividef(a * sig[:, None] + b, c * sig[:, None] + 1.0)

        # gains, and the weights of the values: K_c times e^{D_e - D_c}, D the in-tile cumulative sums of
        # ell = log(1 - K) - mu dt, here in base 2 (lg2 and ex2 are single instructions); 1 - K floored at OMK_MIN
        # 1 - K = R / (Sigma^- + R) = 1 / (1 + Sigma^- / R), Sigma^- = mu_bar Sigma_{c-1} + v1 from the previous key's
        # posterior: 1 - Sigma / R cancels in float32 when K -> 1 (2026-12-25: a copy-previous-token head with
        # 1 - K ~ 1e-7 gave the backward's v_inf gradient ~1e2 instead of ~1e-2, and blew up K3.pa.sm's training)
        sm = mb[None, :] * _shift(sigma, sig, False) + v1[None, :]
        xr = sm * inv_r
        omk = 1.0 / (1.0 + xr)
        kg = xr * omk
        sigma = sm * omk
        ell = tl.log2(tl.maximum(omk, OMK_MIN)) - mu2 * dt[None, :]
    if MASK:
        ell = tl.where(valid, ell, 0.0)
    if ABLATE < 2:
        d = tl.cumsum(ell, 1)
    else:
        d = ell
    d_e = tl.sum(ell, 1)                                                        # D at the row's last key in the tile
    w = kg * tl.exp2(d_e[:, None] - d)
    scale = tl.exp2(d_e)                                                        # the whole tile's product
    if MASK:
        w = tl.where(valid, w, 0.0)
        if SB == 0:
            last = tl.minimum(offs_m, tl.minimum(start_n + BLOCK_N, N) - 1)    # the row's last key in the tile
            at_e = offs_n[None, :] == last[:, None]
            active = offs_m >= start_n
            sig = tl.where(active, tl.sum(tl.where(at_e, sigma, 0.0), 1), sig)
    elif SB == 0:
        sig = tl.sum(tl.where(offs_n[None, :] == start_n + BLOCK_N - 1, sigma, 0.0), 1)
    if IEEE:
        acc = scale[:, None] * acc + tl.dot(w, v, input_precision="ieee")
    else:
        acc = scale[:, None] * acc + tl.dot(w.to(v.dtype), v)
    u = scale * u + tl.sum(w * e, 1)             # sum_j alpha E e, the information's numerator (S_i = u_i / Sigma_i)
    return acc, sig, u


@triton.jit
def _dka_fwd_kernel(Q, K, V, T, QSQ, KSQ, MU, VINF, VFA, EA, MUA, LOGETA, KAPPA, ACC, LOGSIG, CK, CS, LB, ZR, WIN, U,
                    sqb, sqh, sqn, skb, skh, skn, svb, svh, svn, sab, sah, san, stb, H, N, NT,
                    D2: tl.constexpr, DV: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                    IEEE: tl.constexpr, CKPT: tl.constexpr, ABLATE: tl.constexpr = 0, COLK: tl.constexpr = False,
                    REL: tl.constexpr = False, SIG: tl.constexpr = False, WINDOW: tl.constexpr = False,
                    SB: tl.constexpr = 0, SPLIT: tl.constexpr = False, PERSIST: tl.constexpr = False):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D2)
    offs_v = tl.arange(0, DV)
    row_ok = offs_m < N

    q = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * sqn + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    q_sq = tl.load(QSQ + bh * N + offs_m, mask=row_ok, other=0.0)
    t_q = tl.load(T + b * stb + tl.minimum(offs_m, N - 1))     # (padding rows: the last position, so E <= 1)
    mu = tl.load(MU + h)
    v_inf = tl.load(VINF + h)
    vfa = tl.load(VFA + h)
    ea = EA                                      # SPLIT: each key's eta_a,j^2, read by the tiles
    mua = tl.load(MUA + h)
    log_eta = tl.load(LOGETA + h)
    kappa = tl.load(KAPPA + h)
    if REL:                                      # the rows' prior log-odds zeta_i
        zr = tl.load(ZR + bh * N + offs_m, mask=row_ok, other=0.0)
    else:
        zr = 0.0
    k_base, v_base, kn_base, t_base = b * skb + h * skh, b * svb + h * svh, bh * N, b * stb
    ck_row = CK + (bh * N + tl.minimum(offs_m, N - 1)) * NT                   # [BLOCK_M] row bases (if CKPT)

    sig = tl.zeros([BLOCK_M], dtype=tl.float32) + v_inf
    acc = tl.zeros([BLOCK_M, DV], dtype=tl.float32)
    u = tl.zeros([BLOCK_M], dtype=tl.float32)
    diag = pid_m * BLOCK_M                       # key tiles before the diagonal: every pair visible, no masks
    if WINDOW:      # keys older than W_h = WIN[h] (time) are not observed: the tiles before every row's window are
        win = tl.load(WIN + h)                   # skipped (the rows' state is still the prior there), the tiles
        t_row0 = tl.load(T + b * stb + tl.minimum(diag, N - 1))                 # across a window's edge masked
        t_row1 = tl.load(T + b * stb + tl.minimum(diag + BLOCK_M - 1, N - 1))
        first = diag * 0
        for s in range(0, diag, BLOCK_N):
            first = tl.where(t_row0 - tl.load(T + b * stb + s + BLOCK_N - 1) > win, s + BLOCK_N, first)
        for start_n in range(first, diag, BLOCK_N):
            if t_row1 - tl.load(T + b * stb + start_n) > win:
                acc, sig, u = _fwd_tile(acc, sig, u, ck_row + start_n // BLOCK_N, q, q_sq, t_q, offs_m, start_n, K, V, KSQ,
                                     T, k_base, v_base, kn_base, t_base, skn, svn, N, mu, v_inf, vfa, ea, mua, log_eta,
                                     kappa, CS,
                                     LB, zr, win, D2, DV, BLOCK_N, True, IEEE, CKPT, ABLATE, COLK, REL, SIG, True,
                                     SB=SB, SPLIT=SPLIT, PERSIST=PERSIST)
            else:
                acc, sig, u = _fwd_tile(acc, sig, u, ck_row + start_n // BLOCK_N, q, q_sq, t_q, offs_m, start_n, K, V, KSQ,
                                     T, k_base, v_base, kn_base, t_base, skn, svn, N, mu, v_inf, vfa, ea, mua, log_eta,
                                     kappa, CS,
                                     LB, zr, win, D2, DV, BLOCK_N, False, IEEE, CKPT, ABLATE, COLK, REL, SIG, False,
                                     SB=SB, SPLIT=SPLIT, PERSIST=PERSIST)
    else:
        win = 0.0
        for start_n in range(0, diag, BLOCK_N):
            acc, sig, u = _fwd_tile(acc, sig, u, ck_row + start_n // BLOCK_N, q, q_sq, t_q, offs_m, start_n, K, V, KSQ, T,
                                 k_base, v_base, kn_base, t_base, skn, svn, N, mu, v_inf, vfa, ea, mua, log_eta, kappa, CS,
                                 LB, zr,
                                 win, D2, DV, BLOCK_N, False, IEEE, CKPT, ABLATE, COLK, REL, SIG, SB=SB, SPLIT=SPLIT, PERSIST=PERSIST)
    for start_n in range(diag, tl.minimum(diag + BLOCK_M, N), BLOCK_N):
        acc, sig, u = _fwd_tile(acc, sig, u, ck_row + start_n // BLOCK_N, q, q_sq, t_q, offs_m, start_n, K, V, KSQ, T,
                             k_base, v_base, kn_base, t_base, skn, svn, N, mu, v_inf, vfa, ea, mua, log_eta, kappa, CS, LB,
                             zr,
                             win, D2, DV, BLOCK_N, True, IEEE, CKPT, ABLATE, COLK, REL, SIG, WINDOW, SB=SB, SPLIT=SPLIT, PERSIST=PERSIST)

    tl.store(ACC + b * sab + h * sah + offs_m[:, None] * san + offs_v[None, :], acc, mask=row_ok[:, None])
    tl.store(LOGSIG + bh * N + offs_m, tl.log(sig), mask=row_ok)
    tl.store(U + bh * N + offs_m, u, mask=row_ok)


# (BLOCK_M, BLOCK_N, num_warps, num_stages); BLOCK_M a multiple of BLOCK_N (the diagonal split). The scan keeps three
# more tile-sized values live than DKA-C's kernel, so narrower tiles than DKA-C's are tried first
_CONFIGS = [(64, 32, 4, 2), (64, 16, 4, 2), (64, 64, 4, 2), (64, 32, 8, 2), (128, 32, 8, 2), (128, 16, 8, 2),
            (128, 64, 8, 2), (32, 32, 4, 2), (32, 16, 4, 2), (64, 32, 4, 3), (128, 32, 4, 2), (64, 16, 8, 2),
            (64, 32, 2, 2), (32, 32, 2, 2), (64, 32, 4, 4), (128, 32, 4, 3)]
_TUNED = {}


def _launch(cfg, args, N, BH, meta):
    bm, bn, nw, ns = cfg
    _dka_fwd_kernel[(triton.cdiv(N, bm), BH)](*args, BLOCK_M=bm, BLOCK_N=bn, num_warps=nw, num_stages=ns, **meta)


def _tune(key, make_args, N, BH, meta):
    """The fastest of _CONFIGS for this shape (median of 20 timed launches after 3 warm-ups)."""
    best, best_ms = None, float("inf")
    for cfg in _CONFIGS:
        try:
            args = make_args(cfg[1])
            for _ in range(3):
                _launch(cfg, args, N, BH, meta)
            torch.cuda.synchronize()
            ts = []
            for _ in range(20):
                st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                st.record(); _launch(cfg, args, N, BH, meta); en.record(); torch.cuda.synchronize()
                ts.append(st.elapsed_time(en))
            ms = sorted(ts)[10]
        except OutOfResources:
            continue
        if ms < best_ms:
            best, best_ms = cfg, ms
    if best is None:
        raise RuntimeError(f"no kernel configuration fits for {key}")
    _TUNED[key] = best
    return best


def dka_fused_forward(q, k, v, t, q_sq, k_sq, mu, v_inf, log_eta_sq, kappa, config=None, checkpoints=False,
                      ablate=0, col=None, rel=None, sigmoid=False, win=None, sb=0, split=None, info=False,
                      persist=False):
    """
    (acc, log_sig[, ckpt][, u]) of the lean DKA forward pass (causal). q, k: [B, H, N, 2D]; v: [B, H, N, Dv] (same dtype);
    t: [B|1, N] increasing; q_sq, k_sq: [B, H, N]; mu, v_inf, log_eta_sq, kappa: [H]. acc [B, H, N, Dv] and log_sig
    [B, H, N] are float32; checkpoints=True also returns the variance entering each key tile, [B, H, N, cdiv(N, BN)],
    and the tile width BN (the backward's block_n).
    config: (BLOCK_M, BLOCK_N, num_warps, num_stages), else tuned per shape on first use. ablate (benchmarking only,
    wrong results): 1 skips the variance scan, 2 also the cumulative sum, to locate the kernel's cost.
    col = (cs, lb), each [B|1, H, N]: each key's precision scale and log bias (content-dependent noise), log R =
    log eta^2 + lb_j + kappa cs_j R^2.
    rel = (eta, lb, zr), each [B|1, H, N]: the rare relevance with the lag-dependent variance (_fwd_tile's REL),
    log R = lb_j - zr_i + c R^2 / s + beta log s, s = v_inf (1 - E^2) + eta_j^2, with log_eta_sq = beta and
    kappa = c [H]. sigmoid=True (with rel): the relevance, lb holding b_j (log R = log eta_j^2 + softplus(-x)).
    win [H] (time units, or None): each head's window; a row's filter does not observe keys older than it.
    sb (stick-breaking, the ladder's constant variance with the dot-product logit): 1 or 2 (2: keys j < i only);
    K_ij = sigmoid(zeta_h + kappa_h E_ij q_i . k_j) with log_eta_sq holding zeta_h (v_inf, q_sq, k_sq are not read;
    log_sig is then log v_inf).
    split = (v_f,a [H], eta_a,j^2 [B|1, H, N], mu_a [H]) (split_dynamics, with rel in the rare limit, or sb, whose
    logit then takes E_a): the residual and the test
    from the address block, R^2 = |k|^2 + E_a^2 |q|^2 - 2 E_a s and s = v_f,a (1 - E_a^2) + eta_a^2 with E_a =
    e^{-mu_a lag} (mu_a without gradient), while mu, v_inf (the filter's) and rel's eta, lb (R = eta_v^2 / w) are the
    value block's; None: s = v_inf (1 - E^2) + eta_j^2 and E in the residual.
    info=True also returns u [B, H, N] float32, u_i = sum_j alpha_ij E_ij^2 (the exact information is S_i = u_i /
    Sigma_i, a sum of positive terms; 1 / Sigma_i - 1 / v_inf cancels in float32 when the keys carry little weight).
    """
    B, H, N, D2 = q.shape
    DV = v.shape[-1]
    if sb and (col is not None or rel is not None or win is not None or ablate):
        raise ValueError("sb takes no col, rel, win or ablate")
    if split is not None and (sigmoid or (rel is None and not sb)):
        raise ValueError("split takes rel in the rare limit (sigmoid=False), or sb")
    q, k, v = (x if x.stride(-1) == 1 else x.contiguous() for x in (q, k, v))
    t = t.to(torch.float32).expand(B, N).contiguous()
    q_sq, k_sq = (x.to(torch.float32).contiguous() for x in (q_sq, k_sq))
    split = split if split is None else (split[0], split[1].to(torch.float32).expand(B, H, N), split[2])
    consts = [x.to(torch.float32).contiguous()
              for x in (mu, v_inf, *(split if split is not None else (v_inf, v_inf, mu)), log_eta_sq, kappa)]
    acc = torch.empty(B, H, N, DV, device=q.device, dtype=torch.float32)
    log_sig = torch.empty(B, H, N, device=q.device, dtype=torch.float32)
    u = torch.empty(B, H, N, device=q.device, dtype=torch.float32)
    colk, relk = col is not None, rel is not None
    if colk and relk:
        raise ValueError("col and rel are exclusive")
    cs, lb, zr = ((x.to(torch.float32).expand(B, H, N).contiguous() for x in (tuple(col) + (q_sq,) if colk else rel))
                  if colk or relk else (q_sq, q_sq, q_sq))               # dummy pointers when off
    meta = dict(D2=D2, DV=DV, IEEE=q.dtype == torch.float32, CKPT=checkpoints, ABLATE=ablate, COLK=colk, REL=relk,
                SIG=relk and sigmoid, WINDOW=win is not None, SB=sb, SPLIT=split is not None,
                PERSIST=split is not None and persist)
    wn = win.to(torch.float32).contiguous() if win is not None else consts[0]       # (a dummy pointer when off)

    def make_args(bn):
        nt = triton.cdiv(N, bn)
        ck = (torch.empty(B, H, N, nt, device=q.device, dtype=torch.float32) if checkpoints
              else torch.empty(1, device=q.device, dtype=torch.float32))
        return (q, k, v, t, q_sq, k_sq, *consts, acc, log_sig, ck, cs, lb, zr, wn, u,
                q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
                v.stride(0), v.stride(1), v.stride(2), acc.stride(0), acc.stride(1), acc.stride(2), t.stride(0),
                H, N, nt)

    if config is None:
        key = (N, D2, DV, q.dtype, B * H, torch.cuda.get_device_name(q.device), checkpoints, ablate, colk, relk,
               sigmoid, win is not None, sb, split is not None, split is not None and persist)
        config = _TUNED.get(key) or _tune(key, make_args, N, B * H, meta)
    args = make_args(config[1])
    _launch(config, args, N, B * H, meta)
    extra = (u,) if info else ()
    if checkpoints:
        return (acc, log_sig, args[15], config[1]) + extra
    return (acc, log_sig) + extra



# =====================================================================================================================
# Backward pass (the blocked reference's, dka/fused_dka_reference.py). One program per block of BLOCK_M rows of one
# (batch, head) visits the key tiles from the diagonal down to the first, recomputing each tile from the variance that
# entered it (the forward's checkpoints), and carries per row: r, the sum of log2(1 - K) - mu2 dt over the later tiles
# (so alpha E = K 2^{r + D_e - D_c}); suf, the sum over the later tiles of G = (dacc . v) alpha E; and lam_in, the
# gradient of the variance at the tile's last key from the later keys. In a tile:
#   d ell_c   = sum_{j < c} G = (Gtot - suf - sum_tile G) + (in-tile exclusive prefix of G),  Gtot = dacc . acc
#   Sigma^-_c = mu_bar Sigma_{c-1} + v1 (Sigma_{c-1} the previous column, by a shift), 1 - K = 1 / (1 + Sigma^- / R):
#               no cancellation as K -> 1 (1 - Sigma / R and the terms ~ K / (1 - K) below lose every digit there)
#   direct_c  = ((G + dlogSig [own key]) (1 - K) - d ell K) / Sigma^-, the key's own share of dL/dSigma^-_c
#   m_c       = dL/dSigma_{c-1} from key c on, by the reverse affine scan m_c = f'_c m_{c+1} + mu_bar direct_c,
#               f' = mu_bar (1 - K)^2, from m = lam_in after the tile's last key (0 after a row's own key); the carry
#               to the left is m at the tile's first key, and lam'_c = m_{c+1} (a shift) is dL/dSigma_c from later keys
#   dSigma^-  = direct + lam' (1 - K)^2;   dlog R = -G (1 - K) + (d ell + dlogSig [own key] + lam' Sigma) K
#   mu, v_inf through mu_bar, v1:  dmu += -2 dt dSigma^- (Sigma^- - v_inf), dv_inf += dSigma^- (1 - mu_bar); the
#               initial variance v_inf takes the final carry
# then through log R = log eta^2 + kappa R^2 and R^2 = |k|^2 + E^2 |q|^2 - 2 E s as in DKA-C's backward. dq is kept
# in registers; dk, dv, d|k|^2 and the per-(batch, head) scalars are added atomically (float32, relaxed: a sum needs
# no ordering, and acquire-release atomics fence memory at every add).
# =====================================================================================================================

@triton.jit
def _affine_combine(a1, b1, a2, b2):
    """Composite of affine maps x -> a x + b along a reverse scan: (a1, b1) the maps of the later keys composed so far,
    (a2, b2) the earlier key's; the earlier map applies last (m_c = a_c m_{c+1} + b_c)."""
    return a2 * a1, a2 * b1 + b2


@triton.jit
def _bwd_tile(dq, dq_sq, r, suf, lam_in, g_mu, g_vinf, g_vfa, g_ea, g_eta, g_kap, g_z,
              q, q_sq, t_q, g_acc, du, gtot, dls, offs_m, start_n, ck_row, K, V, KSQ, T, DK, DVV, DKSQ,
              k_base, v_base, kn_base, t_base, dk_base, dv_base, skn, svn, sdkn, sdvn, N,
              mu, v_inf, vfa, ea, mua, log_eta, kappa, CS, LB, DCS, DLB, zr, win,
              D2: tl.constexpr, DV: tl.constexpr, BLOCK_N: tl.constexpr, MASK: tl.constexpr, IEEE: tl.constexpr,
              NEED_MU: tl.constexpr, ABLATE: tl.constexpr = 0, COLK: tl.constexpr = False, REL: tl.constexpr = False,
              SIG: tl.constexpr = False, WINDOW: tl.constexpr = False, SB: tl.constexpr = 0,
              SPLIT: tl.constexpr = False, INFO: tl.constexpr = False, PERSIST: tl.constexpr = False):
    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D2)
    offs_v = tl.arange(0, DV)
    row_ok = offs_m < N
    col_ok = offs_n < N
    k = tl.load(K + k_base + offs_n[:, None] * skn + offs_d[None, :], mask=col_ok[:, None], other=0.0)
    v = tl.load(V + v_base + offs_n[:, None] * svn + offs_v[None, :], mask=col_ok[:, None], other=0.0)
    k_sq = tl.load(KSQ + kn_base + offs_n, mask=col_ok, other=0.0)
    t_k = tl.load(T + t_base + offs_n, mask=col_ok, other=0.0)
    t_km1 = tl.load(T + t_base + tl.maximum(offs_n - 1, 0), mask=col_ok, other=0.0)
    if COLK or REL:
        cs = tl.load(CS + kn_base + offs_n, mask=col_ok, other=1.0)
        lb = tl.load(LB + kn_base + offs_n, mask=col_ok, other=0.0)
    # the variance entering the tile, for the rows that have reached it (the forward writes no checkpoint for a
    # tile after a row's own when its row blocks are narrower than these)
    sig_in = tl.load(ck_row + start_n // BLOCK_N, mask=row_ok & (offs_m >= start_n), other=1.0)
    if WINDOW:      # rows whose window starts after the tile: the prior (the forward, whose row blocks may differ,
        t_last = tl.load(T + t_base + tl.minimum(start_n + BLOCK_N - 1, N - 1))   # may have skipped the tile for them)
        sig_in = tl.where(t_q - t_last > win, v_inf, sig_in)

    # --- recompute the tile (as the forward) ---
    mu2 = mu * LOG2E
    dt = t_k - t_km1
    decay = tl.exp2(-mu2 * dt)
    mb = decay * decay
    v1 = -v_inf * libdevice.expm1(-2.0 * mu * dt)
    if IEEE:
        s = tl.dot(q, tl.trans(k), input_precision="ieee")
    else:
        s = tl.dot(q, tl.trans(k))
    if MASK or NEED_MU:
        lag = tl.maximum(t_q[:, None] - t_k[None, :], 0.0)
    if MASK:
        e = tl.exp2(-mu2 * lag)
    else:                                        # below the diagonal: the outer product of the forward
        t_ref = tl.max(t_k, 0)
        e = tl.exp2(-mu2 * (t_q - t_ref))[:, None] * tl.exp2(-mu2 * (t_ref - t_k))[None, :]
    if SPLIT and PERSIST:                        # (as the forward)
        ek = tl.zeros_like(t_k)[None, :] + 1.0
    elif SPLIT:                                  # the address block's E_a, as the forward (no mu_a gradient)
        mua2 = mua * LOG2E
        if MASK:
            ek = tl.exp2(-mua2 * lag)
        else:
            ek = tl.exp2(-mua2 * (t_q - t_ref))[:, None] * tl.exp2(-mua2 * (t_ref - t_k))[None, :]
    else:
        ek = e
    if SB > 0:      # stick-breaking (as the forward): K = sigmoid(x), x = zeta_h + kappa_h E s, no variance
        valid = col_ok[None, :] & row_ok[:, None]
        if SB == 2:
            valid = valid & (offs_n[None, :] < offs_m[:, None])
        else:
            valid = valid & (offs_n[None, :] <= offs_m[:, None])
        x2 = (log_eta + kappa * ek * s) * LOG2E
        kg = 1.0 / (1.0 + tl.exp2(-x2))
        omk = 1.0 / (1.0 + tl.exp2(x2))
        ell = tl.where(valid, -(tl.maximum(x2, 0.0) + tl.log2(1.0 + tl.exp2(-tl.abs(x2)))) - mu2 * dt[None, :], 0.0)
    else:
        r2_raw = k_sq[None, :] + ek * ek * q_sq[:, None] - 2.0 * ek * s
        r2 = tl.maximum(r2_raw, 0.0)
        if REL:
            if SPLIT:
                sv = vfa * (1.0 - ek * ek) + tl.load(ea + kn_base + offs_n, mask=col_ok, other=1.0)[None, :]
            else:
                sv = v_inf * (1.0 - e * e) + cs[None, :]
            inv_s = 1.0 / sv
            if SIG:                                  # log R = log eta_j^2 + softplus(-x)
                x2 = (zr[:, None] + lb[None, :]) * LOG2E - (kappa * LOG2E) * (r2 * inv_s) - log_eta * tl.log2(sv)
                log2_r_raw = tl.log2(cs)[None, :] + tl.maximum(-x2, 0.0) + tl.log2(1.0 + tl.exp2(-tl.abs(x2)))
            else:                                    # log R = lb_j - zeta_i + c R^2 / s + beta log s
                log2_r_raw = ((lb[None, :] - zr[:, None]) * LOG2E + (kappa * LOG2E) * (r2 * inv_s)
                              + log_eta * tl.log2(sv))
        elif COLK:
            log2_r_raw = (log_eta * LOG2E + lb[None, :] * LOG2E) + (kappa * LOG2E) * (r2 * cs[None, :])
        else:
            log2_r_raw = log_eta * LOG2E + (kappa * LOG2E) * r2
        valid = col_ok[None, :] & (offs_n[None, :] <= offs_m[:, None]) & row_ok[:, None]
        seen = valid                                 # keys the row's variance recursion passes through
        if WINDOW:      # keys older than the window: not observed (no weight), but the variance still passes them
            valid = valid & (t_q[:, None] - t_k[None, :] <= win)
        if REL and not SIG:                          # the log-weight cap (LOG_W_MAX): R >= eta_j^2 e^-10
            log2_r_lo = tl.log2(cs)[None, :] - LOG_W_MAX * LOG2E
        else:
            log2_r_lo = -3.0e38
        log2_r = tl.where(valid, tl.minimum(tl.maximum(log2_r_raw, log2_r_lo), LOG_R_MAX * LOG2E), LOG_R_MAX * LOG2E)
        inv_r = tl.exp2(-log2_r)
        one_m = 1.0 / (v1[None, :] * inv_r + 1.0)
        rho = inv_r * one_m
        a = mb[None, :] * one_m
        b = v1[None, :] * one_m
        c = mb[None, :] * rho
        if ABLATE & 1 == 0:           # (ABLATE, benchmarking only: bit 1 skips this scan, 2 the adjoint's, 4 the atomics)
            a, b, c = tl.associative_scan((a, b, c), 1, _moebius_combine)
        sigma = libdevice.fast_dividef(a * sig_in[:, None] + b, c * sig_in[:, None] + 1.0)
        sm = mb[None, :] * _shift(sigma, sig_in, False) + v1[None, :]           # Sigma^- (as the forward)
        xr = sm * inv_r
        omk_raw = 1.0 / (1.0 + xr)
        kg = xr * omk_raw
        sigma = sm * omk_raw
        omk = tl.maximum(omk_raw, OMK_MIN)                                          # as the forward (OMK_MIN)
        ell = tl.where(valid, tl.log2(omk) - mu2 * dt[None, :], 0.0)
    d = tl.cumsum(ell, 1)
    d_e = tl.sum(ell, 1)
    ae = tl.where(valid, kg * tl.exp2(r[:, None] + d_e[:, None] - d), 0.0)       # alpha E of the pair

    # --- the values, and the gradient of each pair's log weight ---
    vf = v.to(tl.float32)
    if IEEE:
        gv = tl.dot(g_acc, tl.trans(vf), input_precision="ieee")
        dv_t = tl.dot(tl.trans(ae), g_acc, input_precision="ieee")
    else:
        gv = tl.dot(g_acc, tl.trans(vf))
        dv_t = tl.dot(tl.trans(ae), g_acc)
    if INFO:                                     # u_i = sum_j alpha E e: the pair's alpha E also takes du_i e_ij
        gv = gv + du[:, None] * e
    if ABLATE & 4 == 0:
        tl.atomic_add(DVV + dv_base + offs_n[:, None] * sdvn + offs_v[None, :], dv_t, mask=col_ok[:, None], sem="relaxed")
    G = gv * ae
    tot = tl.sum(G, 1)
    g_ell = tl.where(valid, (gtot - suf - tot)[:, None] + (tl.cumsum(G, 1) - G), 0.0)
    if NEED_MU:
        g_mu -= tl.sum(g_ell * dt[None, :], 1)
        if INFO:                                 # u through e = e^{-mu lag}
            g_mu -= tl.sum(du[:, None] * ae * e * lag, 1)

    if SB > 0:      # dL/dx = G (1 - K) - d ell K (d log K / dx = 1 - K, d log(1 - K) / dx = -K); dzeta, dkappa
        g_x = tl.where(valid, G * omk - g_ell * kg, 0.0)
        g_eta += tl.sum(g_x, 1)
        g_kap += tl.sum(g_x * ek * s, 1)
        ds = g_x * (kappa * ek)
        if NEED_MU and not SPLIT:                                                             # x through E = e^{-mu lag}
            g_mu -= tl.sum(ds * s * lag, 1)
    else:
        # --- the adjoint of the variance recursion ---
        # In terms of the later keys' share lam' = m_{c+1} = dL/dSigma_c through Sigma_{c+1} (the next column of the
        # reverse scan), without the terms ~ K / (1 - K) that cancel in pairs (and without dividing by (1 - K)^2):
        #   dL/dSigma^-_c = (G (1 - K) - d ell K + dls (1 - K) [own key]) / Sigma^- + lam' (1 - K)^2,
        #   dL/dlog R_c   = -G (1 - K) + d ell K + dls K [own key] + lam' K Sigma_c,
        # with d ell dropped where 1 - K is floored (as the forward's constant log(1 - K) there)
        own = (offs_n[None, :] == offs_m[:, None]) & valid
        g_ell_k = tl.where(omk_raw > OMK_MIN, g_ell, 0.0)
        g_own = tl.where(own, dls[:, None], 0.0)
        direct = libdevice.fast_dividef((G + g_own) * omk_raw - g_ell_k * kg, sm)   # the key's own share of dSigma^-
        o2 = omk_raw * omk_raw
        sa = tl.where(seen, mb[None, :] * o2, 0.0)
        sb = tl.where(seen, mb[None, :] * direct, 0.0)
        if ABLATE & 2 == 0:
            sa, sb = tl.associative_scan((sa, sb), 1, _affine_combine, reverse=True)
        m = sa * lam_in[:, None] + sb                                               # dL/dSigma_{c-1} from key c on
        lam_next = tl.where(seen, _shift(m, lam_in, True), 0.0)                     # lam' = m_{c+1}
        lam_out = tl.sum(tl.where(offs_n[None, :] == start_n, m, 0.0), 1)            # the carry to the left
        dsm = tl.where(seen, direct + lam_next * o2, 0.0)                           # dL/dSigma^-
        if NEED_MU:
            g_mu += tl.sum(-2.0 * dt[None, :] * dsm * (sm - v_inf), 1)
        g_vinf += tl.sum(dsm * (1.0 - mb[None, :]), 1)

        # --- through log R = log eta^2 + kappa R^2 (unclamped), R^2 = |k|^2 + E^2 |q|^2 - 2 E s (positive) ---
        dlogr = tl.where(valid & (log2_r_raw < LOG_R_MAX * LOG2E) & (log2_r_raw > log2_r_lo),
                         -G * omk_raw + (g_ell_k + g_own + lam_next * sigma) * kg, 0.0)
        if REL:      # through x (G_x = dL/dx): g_eta, g_kap carry dbeta, dc; per key dlb_j and deta_j (in DCS)
            if SIG:                                  # dlogR / dx = -sigmoid(-x) = -1 / (1 + 2^x2)
                g_x = -dlogr / (1.0 + tl.exp2(x2))
            else:                                    # dlogR / dx = -1
                g_x = -dlogr
            g_eta += tl.sum(-g_x * (tl.log2(sv) / LOG2E), 1)
            g_kap += tl.sum(-g_x * (r2 * inv_s), 1)
            g_z += tl.sum(g_x, 1)
            gs = g_x * (kappa * r2 * inv_s - log_eta) * inv_s                           # dL/ds
            if SPLIT:                                # s is the address block's: to v_f,a, and to each eta_a,j^2 in DCS
                g_vfa += tl.sum(gs * (1.0 - ek * ek), 1)
            else:
                g_vinf += tl.sum(gs * (1.0 - e * e), 1)
                if NEED_MU:                                                         # s through E = e^{-mu lag}
                    g_mu += tl.sum(gs * (2.0 * v_inf) * e * e * lag, 1)
            if ABLATE & 4 == 0:
                if SIG:                              # LB = b_j; eta_j^2 also enters log R directly, as log eta_j^2
                    tl.atomic_add(DLB + kn_base + offs_n, tl.sum(g_x, 0), mask=col_ok, sem="relaxed")
                    tl.atomic_add(DCS + kn_base + offs_n, tl.sum(gs, 0) + tl.sum(dlogr, 0) / cs, mask=col_ok, sem="relaxed")
                else:                                # LB = log eta_j^2 - b_j
                    tl.atomic_add(DLB + kn_base + offs_n, tl.sum(dlogr, 0), mask=col_ok, sem="relaxed")
                    # dL/ds per key: deta_j^2 (SPLIT: deta_a,j^2; CS = eta_v,j^2 then enters only the cap)
                    tl.atomic_add(DCS + kn_base + offs_n, tl.sum(gs, 0), mask=col_ok, sem="relaxed")
            dr2 = tl.where(r2_raw > 0.0, (-kappa * g_x) * inv_s, 0.0)
        elif COLK:
            g_eta += tl.sum(dlogr, 1)                     # per key: dlb_j = sum_i dlogR, dcs_j = sum_i dlogR kappa R^2 (atomic over row blocks)
            if ABLATE & 4 == 0:
                tl.atomic_add(DLB + kn_base + offs_n, tl.sum(dlogr, 0), mask=col_ok, sem="relaxed")
                tl.atomic_add(DCS + kn_base + offs_n, tl.sum(dlogr * (kappa * r2), 0), mask=col_ok, sem="relaxed")
            g_kap += tl.sum(dlogr * (r2 * cs[None, :]), 1)
            dr2 = tl.where(r2_raw > 0.0, (kappa * dlogr) * cs[None, :], 0.0)
        else:
            g_eta += tl.sum(dlogr, 1)
            g_kap += tl.sum(dlogr * r2, 1)
            dr2 = tl.where(r2_raw > 0.0, kappa * dlogr, 0.0)
        if ABLATE & 4 == 0:
            tl.atomic_add(DKSQ + kn_base + offs_n, tl.sum(dr2, 0), mask=col_ok, sem="relaxed")
        dq_sq += tl.sum(dr2 * ek * ek, 1)
        ds = -2.0 * ek * dr2
        if NEED_MU and not SPLIT:                    # (SPLIT: the residual takes E_a, without mu)
            g_mu -= tl.sum(dr2 * (2.0 * e * q_sq[:, None] - 2.0 * s) * e * lag, 1)
    kf = k.to(tl.float32)
    qf = q.to(tl.float32)
    if IEEE:
        dq += tl.dot(ds, kf, input_precision="ieee")
        dk_t = tl.dot(tl.trans(ds), qf, input_precision="ieee")
    else:
        dq += tl.dot(ds, kf)
        dk_t = tl.dot(tl.trans(ds), qf)
    if ABLATE & 4 == 0:
        tl.atomic_add(DK + dk_base + offs_n[:, None] * sdkn + offs_d[None, :], dk_t, mask=col_ok[:, None], sem="relaxed")

    active = offs_m >= start_n
    r = r + d_e
    suf = suf + tot
    if SB == 0:
        lam_in = tl.where(active, lam_out, lam_in)
    return dq, dq_sq, r, suf, lam_in, g_mu, g_vinf, g_vfa, g_ea, g_eta, g_kap, g_z


@triton.jit
def _dka_bwd_kernel(Q, K, V, T, QSQ, KSQ, MU, VINF, VFA, EA, MUA, LOGETA, KAPPA, ACC, DACC, DLOGSIG, CK,
                    DQ, DK, DVV, DQSQ, DKSQ, GPAR, CS, LB, DCS, DLB, ZR, DZR, WIN, U, DU,
                    sqb, sqh, sqn, skb, skh, skn, svb, svh, svn, sab, sah, san, stb,
                    sdkb, sdkh, sdkn, sdvb, sdvh, sdvn, H, N, NT,
                    D2: tl.constexpr, DV: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                    IEEE: tl.constexpr, NEED_MU: tl.constexpr, ABLATE: tl.constexpr = 0, COLK: tl.constexpr = False,
                    REL: tl.constexpr = False, SIG: tl.constexpr = False, WINDOW: tl.constexpr = False,
                    SB: tl.constexpr = 0, SPLIT: tl.constexpr = False,
                    INFO: tl.constexpr = False, PERSIST: tl.constexpr = False):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D2)
    offs_v = tl.arange(0, DV)
    row_ok = offs_m < N

    q = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * sqn + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    q_sq = tl.load(QSQ + bh * N + offs_m, mask=row_ok, other=0.0)
    t_q = tl.load(T + b * stb + tl.minimum(offs_m, N - 1))     # (padding rows: the last position, so E <= 1)
    a_ptr = b * sab + h * sah + offs_m[:, None] * san + offs_v[None, :]
    g_acc = tl.load(DACC + a_ptr, mask=row_ok[:, None], other=0.0)
    gtot = tl.sum(g_acc * tl.load(ACC + a_ptr, mask=row_ok[:, None], other=0.0), 1)
    dls = tl.load(DLOGSIG + bh * N + offs_m, mask=row_ok, other=0.0)
    if INFO:                                     # u's gradient: G = (dacc . v + du e) alpha E, Gtot = dacc . acc + du u
        du = tl.load(DU + bh * N + offs_m, mask=row_ok, other=0.0)
        gtot += du * tl.load(U + bh * N + offs_m, mask=row_ok, other=0.0)
    else:
        du = tl.zeros([BLOCK_M], dtype=tl.float32)
    mu = tl.load(MU + h)
    v_inf = tl.load(VINF + h)
    vfa = tl.load(VFA + h)
    ea = EA                                      # SPLIT: each key's eta_a,j^2, read by the tiles
    mua = tl.load(MUA + h)
    log_eta = tl.load(LOGETA + h)
    kappa = tl.load(KAPPA + h)
    if REL:
        zr = tl.load(ZR + bh * N + offs_m, mask=row_ok, other=0.0)
    else:
        zr = 0.0
    k_base, v_base, kn_base, t_base = b * skb + h * skh, b * svb + h * svh, bh * N, b * stb
    dk_base, dv_base = b * sdkb + h * sdkh, b * sdvb + h * sdvh
    ck_row = CK + (bh * N + tl.minimum(offs_m, N - 1)) * NT

    dq = tl.zeros([BLOCK_M, D2], dtype=tl.float32)
    dq_sq = tl.zeros([BLOCK_M], dtype=tl.float32)
    r = tl.zeros([BLOCK_M], dtype=tl.float32)
    suf = tl.zeros([BLOCK_M], dtype=tl.float32)
    lam_in = tl.zeros([BLOCK_M], dtype=tl.float32)
    g_mu = tl.zeros([BLOCK_M], dtype=tl.float32)          # per-row sums of the per-head gradients
    g_vinf = tl.zeros([BLOCK_M], dtype=tl.float32)
    g_vfa = tl.zeros([BLOCK_M], dtype=tl.float32)        # SPLIT: the address block's v_f,a and eta_a^2
    g_ea = tl.zeros([BLOCK_M], dtype=tl.float32)
    g_eta = tl.zeros([BLOCK_M], dtype=tl.float32)
    g_kap = tl.zeros([BLOCK_M], dtype=tl.float32)
    g_z = tl.zeros([BLOCK_M], dtype=tl.float32)          # REL: dzeta_i
    diag = pid_m * BLOCK_M
    if WINDOW:      # as the forward: tiles before every row's window skipped, tiles across a window's edge masked
        win = tl.load(WIN + h)
        t_row0 = tl.load(T + b * stb + tl.minimum(diag, N - 1))
        t_row1 = tl.load(T + b * stb + tl.minimum(diag + BLOCK_M - 1, N - 1))
        first = diag * 0
        for s in range(0, diag, BLOCK_N):
            first = tl.where(t_row0 - tl.load(T + b * stb + s + BLOCK_N - 1) > win, s + BLOCK_N, first)
    else:
        win = 0.0
        first = diag * 0
    n_diag = tl.cdiv(tl.minimum(diag + BLOCK_M, N) - diag, BLOCK_N)
    for idx in range(0, n_diag):                 # the diagonal tiles, last first
        start_n = diag + (n_diag - 1 - idx) * BLOCK_N
        dq, dq_sq, r, suf, lam_in, g_mu, g_vinf, g_vfa, g_ea, g_eta, g_kap, g_z = _bwd_tile(
            dq, dq_sq, r, suf, lam_in, g_mu, g_vinf, g_vfa, g_ea, g_eta, g_kap, g_z, q, q_sq, t_q, g_acc, du, gtot, dls,
            offs_m, start_n,
            ck_row, K, V, KSQ, T, DK, DVV, DKSQ, k_base, v_base, kn_base, t_base, dk_base, dv_base, skn, svn, sdkn,
            sdvn, N, mu, v_inf, vfa, ea, mua, log_eta, kappa, CS, LB, DCS, DLB, zr, win, D2, DV, BLOCK_N, True, IEEE,
            NEED_MU,
            ABLATE, COLK, REL, SIG, WINDOW, SB=SB, SPLIT=SPLIT, INFO=INFO, PERSIST=PERSIST)
    n_below = (diag - first) // BLOCK_N
    for idx in range(0, n_below):                # the tiles below the diagonal (from the first in a window), last first
        start_n = first + (n_below - 1 - idx) * BLOCK_N
        if WINDOW:
            if t_row1 - tl.load(T + b * stb + start_n) > win:
                dq, dq_sq, r, suf, lam_in, g_mu, g_vinf, g_vfa, g_ea, g_eta, g_kap, g_z = _bwd_tile(
                    dq, dq_sq, r, suf, lam_in, g_mu, g_vinf, g_vfa, g_ea, g_eta, g_kap, g_z, q, q_sq, t_q, g_acc, du,
                    gtot, dls, offs_m,
                    start_n, ck_row, K, V, KSQ, T, DK, DVV, DKSQ, k_base, v_base, kn_base, t_base, dk_base, dv_base,
                    skn, svn, sdkn, sdvn, N, mu, v_inf, vfa, ea, mua, log_eta, kappa, CS, LB, DCS, DLB, zr, win, D2, DV,
                    BLOCK_N,
                    True, IEEE, NEED_MU, ABLATE, COLK, REL, SIG, True, SB=SB, SPLIT=SPLIT, INFO=INFO, PERSIST=PERSIST)
            else:
                dq, dq_sq, r, suf, lam_in, g_mu, g_vinf, g_vfa, g_ea, g_eta, g_kap, g_z = _bwd_tile(
                    dq, dq_sq, r, suf, lam_in, g_mu, g_vinf, g_vfa, g_ea, g_eta, g_kap, g_z, q, q_sq, t_q, g_acc, du,
                    gtot, dls, offs_m,
                    start_n, ck_row, K, V, KSQ, T, DK, DVV, DKSQ, k_base, v_base, kn_base, t_base, dk_base, dv_base,
                    skn, svn, sdkn, sdvn, N, mu, v_inf, vfa, ea, mua, log_eta, kappa, CS, LB, DCS, DLB, zr, win, D2, DV,
                    BLOCK_N,
                    False, IEEE, NEED_MU, ABLATE, COLK, REL, SIG, False, SB=SB, SPLIT=SPLIT, INFO=INFO, PERSIST=PERSIST)
        else:
            dq, dq_sq, r, suf, lam_in, g_mu, g_vinf, g_vfa, g_ea, g_eta, g_kap, g_z = _bwd_tile(
                dq, dq_sq, r, suf, lam_in, g_mu, g_vinf, g_vfa, g_ea, g_eta, g_kap, g_z, q, q_sq, t_q, g_acc, du, gtot,
                dls, offs_m,
                start_n, ck_row, K, V, KSQ, T, DK, DVV, DKSQ, k_base, v_base, kn_base, t_base, dk_base, dv_base, skn,
                svn, sdkn, sdvn, N, mu, v_inf, vfa, ea, mua, log_eta, kappa, CS, LB, DCS, DLB, zr, win, D2, DV, BLOCK_N,
                False, IEEE,
                NEED_MU, ABLATE, COLK, REL, SIG, SB=SB, SPLIT=SPLIT, INFO=INFO, PERSIST=PERSIST)
    if SB == 0:
        g_vinf += tl.where(row_ok, lam_in, 0.0)                                # the variance entering the first tile

    tl.store(DQ + (bh * N + offs_m[:, None]) * D2 + offs_d[None, :], dq, mask=row_ok[:, None])
    tl.store(DQSQ + bh * N + offs_m, dq_sq, mask=row_ok)
    if REL:
        tl.store(DZR + bh * N + offs_m, g_z, mask=row_ok)
    tl.atomic_add(GPAR + bh * 6 + 0, tl.sum(g_mu, 0), sem="relaxed")
    tl.atomic_add(GPAR + bh * 6 + 1, tl.sum(g_vinf, 0), sem="relaxed")
    tl.atomic_add(GPAR + bh * 6 + 2, tl.sum(g_eta, 0), sem="relaxed")
    tl.atomic_add(GPAR + bh * 6 + 3, tl.sum(g_kap, 0), sem="relaxed")
    if SPLIT:
        tl.atomic_add(GPAR + bh * 6 + 4, tl.sum(g_vfa, 0), sem="relaxed")


# (BLOCK_M, num_warps, num_stages); BLOCK_N is the forward's (the checkpoints' layout)
_BWD_CONFIGS = [(64, 4, 2), (32, 4, 2), (64, 8, 2), (32, 2, 2), (128, 8, 2), (64, 4, 1), (32, 4, 1)]
_BWD_TUNED = {}


def dka_fused_backward(q, k, v, t, q_sq, k_sq, mu, v_inf, log_eta_sq, kappa, acc, ckpt, dacc, dlog_sig, block_n,
                       config=None, need_mu=True, ablate=0, col=None, rel=None, sigmoid=False, win=None, sb=0,
                       split=None, u=None, du=None, persist=False):
    """
    Gradients of dka_fused_forward(..., checkpoints=True) for upstream (dacc, dlog_sig), with the forward's tile width
    block_n (the checkpoints' layout). Returns dq, dk, dv [B, H, N, .] float32 (including the paths through |q|^2 and
    |k|^2, computed from q and k), and dmu, dv_inf, dlog_eta_sq, dkappa [H] (summed over the batch).
    config: (BLOCK_M, num_warps, num_stages), BLOCK_M a multiple of block_n; else tuned per shape on first use.
    need_mu=False skips the decay's gradient (returned as zeros), as when mu is a fixed buffer.
    col = (cs, lb) as in dka_fused_forward: their gradients dcs, dlb [B, H, N] are then appended to the returns.
    rel = (eta, lb, zr) as in dka_fused_forward: their gradients deta, dlb, dzr [B, H, N] are appended instead, and
    dlog_eta_sq, dkappa are dbeta, dc. win [H] or None: the forward's windows. sb as dka_fused_forward: dlog_eta_sq
    is then dzeta (dv_inf zero). split as dka_fused_forward (with rel): dv_f,a [H] and deta_a,j^2 [B, H, N] are then
    appended (and deta, for rel's eta = eta_v,j^2 in the cap alone, is zero).
    u, du [B, H, N]: the forward's u (info=True) and its upstream gradient (None: u was not used).
    """
    B, H, N, D2 = q.shape
    DV = v.shape[-1]
    q, k, v = (x if x.stride(-1) == 1 else x.contiguous() for x in (q, k, v))
    t = t.to(torch.float32).expand(B, N).contiguous()
    q_sq, k_sq = (x.to(torch.float32).contiguous() for x in (q_sq, k_sq))
    split = split if split is None else (split[0], split[1].to(torch.float32).expand(B, H, N), split[2])
    consts = [x.to(torch.float32).contiguous()
              for x in (mu, v_inf, *(split if split is not None else (v_inf, v_inf, mu)), log_eta_sq, kappa)]
    acc, dacc = acc.contiguous(), dacc.to(torch.float32).contiguous()
    dlog_sig = dlog_sig.to(torch.float32).contiguous()
    info = du is not None
    if info:
        u, du = u.contiguous(), du.to(torch.float32).contiguous()
    nt = ckpt.shape[-1]
    if nt != triton.cdiv(N, block_n):
        raise ValueError(f"checkpoints for {nt} tiles do not match block_n={block_n}")
    colk, relk = col is not None, rel is not None
    cs, lb, zr = ((x.to(torch.float32).expand(B, H, N).contiguous() for x in (tuple(col) + (q_sq,) if colk else rel))
                  if colk or relk else (q_sq, q_sq, q_sq))

    def run(cfg):
        bm, nw, ns = cfg
        dq = torch.empty(B, H, N, D2, device=q.device, dtype=torch.float32)
        dk = torch.zeros(B, H, N, D2, device=q.device, dtype=torch.float32)
        dv = torch.zeros(B, H, N, DV, device=q.device, dtype=torch.float32)
        dq_sq = torch.empty(B, H, N, device=q.device, dtype=torch.float32)
        dk_sq = torch.zeros(B, H, N, device=q.device, dtype=torch.float32)
        gpar = torch.zeros(B * H, 6, device=q.device, dtype=torch.float32)
        dcs, dlb = ((torch.zeros(B, H, N, device=q.device, dtype=torch.float32) for _ in range(2)) if colk or relk
                    else (gpar, gpar))                                 # dummy pointers when off
        dzr = torch.zeros(B, H, N, device=q.device, dtype=torch.float32) if relk else gpar
        wn = win.to(torch.float32).contiguous() if win is not None else gpar   # (a dummy pointer when off)
        _dka_bwd_kernel[(triton.cdiv(N, bm), B * H)](
            q, k, v, t, q_sq, k_sq, *consts, acc, dacc, dlog_sig, ckpt, dq, dk, dv, dq_sq, dk_sq, gpar, cs, lb, dcs, dlb,
            zr, dzr, wn, *((u, du) if info else (gpar, gpar)),
            q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2), acc.stride(0), acc.stride(1), acc.stride(2), t.stride(0),
            dk.stride(0), dk.stride(1), dk.stride(2), dv.stride(0), dv.stride(1), dv.stride(2), H, N, nt,
            D2=D2, DV=DV, BLOCK_M=bm, BLOCK_N=block_n, IEEE=q.dtype == torch.float32, NEED_MU=need_mu,
            ABLATE=ablate, COLK=colk, REL=relk, SIG=relk and sigmoid, WINDOW=win is not None, SB=sb,
            SPLIT=split is not None, INFO=info, PERSIST=split is not None and persist, num_warps=nw, num_stages=ns)
        return dq, dk, dv, dq_sq, dk_sq, gpar, dcs, dlb, dzr

    if config is None:
        key = (N, D2, DV, q.dtype, B * H, block_n, torch.cuda.get_device_name(q.device), need_mu, ablate, colk, relk,
               sigmoid, win is not None, sb, split is not None, info, split is not None and persist)
        config = _BWD_TUNED.get(key)
        if config is None:
            best, best_ms = None, float("inf")
            for cfg in _BWD_CONFIGS:
                if cfg[0] % block_n:
                    continue
                try:
                    for _ in range(2):
                        run(cfg)
                    torch.cuda.synchronize()
                    ts = []
                    for _ in range(5):
                        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        st.record(); run(cfg); en.record(); torch.cuda.synchronize()
                        ts.append(st.elapsed_time(en))
                    ms = sorted(ts)[2]
                except OutOfResources:
                    continue
                if ms < best_ms:
                    best, best_ms = cfg, ms
            if best is None:
                raise RuntimeError(f"no backward configuration fits for {key}")
            config = _BWD_TUNED[key] = best
    dq, dk, dv, dq_sq, dk_sq, gpar, dcs, dlb, dzr = run(config)
    dq = dq + 2 * q.float() * dq_sq[..., None]
    dk = dk + 2 * k.float() * dk_sq[..., None]
    g = gpar.view(B, H, 6).sum(0)
    if colk:
        return dq, dk, dv, g[:, 0], g[:, 1], g[:, 2], g[:, 3], dcs, dlb
    if relk and split is not None:                       # DCS holds deta_a,j^2
        return dq, dk, dv, g[:, 0], g[:, 1], g[:, 2], g[:, 3], torch.zeros_like(dcs), dlb, dzr, g[:, 4], dcs
    if relk:
        return dq, dk, dv, g[:, 0], g[:, 1], g[:, 2], g[:, 3], dcs, dlb, dzr
    return dq, dk, dv, g[:, 0], g[:, 1], g[:, 2], g[:, 3]



# =====================================================================================================================
# Autograd and the layer's interface
# =====================================================================================================================

class FusedDKALean(torch.autograd.Function):
    """(acc, log_sig, u) of the lean DKA kernel with the Triton forward and backward. q, k, v [B, H, N, 2D | Dv] (one
    dtype), t [B|1, N] (no gradient), mu, v_inf, log_eta_sq, kappa [H]; optionally cs, lb [B|1, H, N], each key's
    precision scale and log bias (content-dependent noise: log R = log eta^2 + lb_j + kappa cs_j R^2). The decay's
    gradient is computed only when mu needs one (it is a fixed buffer in every preset)."""

    @staticmethod
    def forward(ctx, q, k, v, t, mu, v_inf, log_eta_sq, kappa, cs=None, lb=None, win=None):
        q_sq, k_sq = q.float().pow(2).sum(-1), k.float().pow(2).sum(-1)
        col = None if cs is None else (cs, lb)
        acc, log_sig, ckpt, block_n, u = dka_fused_forward(q, k, v, t, q_sq, k_sq, mu, v_inf, log_eta_sq, kappa,
                                                           checkpoints=True, col=col, win=win, info=True)
        ctx.win = win
        ctx.save_for_backward(q, k, v, t, mu, v_inf, log_eta_sq, kappa, acc, ckpt, u, *(() if col is None else col))
        ctx.block_n = block_n
        return acc, log_sig, u

    @staticmethod
    def backward(ctx, dacc, dlog_sig, du):
        q, k, v, t, mu, v_inf, log_eta_sq, kappa, acc, ckpt, u, *col = ctx.saved_tensors
        dacc = torch.zeros_like(acc) if dacc is None else dacc
        dlog_sig = torch.zeros_like(acc[..., 0]) if dlog_sig is None else dlog_sig
        q_sq, k_sq = q.float().pow(2).sum(-1), k.float().pow(2).sum(-1)
        need_mu = ctx.needs_input_grad[4]
        grads = dka_fused_backward(q, k, v, t, q_sq, k_sq, mu, v_inf, log_eta_sq, kappa, acc, ckpt, dacc, dlog_sig,
                                   ctx.block_n, need_mu=need_mu, col=col or None, win=ctx.win, u=u, du=du)
        dq, dk, dv, dmu, dv_inf, dlog_eta, dkappa = grads[:7]
        dcs = dlb = None
        if col:                                                         # cs, lb [1, H, N] broadcast over the batch
            dcs, dlb = (g.sum(dim=0, keepdim=True).to(x.dtype) if g.shape != x.shape else g.to(x.dtype)
                        for g, x in zip(grads[7:], col))
        return (dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), None, dmu.to(mu.dtype) if need_mu else None,
                dv_inf.to(v_inf.dtype), dlog_eta.to(log_eta_sq.dtype), dkappa.to(kappa.dtype), dcs, dlb, None)


@torch.compiler.disable      # the Triton launches and the tuner stay outside an enclosing torch.compile
def _fused_dka_call(q, k, v, t, mu, v_inf, log_eta_sq, kappa, cs=None, lb=None, win=None):
    return FusedDKALean.apply(q, k, v, t, mu, v_inf, log_eta_sq, kappa, cs, lb, win)


def triton_dka_update(p, t, Q, K, V, V_rot, cos, sin, config, tau, eta_k=None):
    """
    The lean DKA layer's dV and exact information J through the fused kernel (dka_attention's interface): Q, K, V,
    V_rot [B, N, H, D, 2] (rotated queries, keys and values; V the current estimate), cos, sin [B|1, N, H, D], t [B|1, N]
    increasing, tau [H] or None. kappa = tau / (nu eta^2); from the kernel's mean acc and log variance,
    J = u / Sigma (= 1 / Sigma - 1 / v_inf, summed without cancellation) and dV = (Phi+ acc / Sigma - J V) /
    (gamma^-2 + J). q, k, v enter the kernel in the
    autocast dtype (bf16 under autocast); everything else is float32. Returns (dV [B, N, H, D, 2], J [B, N, H]).
    eta_k [B, N, H]: each key's measurement noise eta_j^2 (key_noise, ablation C3), entering as the key's log bias
    lb_j = log(eta_j^2 / eta^2) and precision scale cs_j = e^{-lb_j}: log R = log eta_j^2 + tau R^2 / (nu eta_j^2), as
    the explicit layer's.
    """
    from .flex import null_logit
    from .kernels import rotate
    B, N, H, D, _ = Q.shape
    if 2 * D < 16 or (2 * D) & (2 * D - 1):
        raise ValueError(f"kernel='triton' needs 2 head_dim >= 16 and a power of two, got head_dim={D}")
    low = torch.is_autocast_enabled(Q.device.type)
    dtype = torch.get_autocast_dtype(Q.device.type) if low else Q.dtype
    f32 = torch.promote_types(dtype, torch.float32)
    flat = lambda X: X.flatten(-2).transpose(1, 2).to(dtype).contiguous()          # [B, H, N, 2D]
    q, k, v = flat(Q), flat(K), flat(V_rot)
    mu, eta_sq, nu = p["mu"].to(f32), p["eta_sq"].to(f32), p["nu"].to(f32)
    v_inf = p["sigma_sq"].to(f32) / (2 * mu)
    kappa = (tau.to(f32) if tau is not None else torch.ones_like(nu)) / (nu * eta_sq)
    cs = lb = None
    if eta_k is not None:                                                            # [B, N, H] -> [B, H, N]
        lb = (torch.log(eta_k.to(f32)) - torch.log(eta_sq)).transpose(1, 2).contiguous()
        cs = torch.exp(-lb)
    win = config.windows(mu.detach()) if config.window else None          # W_h, time units
    acc, log_sig, u = _fused_dka_call(q, k, v, t.to(torch.float32), mu, v_inf, torch.log(eta_sq), kappa, cs, lb, win)
    acc = acc.transpose(1, 2).reshape(B, N, H, D, 2)
    log_sig = log_sig.transpose(1, 2)                                                  # [B, N, H]
    inv_sig = torch.exp(-log_sig)
    J = u.transpose(1, 2) * inv_sig                    # S_i = sum_j A_hat_ij E_ij (= 1 / Sigma_i - 1 / v_inf, Lemma 2)
    M = rotate(acc, cos.to(f32), sin.to(f32)) if config.rotate_values else acc
    dV = (M * inv_sig[..., None, None] - J[..., None, None] * V.to(f32)) / \
        (torch.exp(null_logit(p).to(f32)) + J)[..., None, None]
    return dV, J


class FusedDKARel(torch.autograd.Function):
    """(acc, log_sig, u) of the DKA kernel for the relevance with the lag-dependent variance (_fwd_tile's REL):
    q, k, v [B, H, N, 2D | Dv] (one dtype), t [B|1, N] (no gradient), mu, v_inf, beta, c [H], eta, lb, zr
    [B|1, H, N]. sigmoid=False (the rare limit): log R = lb_j - zr_i + c R^2 / s + beta log s, lb_j = log eta_j^2 - b_j;
    sigmoid=True: log R = log eta_j^2 + softplus(-x), x = zr_i + lb_j - c R^2 / s - beta log s, lb_j = b_j. s =
    v_inf (1 - E^2) + eta_j^2, or with vfa, ea, mua [H] (split_dynamics) the address block's v_f,a (1 - E_a^2) +
    eta_a^2, E_a = e^{-mua lag} also in the residual (mua without gradient)."""

    @staticmethod
    def forward(ctx, q, k, v, t, mu, v_inf, beta, c, eta, lb, zr, sigmoid=False, win=None, vfa=None, ea=None,
                mua=None, persist=False):
        q_sq, k_sq = q.float().pow(2).sum(-1), k.float().pow(2).sum(-1)
        split = None if vfa is None else (vfa, ea, mua)
        acc, log_sig, ckpt, block_n, u = dka_fused_forward(q, k, v, t, q_sq, k_sq, mu, v_inf, beta, c,
                                                           checkpoints=True, rel=(eta, lb, zr), sigmoid=sigmoid,
                                                           win=win, split=split, info=True, persist=persist)
        ctx.win, ctx.split, ctx.persist = win, split is not None, persist
        ctx.save_for_backward(q, k, v, t, mu, v_inf, beta, c, eta, lb, zr, acc, ckpt, u, *(split or ()))
        ctx.block_n, ctx.sigmoid = block_n, sigmoid
        return acc, log_sig, u

    @staticmethod
    def backward(ctx, dacc, dlog_sig, du):
        q, k, v, t, mu, v_inf, beta, c, eta, lb, zr, acc, ckpt, u, *split = ctx.saved_tensors
        dacc = torch.zeros_like(acc) if dacc is None else dacc
        dlog_sig = torch.zeros_like(acc[..., 0]) if dlog_sig is None else dlog_sig
        q_sq, k_sq = q.float().pow(2).sum(-1), k.float().pow(2).sum(-1)
        need_mu = ctx.needs_input_grad[4]
        dq, dk, dv, dmu, dv_inf, dbeta, dc, deta, dlb, dzr, *dsplit = dka_fused_backward(
            q, k, v, t, q_sq, k_sq, mu, v_inf, beta, c, acc, ckpt, dacc, dlog_sig, ctx.block_n, need_mu=need_mu,
            rel=(eta, lb, zr), sigmoid=ctx.sigmoid, win=ctx.win, split=tuple(split) if ctx.split else None, u=u,
            du=du, persist=ctx.persist)
        fit = lambda g, x: (g.sum(dim=0, keepdim=True) if g.shape != x.shape else g).to(x.dtype)   # [1, H, N] inputs
        dsplit = (dsplit[0].to(split[0].dtype), fit(dsplit[1], split[1])) if ctx.split else (None, None)
        return (dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), None, dmu.to(mu.dtype) if need_mu else None,
                dv_inf.to(v_inf.dtype), dbeta.to(beta.dtype), dc.to(c.dtype), fit(deta, eta), fit(dlb, lb),
                fit(dzr, zr), None, None, *dsplit, None, None)


@torch.compiler.disable      # the Triton launches and the tuner stay outside an enclosing torch.compile
def _fused_dka_rel_call(q, k, v, t, mu, v_inf, beta, c, eta, lb, zr, sigmoid=False, win=None, vfa=None, ea=None,
                        mua=None, persist=False):
    return FusedDKARel.apply(q, k, v, t, mu, v_inf, beta, c, eta, lb, zr, sigmoid, win, vfa, ea, mua, persist)


def triton_dka_rel_update(p, t, Q, K, V, V_rot, cos, sin, config, tau, eta_k=None, zeta=None, eta_a=None):
    """
    triton_dka_update for weight 'relevance' (sigmoid) or 'rare_relevance' (Gaussian f, lag-dependent variance):
    log R_ij = log eta_j^2 - log w_ij with log w = -softplus(-x) or x, x = zeta_i + l (dka.kernels.
    relevance_log_weight), the key-only part b_j = beta (|K_j|^2 / (d Sigma_inf,j) + log Sigma_inf,j) formed here
    (entering as lb_j = b_j, or lb_j = log eta_j^2 - b_j in the rare limit), and c R^2 / s + beta log s per pair in
    the kernel (c = beta / d). tau = beta [H] (None = 1); eta_k [B, N, H] (None: the head's eta^2);
    zeta [H] or [B, N, H]. split_dynamics: eta_k is the value block's eta_v,j^2 and eta_a [B, N, H] the address
    block's (None: the heads'). Returns (dV, J) as triton_dka_update.
    """
    from .flex import null_logit
    from .kernels import rotate
    B, N, H, D, _ = Q.shape
    if 2 * D < 16 or (2 * D) & (2 * D - 1):
        raise ValueError(f"kernel='triton' needs 2 head_dim >= 16 and a power of two, got head_dim={D}")
    low = torch.is_autocast_enabled(Q.device.type)
    dtype = torch.get_autocast_dtype(Q.device.type) if low else Q.dtype
    f32 = torch.promote_types(dtype, torch.float32)
    flat = lambda X: X.flatten(-2).transpose(1, 2).to(dtype).contiguous()          # [B, H, N, 2D]
    q, k, v = flat(Q), flat(K), flat(V_rot)
    mu = p["mu"].to(f32)
    v_inf = p["sigma_sq"].to(f32) / (2 * mu)
    beta = tau.to(f32) if tau is not None else torch.ones_like(mu)
    eta = p["eta_sq"].to(f32).expand(B, N, H) if eta_k is None else eta_k.to(f32)  # [B, N, H]
    s_inf = v_inf + eta
    split = {}
    if config.split_dynamics:   # the test and background from the address block; R = eta_v^2 / w and the filter's
        ea = p["eta_sq_a"].to(f32).expand(B, N, H) if eta_a is None else eta_a.to(f32)     # v_inf from the value
        split = dict(vfa=p["v_f_a"].to(f32), ea=ea.transpose(1, 2), mua=p["mu_a"].detach().to(f32))    # block
        s_inf = p["v_inf_a"].to(f32) + ea
    K_sq = K.to(f32).pow(2).sum(dim=(-1, -2))
    b = beta * (K_sq / (config.head_dim * s_inf) + torch.log(s_inf))
    if not config.background:   # M15, flat test s_a = eta_a^2: b_j = beta log eta_a^2 cancels the kernel's beta log s
        b = beta * torch.log(ea)
    sigmoid = config.weight == "relevance"
    lb = b if sigmoid else torch.log(eta) - b
    zr = (zeta.to(f32) if zeta is not None else torch.zeros_like(mu)).expand(B, N, H)
    win = config.windows(mu.detach()) if config.window else None          # W_h, time units
    if config.tile:             # tiled DKA (dka/fused_tiled_dka.py): the rare relevance with persistent addressing
        from .fused_tiled_dka import fused_tiled_dka_call
        acc, log_sig, u = fused_tiled_dka_call(q, k, v, t.to(torch.float32), mu, v_inf, beta, beta / config.head_dim,
                                               eta.transpose(1, 2), lb.transpose(1, 2), zr.transpose(1, 2),
                                               split["vfa"], split["ea"], split["mua"], config.tile, win)
    else:
        acc, log_sig, u = _fused_dka_rel_call(q, k, v, t.to(torch.float32), mu, v_inf, beta, beta / config.head_dim,
                                              eta.transpose(1, 2), lb.transpose(1, 2), zr.transpose(1, 2), sigmoid,
                                              win, **split,
                                              persist=config.split_dynamics and config.address_decay == "none")
    acc = acc.transpose(1, 2).reshape(B, N, H, D, 2)
    log_sig = log_sig.transpose(1, 2)                                                  # [B, N, H]
    inv_sig = torch.exp(-log_sig)
    J = u.transpose(1, 2) * inv_sig                    # S_i = sum_j A_hat_ij E_ij (= 1 / Sigma_i - 1 / v_inf, Lemma 2)
    M = rotate(acc, cos.to(f32), sin.to(f32)) if config.rotate_values else acc
    dV = (M * inv_sig[..., None, None] - J[..., None, None] * V.to(f32)) / \
        (torch.exp(null_logit(p).to(f32)) + J)[..., None, None]
    return dV, J


class FusedSB(torch.autograd.Function):
    """acc of the stick-breaking kernel (sb in dka_fused_forward): q, k, v [B, H, N, 2D | Dv] (one dtype), t [B|1, N]
    (no gradient), mu, zeta, kappa [H]; K_ij = sigmoid(zeta_h + kappa_h E_ij q_i . k_j), acc_i = sum_j alpha_ij E_ij
    v_j. sb = 2 leaves each row's own key out."""

    @staticmethod
    def forward(ctx, q, k, v, t, mu, zeta, kappa, sb=2, mua=None):
        B, H, N, _ = q.shape
        dummy = q.new_zeros(B, H, N, dtype=torch.float32)                  # |q|^2, |k|^2: not read under sb
        ones = torch.ones_like(zeta, dtype=torch.float32)                   # v_inf: not used under sb
        split = None if mua is None else (ones, dummy, mua)                 # the logit's E_a = e^{-mua lag}
        acc, _, ckpt, block_n = dka_fused_forward(q, k, v, t, dummy, dummy, mu, ones, zeta, kappa, checkpoints=True,
                                                  sb=sb, split=split)
        ctx.save_for_backward(q, k, v, t, mu, zeta, kappa, acc, ckpt, *(() if mua is None else (mua,)))
        ctx.block_n, ctx.sb = block_n, sb
        return acc

    @staticmethod
    def backward(ctx, dacc):
        q, k, v, t, mu, zeta, kappa, acc, ckpt, *mua = ctx.saved_tensors
        B, H, N, _ = q.shape
        dummy = q.new_zeros(B, H, N, dtype=torch.float32)
        need_mu = ctx.needs_input_grad[4]
        ones = torch.ones_like(zeta, dtype=torch.float32)
        dq, dk, dv, dmu, _, dzeta, dkappa = dka_fused_backward(
            q, k, v, t, dummy, dummy, mu, ones, zeta, kappa, acc, ckpt, dacc, dummy, ctx.block_n, need_mu=need_mu,
            sb=ctx.sb, split=(ones, dummy, mua[0]) if mua else None)
        return (dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), None, dmu.to(mu.dtype) if need_mu else None,
                dzeta.to(zeta.dtype), dkappa.to(kappa.dtype), None, None)


@torch.compiler.disable      # the Triton launches and the tuner stay outside an enclosing torch.compile
def _fused_sb_call(q, k, v, t, mu, zeta, kappa, sb, mua=None):
    return FusedSB.apply(q, k, v, t, mu, zeta, kappa, sb, mua)


def triton_sb_update(p, t, Q, K, V, V_rot, cos, sin, config, tau, zeta):
    """
    The stick-breaking ladder's rungs on the fused kernel (variance 'constant', weight 'dot', output 'filter_mean'):
    log w_ij = zeta_h + tau_h 2 E_ij Re<Q~_i, K~_j> / (d eta^2), K = sigmoid(log w), and the filter mean
    m_i = Phi+_i sum_j alpha_ij E_ij V~_j, returned as dV = m_i - V_i with zeros for the logged information, as the
    explicit layer's _filter_rows. zeta [H]; exclude_current leaves each row's own key out.
    """
    from .kernels import rotate
    B, N, H, D, _ = Q.shape
    if 2 * D < 16 or (2 * D) & (2 * D - 1):
        raise ValueError(f"kernel='triton' needs 2 head_dim >= 16 and a power of two, got head_dim={D}")
    if zeta is None or zeta.dim() != 1:
        raise ValueError("the fused stick-breaking kernel takes one zeta per head")
    low = torch.is_autocast_enabled(Q.device.type)
    dtype = torch.get_autocast_dtype(Q.device.type) if low else Q.dtype
    f32 = torch.promote_types(dtype, torch.float32)
    flat = lambda X: X.flatten(-2).transpose(1, 2).to(dtype).contiguous()          # [B, H, N, 2D]
    q, k, v = flat(Q), flat(K), flat(V_rot)
    mu = (torch.zeros_like(p["eta_sq"]) if config.zero_decay else p["mu"]).to(f32)
    eta_sq = p["eta_sq_a"] if config.split_dynamics else p["eta_sq"]     # split_dynamics: the address block's
    kappa = 2 * (tau.to(f32) if tau is not None else torch.ones_like(mu)) / (config.head_dim * eta_sq.to(f32))
    mua = p["mu_a"].detach().to(f32) if config.split_dynamics else None   # (and its E_a in the logit)
    acc = _fused_sb_call(q, k, v, t.to(torch.float32), mu, zeta.to(f32), kappa, 2 if config.exclude_current else 1,
                         mua)
    M = acc.transpose(1, 2).reshape(B, N, H, D, 2)
    M = rotate(M, cos.to(f32), sin.to(f32)) if config.rotate_values else M
    return M - V.to(f32), torch.zeros(B, N, H, device=Q.device, dtype=f32)

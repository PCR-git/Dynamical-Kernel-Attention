"""
Fused tiled DKA (Triton): the explicit reference's tiled DKA (DKAConfig.tile; dka_kernels.tiled_measurements) for the
reference model, the rare relevance with persistent addressing (split_dynamics), in the layout of DKA-C's kernel.

Keys lie in tiles of width BLOCK (= the tile B_t) on the grid of absolute positions, and so do the query rows: query
tile q runs the exact recursion over key tiles q - 1 and q (the tail: dka/fused_dka.py's _fwd_tile and _bwd_tile,
unchanged) and pools every earlier tile m <= q - 2 into one Kalman update at the tile's last key e (Eq. block_update):

    Sigma^- = F^2 Sigma + v_inf (1 - F^2),  F = e^{-mu (t_e - t_e')},
    a_ij = 1 / (R_ij + v_inf (1 - E_ej^2)),  S = sum_j a_ij E_ej^2,  n = sum_j a_ij E_ej v_j,
    x = Sigma^- S,  1 - K = 1 / (1 + x),  Sigma = Sigma^- (1 - K),
    acc = (1 - K) F acc + Sigma n   (K / S = Sigma),    u = (1 - K) F u + K E_ie
    (u in the per-token kernel's frame, carried by acc's factors: u_i = sum_j alpha_ij E_ij^2 at the row's last key).

Query rows are taken in blocks of R tiles (R B_t rows, tuned; R = 1 is one tile): the tiles before the block's first
row tile p0, except p0 - 1, are pooled by every row; on the mixed tiles p0 - 1 <= m <= p0 + R - 3 the rows of tile
>= m + 2 pool and the others run the exact recursion (both computed, each row keeps its own); the block's last two
tiles are exact for every row (causal masks). Wider blocks than B_t halve the reloads of each key tile and keep the matrix
products at their full width when B_t is small.

Forward: one program per block of query rows, the pooled tiles in order (the per-pair work of DKA-C's forward: a
weight, a decay and two matrix products), then the mixed and the exact tiles.

Backward, in DKA-C's two-pass layout (no atomics for the pooled pairs). A pooled pair's gradient depends on its row
only through two scalars of the row's update at the tile, g_S = dL/dS_im and rho_im = dL/dn_im / dacc_i:

    da_ij = g_S E_ej^2 + rho_im E_ej (dacc_i . v_j),     dv_j = sum_i rho_im a_ij E_ej dacc_i.

1. Rows (one program per block of query rows): the exact tiles' backward (_bwd_tile: atomic additions to dk, dv,
   from the few row blocks that run each key tile exactly), which leaves r = log2 of the factor carrying acc from the last pooled anchor to the row,
   suf = the tail's share of Gtot = dacc . acc + du . u, and lam = dL/dSigma after the last pooled update. Then the
   pooled tiles from the last to the first: with c = 2^r, the tile's share Gt = c Sigma P + c E_ie du K (P = dacc . n),
   the earlier share Em = Gtot - suf - Gt (scaled by 1 - K), and the update's adjoints

    dL/dx       = -(c P Sigma^- + lam Sigma^-) (1 - K)^2 + c E_ie du (1 - K)^2 - Em (1 - K),
    dL/dSigma^- = (c P + lam) (1 - K) + S dL/dx,    g_S = Sigma^- dL/dx,    rho = c Sigma,
    lam <- F^2 dL/dSigma^-,  dv_inf += (1 - F^2) dL/dSigma^-   (the initial variance v_inf takes the last lam),

   stores g_S and rho per (row, tile), and differentiates the tile's pairs for dq and the per-row and per-head
   gradients (as DKA-C's dq pass).
2. Keys (one program per key tile): every row block with rows of tile >= m + 2, recomputing the pairs, for dk, dv and
   the per-key gradients (as DKA-C's dk/dv pass), added to the tail's.

The pair terms are the fused DKA kernel's (log R = lb_j - zeta_i + c R^2 / s_a + beta log s_a with the address block's
residual and test, clamped to [log eta_j^2 - LOG_W_MAX, LOG_R_MAX]); mu and mu_a are fixed (no gradient), as in every
preset. q, k, v are read in their own dtype (bf16 under autocast); the matrix products accumulate in float32.
"""
import torch
import triton
import triton.language as tl
from triton.runtime.errors import OutOfResources

from .fused_dka import _fwd_tile, _bwd_tile, LOG2E, LOG_R_MAX, LOG_W_MAX, OMK_MIN


@triton.jit
def _pool_pair(q, q_sq, t_q, zr, k, k_sq, t_k, cs, lb, ea_k, t_e, mu2, v_inf, vfa, mua2, log_eta, kappa, win,
               IEEE: tl.constexpr, PERSIST: tl.constexpr, WINDOW: tl.constexpr):
    """A query tile against an earlier (pooled) key tile: the address residual and test, log2 R (raw and clamped),
    the pooling weight a_ij = 1 / (R_ij + v_inf (1 - E_ej^2)) and E_ej, the decay to the tile's last key. PERSIST
    (mu_a = 0 in every head, persistent addressing): E_a = 1 and s_a = eta_a,j^2, so ek is 1.0 and sv, inv_s are
    per-key rows [1, BLOCK]. WINDOW: keys older than the row's window (lag > win) are not observed, a_ij = 0."""
    if IEEE:
        s = tl.dot(q, tl.trans(k), input_precision="ieee")
    else:
        s = tl.dot(q, tl.trans(k))
    if PERSIST:
        ek = 1.0
        r2_raw = k_sq[None, :] + q_sq[:, None] - 2.0 * s
        r2 = tl.maximum(r2_raw, 0.0)
        sv = ea_k[None, :]
        inv_s = 1.0 / sv
        log2_r_raw = ((lb * LOG2E + log_eta * tl.log2(ea_k))[None, :] - (zr * LOG2E)[:, None]
                      + r2 * ((kappa * LOG2E) * inv_s))
    else:
        t_ref = tl.max(t_k, 0)                   # every key precedes every pooling row: E_a as an outer product
        # (rows of a mixed tile that do not pool it may precede its keys: their lag is clamped at 0, so that s_a > 0
        # and their discarded terms stay finite)
        ek = tl.exp2(-mua2 * tl.maximum(t_q - t_ref, 0.0))[:, None] * tl.exp2(-mua2 * (t_ref - t_k))[None, :]
        r2_raw = k_sq[None, :] + ek * ek * q_sq[:, None] - 2.0 * ek * s
        r2 = tl.maximum(r2_raw, 0.0)
        sv = vfa * (1.0 - ek * ek) + ea_k[None, :]
        inv_s = 1.0 / sv
        log2_r_raw = (lb[None, :] - zr[:, None]) * LOG2E + (kappa * LOG2E) * (r2 * inv_s) + log_eta * tl.log2(sv)
    lo = tl.log2(cs)[None, :] - LOG_W_MAX * LOG2E
    log2_r = tl.minimum(tl.maximum(log2_r_raw, lo), LOG_R_MAX * LOG2E)
    inv_r = tl.exp2(-log2_r)
    e_e = tl.exp2(-mu2 * (t_e - t_k))
    drift = v_inf * (1.0 - e_e * e_e)
    a = inv_r / (1.0 + drift[None, :] * inv_r)  # 1 / (R + drift), without forming R (<= e^60)
    if WINDOW:
        a = tl.where(t_q[:, None] - t_k[None, :] <= win, a, 0.0)
    return ek, r2_raw, r2, sv, inv_s, log2_r_raw, lo, a, e_e, drift


@triton.jit
def _pool_fwd(acc, sig, u, sel, ck_row, m, q, q_sq, t_q, zr, row_ok, K, V, KSQ, T, CS, LB, EA, k_base, v_base,
              kn_base, t_base, skn, svn, mu2, v_inf, vfa, mua2, log_eta, kappa, win, D2: tl.constexpr,
              DV: tl.constexpr, BLOCK: tl.constexpr, IEEE: tl.constexpr, PERSIST: tl.constexpr, CKPT: tl.constexpr,
              WINDOW: tl.constexpr):
    """Pooled key tile m: the rows in sel take its Kalman update at the tile's last key (the others keep theirs)."""
    offs_n = m * BLOCK + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, D2)
    offs_v = tl.arange(0, DV)
    k = tl.load(K + k_base + offs_n[:, None] * skn + offs_d[None, :])
    v = tl.load(V + v_base + offs_n[:, None] * svn + offs_v[None, :])
    k_sq = tl.load(KSQ + kn_base + offs_n)
    t_k = tl.load(T + t_base + offs_n)
    cs = tl.load(CS + kn_base + offs_n)
    lb = tl.load(LB + kn_base + offs_n)
    ea_k = tl.load(EA + kn_base + offs_n)
    if CKPT:
        tl.store(ck_row + m, sig, mask=row_ok)                                  # the variance entering the tile
    t_e = tl.load(T + t_base + m * BLOCK + BLOCK - 1)
    t_prev = tl.load(T + t_base + tl.maximum(m * BLOCK - 1, 0))               # (the first tile: t_0)
    f = tl.exp2(-mu2 * (t_e - t_prev))
    sm = f * f * sig + v_inf * (1.0 - f * f)
    ek, r2_raw, r2, sv, inv_s, log2_r_raw, lo, a, e_e, drift = _pool_pair(
        q, q_sq, t_q, zr, k, k_sq, t_k, cs, lb, ea_k, t_e, mu2, v_inf, vfa, mua2, log_eta, kappa, win, IEEE, PERSIST, WINDOW)
    w = a * e_e[None, :]
    S = tl.sum(w * e_e[None, :], 1)
    if IEEE:
        n = tl.dot(w, v, input_precision="ieee")
    else:
        n = tl.dot(w.to(v.dtype), v)
    omk = tl.maximum(1.0 / (1.0 + sm * S), OMK_MIN)
    sig_new = sm * omk
    acc = tl.where(sel[:, None], (omk * f)[:, None] * acc + sig_new[:, None] * n, acc)
    # u in _fwd_tile's frame: sum_j (acc's weight of key j) E_ij, carried by acc's factors; the tile adds
    # sum_j Sigma a_ij E_ej E_ij = K E_ie
    u = tl.where(sel, omk * f * u + (1.0 - omk) * tl.exp2(-mu2 * (t_q - t_e)), u)
    sig = tl.where(sel, sig_new, sig)
    return acc, sig, u


@triton.jit
def _tiled_fwd_kernel(Q, K, V, T, QSQ, KSQ, MU, VINF, VFA, EA, MUA, LOGETA, KAPPA, ACC, LOGSIG, CK, CS, LB, ZR, U, WIN,
                      sqb, sqh, sqn, skb, skh, skn, svb, svh, svn, sab, sah, san, stb, H, N, NT,
                      D2: tl.constexpr, DV: tl.constexpr, BLOCK: tl.constexpr, R: tl.constexpr, IEEE: tl.constexpr,
                      PERSIST: tl.constexpr, TAIL: tl.constexpr = True, STORE: tl.constexpr = True,
                      WINDOW: tl.constexpr = False):
    # (TAIL = False skips the exact tiles, STORE = False the checkpoints: benchmarking only, wrong values)
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    offs_m = pid_m * (R * BLOCK) + tl.arange(0, R * BLOCK)
    offs_d = tl.arange(0, D2)
    offs_v = tl.arange(0, DV)
    row_ok = offs_m < N
    row_tile = offs_m // BLOCK
    q = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * sqn + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    q_sq = tl.load(QSQ + bh * N + offs_m, mask=row_ok, other=0.0)
    t_q = tl.load(T + b * stb + tl.minimum(offs_m, N - 1))
    zr = tl.load(ZR + bh * N + offs_m, mask=row_ok, other=0.0)
    mu = tl.load(MU + h)
    v_inf = tl.load(VINF + h)
    vfa = tl.load(VFA + h)
    mua = tl.load(MUA + h)
    log_eta = tl.load(LOGETA + h)
    kappa = tl.load(KAPPA + h)
    mu2 = mu * LOG2E
    mua2 = mua * LOG2E
    k_base, v_base, kn_base, t_base = b * skb + h * skh, b * svb + h * svh, bh * N, b * stb
    ck_row = CK + (bh * N + tl.minimum(offs_m, N - 1)) * NT
    p0 = pid_m * R                               # the block's row tiles [p0, p1)
    p1 = tl.minimum(p0 + R, NT)
    first = 0
    if WINDOW:      # keys older than W_h = WIN[h] (time) are not observed: the pooled tiles before every row's window
        win = tl.load(WIN + h)                   # are skipped (the rows' state is still the prior there), the others
        t_row0 = tl.load(T + b * stb + tl.minimum(p0 * BLOCK, N - 1))        # masked per pair
        for s in range(0, p0 - 1):
            first = tl.where(t_row0 - tl.load(T + b * stb + s * BLOCK + BLOCK - 1) > win, s + 1, first)
    else:
        win = 0.0

    sig = tl.zeros([R * BLOCK], dtype=tl.float32) + v_inf
    acc = tl.zeros([R * BLOCK, DV], dtype=tl.float32)
    u = tl.zeros([R * BLOCK], dtype=tl.float32)
    for m in range(first, p0 - 1):               # pooled by every row
        acc, sig, u = _pool_fwd(acc, sig, u, row_ok, ck_row, m, q, q_sq, t_q, zr, row_ok, K, V, KSQ, T, CS, LB, EA,
                                k_base, v_base, kn_base, t_base, skn, svn, mu2, v_inf, vfa, mua2, log_eta, kappa,
                                win, D2, DV, BLOCK, IEEE, PERSIST, STORE, WINDOW)
    for m in range(tl.maximum(p0 - 1, 0), p1 - 2):   # mixed: pooled by rows of tile >= m + 2, exact for the others
        if TAIL:
            acc_x, sig_x, u_x = _fwd_tile(acc, sig, u, ck_row + m, q, q_sq, t_q, offs_m, m * BLOCK, K, V, KSQ, T,
                                          k_base, v_base, kn_base, t_base, skn, svn, N, mu, v_inf, vfa, EA, mua,
                                          log_eta, kappa, CS, LB, zr, win, D2, DV, BLOCK, True, IEEE, STORE, 0, False,
                                          True, False, WINDOW, SB=0, SPLIT=True, PERSIST=PERSIST)
        else:
            acc_x, sig_x, u_x = acc, sig, u
        acc, sig, u = _pool_fwd(acc, sig, u, row_tile >= m + 2, ck_row, m, q, q_sq, t_q, zr, row_ok, K, V, KSQ, T,
                                CS, LB, EA, k_base, v_base, kn_base, t_base, skn, svn, mu2, v_inf, vfa, mua2, log_eta,
                                kappa, win, D2, DV, BLOCK, IEEE, PERSIST, False, WINDOW)
        ex = row_tile < m + 2
        acc = tl.where(ex[:, None], acc_x, acc)
        sig = tl.where(ex, sig_x, sig)
        u = tl.where(ex, u_x, u)
    if TAIL:
        for m in range(tl.maximum(p1 - 2, 0), p0):   # exact, before the block (R = 1: tile q - 1; with a window
            # the masked form, which applies the window, as the fused DKA kernel's tiles across a window's edge)
            acc, sig, u = _fwd_tile(acc, sig, u, ck_row + m, q, q_sq, t_q, offs_m, m * BLOCK, K, V, KSQ, T,
                                    k_base, v_base, kn_base, t_base, skn, svn, N, mu, v_inf, vfa, EA, mua, log_eta,
                                    kappa, CS, LB, zr, win, D2, DV, BLOCK, WINDOW, IEEE, STORE, 0, False, True, False,
                                    WINDOW, SB=0, SPLIT=True, PERSIST=PERSIST)
        for m in range(tl.maximum(p1 - 2, p0), p1):  # exact, the block's own tiles (causal masks)
            acc, sig, u = _fwd_tile(acc, sig, u, ck_row + m, q, q_sq, t_q, offs_m, m * BLOCK, K, V, KSQ, T,
                                    k_base, v_base, kn_base, t_base, skn, svn, N, mu, v_inf, vfa, EA, mua, log_eta,
                                    kappa, CS, LB, zr, win, D2, DV, BLOCK, True, IEEE, STORE, 0, False, True, False,
                                    WINDOW, SB=0, SPLIT=True, PERSIST=PERSIST)
    tl.store(ACC + b * sab + h * sah + offs_m[:, None] * san + offs_v[None, :], acc, mask=row_ok[:, None])
    tl.store(LOGSIG + bh * N + offs_m, tl.log(sig), mask=row_ok)
    tl.store(U + bh * N + offs_m, u, mask=row_ok)


@triton.jit
def _pool_bwd(dq, dq_sq, r, suf, lam, g_vinf, g_vfa, g_eta, g_kap, g_z, sel, m, q, q_sq, t_q, zr, g_acc, du, gtot,
              ck_row, row_idx, GS, RHO, K, V, KSQ, T, CS, LB, EA, k_base, v_base, kn_base, t_base, skn, svn,
              mu2, v_inf, vfa, mua2, log_eta, kappa, win, D2: tl.constexpr, DV: tl.constexpr, BLOCK: tl.constexpr,
              IEEE: tl.constexpr, PERSIST: tl.constexpr, STORE: tl.constexpr = True, WINDOW: tl.constexpr = False):
    """The backward of pooled key tile m for the rows in sel (the others' carries unchanged): the update's scalar
    adjoints, g_S and rho stored per (row, tile), and the pairs' share of dq and of the per-row and per-head sums."""
    offs_n = m * BLOCK + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, D2)
    offs_v = tl.arange(0, DV)
    k = tl.load(K + k_base + offs_n[:, None] * skn + offs_d[None, :])
    v = tl.load(V + v_base + offs_n[:, None] * svn + offs_v[None, :])
    k_sq = tl.load(KSQ + kn_base + offs_n)
    t_k = tl.load(T + t_base + offs_n)
    cs = tl.load(CS + kn_base + offs_n)
    lb = tl.load(LB + kn_base + offs_n)
    ea_k = tl.load(EA + kn_base + offs_n)
    sig_prev = tl.load(ck_row + m, mask=sel, other=1.0)
    t_e = tl.load(T + t_base + m * BLOCK + BLOCK - 1)
    if WINDOW:      # rows whose window starts after the tile: the prior (the forward, whose row blocks may differ,
        sig_prev = tl.where(t_q - t_e > win, v_inf, sig_prev)                 # may have skipped the tile for them)
    t_prev = tl.load(T + t_base + tl.maximum(m * BLOCK - 1, 0))               # (the first tile: t_0, as the forward)
    f = tl.exp2(-mu2 * (t_e - t_prev))
    sm = f * f * sig_prev + v_inf * (1.0 - f * f)
    ek, r2_raw, r2, sv, inv_s, log2_r_raw, lo, a, e_e, drift = _pool_pair(
        q, q_sq, t_q, zr, k, k_sq, t_k, cs, lb, ea_k, t_e, mu2, v_inf, vfa, mua2, log_eta, kappa, win, IEEE, PERSIST, WINDOW)
    vf = v.to(tl.float32)
    if IEEE:
        dp = tl.dot(g_acc, tl.trans(vf), input_precision="ieee")             # dacc_i . v_j
    else:
        dp = tl.dot(g_acc, tl.trans(vf))
    w = a * e_e[None, :]
    S = tl.sum(w * e_e[None, :], 1)
    P = tl.sum(w * dp, 1)                                                  # dacc_i . n_im
    omk_raw = 1.0 / (1.0 + sm * S)
    floored = omk_raw <= OMK_MIN
    omk = tl.maximum(omk_raw, OMK_MIN)
    o2 = tl.where(floored, 0.0, omk * omk)                                 # -d(1 - K)/dx (0 where floored)
    sig_m = sm * omk
    kg = 1.0 - omk
    e_ie = tl.exp2(-mu2 * (t_q - t_e))
    c = tl.exp2(r)
    gt = c * sig_m * P + c * e_ie * du * kg                                # the tile's share of Gtot
    em = gtot - suf - gt                                                   # the earlier share, times 1 - K
    dx = -(c * P + lam) * sm * o2 + c * e_ie * du * o2 - tl.where(floored, 0.0, em * omk)
    dsm = (c * P + lam) * omk + dx * S
    g_s = tl.where(sel, dx * sm, 0.0)
    rho = tl.where(sel, c * sig_m, 0.0)
    if STORE:
        tl.store(GS + row_idx + m, g_s, mask=sel)
        tl.store(RHO + row_idx + m, rho, mask=sel)
    g_vinf += tl.where(sel, dsm * (1.0 - f * f), 0.0)
    lam = tl.where(sel, dsm * f * f, lam)

    # the pairs: a through S and n; a = 1 / (R + drift): da / dlog R = -a (1 - a drift), da / dv_inf = -a^2 (1 - E^2)
    da = g_s[:, None] * (e_e * e_e)[None, :] + rho[:, None] * e_e[None, :] * dp
    dlogr = tl.where((log2_r_raw < LOG_R_MAX * LOG2E) & (log2_r_raw > lo) & sel[:, None],
                     -da * a * (1.0 - a * drift[None, :]), 0.0)
    g_x = -dlogr                                                           # dlog R / dx = -1 (the rare limit)
    g_z += tl.sum(g_x, 1)
    if not PERSIST:  # (PERSIST: the per-head sums factor through per-key column sums, taken by the keys pass)
        g_vinf += tl.sum(tl.where(sel[:, None], -da * a * a * (1.0 - e_e * e_e)[None, :], 0.0), 1)
        g_eta += tl.sum(-g_x * (tl.log2(sv) / LOG2E), 1)
        g_kap += tl.sum(-g_x * (r2 * inv_s), 1)
        gs = g_x * (kappa * r2 * inv_s - log_eta) * inv_s
        g_vfa += tl.sum(gs * (1.0 - ek * ek), 1)
    dr2 = tl.where(r2_raw > 0.0, (-kappa * g_x) * inv_s, 0.0)
    dq_sq += tl.sum(dr2 * ek * ek, 1)
    ds = -2.0 * ek * dr2
    kf = k.to(tl.float32)
    if IEEE:
        dq += tl.dot(ds, kf, input_precision="ieee")
    else:
        dq += tl.dot(ds, kf)
    suf = tl.where(sel, suf + gt, suf)
    r = tl.where(sel, r + tl.log2(omk) - mu2 * (t_e - t_prev), r)
    return dq, dq_sq, r, suf, lam, g_vinf, g_vfa, g_eta, g_kap, g_z


@triton.jit
def _tiled_bwd_rows_kernel(Q, K, V, T, QSQ, KSQ, MU, VINF, VFA, EA, MUA, LOGETA, KAPPA, ACC, DACC, DLOGSIG, CK, GS, RHO,
                           DQ, DK, DVV, DQSQ, DKSQ, GPAR, CS, LB, DCS, DLB, ZR, DZR, U, DU,
                           sqb, sqh, sqn, skb, skh, skn, svb, svh, svn, sab, sah, san, stb,
                           sdkb, sdkh, sdkn, sdvb, sdvh, sdvn, H, N, NT, WIN,
                           D2: tl.constexpr, DV: tl.constexpr, BLOCK: tl.constexpr, R: tl.constexpr,
                           IEEE: tl.constexpr, PERSIST: tl.constexpr, TAIL: tl.constexpr = True,
                           STORE: tl.constexpr = True, WINDOW: tl.constexpr = False):
    # (TAIL = False skips the exact tiles, STORE = False the stores of g_S and rho: benchmarking only, wrong values)
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    offs_m = pid_m * (R * BLOCK) + tl.arange(0, R * BLOCK)
    offs_d = tl.arange(0, D2)
    offs_v = tl.arange(0, DV)
    row_ok = offs_m < N
    row_tile = offs_m // BLOCK
    q = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * sqn + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    q_sq = tl.load(QSQ + bh * N + offs_m, mask=row_ok, other=0.0)
    t_q = tl.load(T + b * stb + tl.minimum(offs_m, N - 1))
    a_ptr = b * sab + h * sah + offs_m[:, None] * san + offs_v[None, :]
    g_acc = tl.load(DACC + a_ptr, mask=row_ok[:, None], other=0.0)
    du = tl.load(DU + bh * N + offs_m, mask=row_ok, other=0.0)
    gtot = tl.sum(g_acc * tl.load(ACC + a_ptr, mask=row_ok[:, None], other=0.0), 1) \
        + du * tl.load(U + bh * N + offs_m, mask=row_ok, other=0.0)
    dls = tl.load(DLOGSIG + bh * N + offs_m, mask=row_ok, other=0.0)
    zr = tl.load(ZR + bh * N + offs_m, mask=row_ok, other=0.0)
    mu = tl.load(MU + h)
    v_inf = tl.load(VINF + h)
    vfa = tl.load(VFA + h)
    mua = tl.load(MUA + h)
    log_eta = tl.load(LOGETA + h)
    kappa = tl.load(KAPPA + h)
    mu2 = mu * LOG2E
    mua2 = mua * LOG2E
    k_base, v_base, kn_base, t_base = b * skb + h * skh, b * svb + h * svh, bh * N, b * stb
    dk_base, dv_base = b * sdkb + h * sdkh, b * sdvb + h * sdvh
    row_idx = (bh * N + tl.minimum(offs_m, N - 1)) * NT
    ck_row = CK + row_idx
    p0 = pid_m * R
    p1 = tl.minimum(p0 + R, NT)
    first = 0
    if WINDOW:      # keys older than W_h = WIN[h] (time) are not observed: the pooled tiles before every row's window
        win = tl.load(WIN + h)                   # are skipped, as the forward's (the gradient reaching the prior's v_inf is the
        t_row0 = tl.load(T + b * stb + tl.minimum(p0 * BLOCK, N - 1))        # last lam)
        for s in range(0, p0 - 1):
            first = tl.where(t_row0 - tl.load(T + b * stb + s * BLOCK + BLOCK - 1) > win, s + 1, first)
    else:
        win = 0.0

    dq = tl.zeros([R * BLOCK, D2], dtype=tl.float32)
    dq_sq = tl.zeros([R * BLOCK], dtype=tl.float32)
    r = tl.zeros([R * BLOCK], dtype=tl.float32)
    suf = tl.zeros([R * BLOCK], dtype=tl.float32)
    lam = tl.zeros([R * BLOCK], dtype=tl.float32)
    g_mu = tl.zeros([R * BLOCK], dtype=tl.float32)
    g_vinf = tl.zeros([R * BLOCK], dtype=tl.float32)
    g_vfa = tl.zeros([R * BLOCK], dtype=tl.float32)
    g_ea = tl.zeros([R * BLOCK], dtype=tl.float32)
    g_eta = tl.zeros([R * BLOCK], dtype=tl.float32)
    g_kap = tl.zeros([R * BLOCK], dtype=tl.float32)
    g_z = tl.zeros([R * BLOCK], dtype=tl.float32)

    # --- the exact tiles, last first (the fused DKA kernel's backward): the block's own, then those before it ---
    lo_own = tl.maximum(p1 - 2, p0)
    if not TAIL:
        lo_own = p1
    for idx in range(0, p1 - lo_own):
        dq, dq_sq, r, suf, lam, g_mu, g_vinf, g_vfa, g_ea, g_eta, g_kap, g_z = _bwd_tile(
            dq, dq_sq, r, suf, lam, g_mu, g_vinf, g_vfa, g_ea, g_eta, g_kap, g_z, q, q_sq, t_q, g_acc, du, gtot, dls,
            offs_m, (p1 - 1 - idx) * BLOCK, ck_row, K, V, KSQ, T, DK, DVV, DKSQ, k_base, v_base, kn_base, t_base,
            dk_base, dv_base, skn, svn, sdkn, sdvn, N, mu, v_inf, vfa, EA, mua, log_eta, kappa, CS, LB, DCS, DLB, zr,
            win, D2, DV, BLOCK, True, IEEE, False, 0, False, True, False, WINDOW, SB=0, SPLIT=True, INFO=True, PERSIST=PERSIST)
    lo_pre = tl.maximum(p1 - 2, 0)
    if not TAIL:
        lo_pre = p0
    for idx in range(0, p0 - lo_pre):
        dq, dq_sq, r, suf, lam, g_mu, g_vinf, g_vfa, g_ea, g_eta, g_kap, g_z = _bwd_tile(
            dq, dq_sq, r, suf, lam, g_mu, g_vinf, g_vfa, g_ea, g_eta, g_kap, g_z, q, q_sq, t_q, g_acc, du, gtot, dls,
            offs_m, (p0 - 1 - idx) * BLOCK, ck_row, K, V, KSQ, T, DK, DVV, DKSQ, k_base, v_base, kn_base, t_base,
            dk_base, dv_base, skn, svn, sdkn, sdvn, N, mu, v_inf, vfa, EA, mua, log_eta, kappa, CS, LB, DCS, DLB, zr,
            win, D2, DV, BLOCK, WINDOW, IEEE, False, 0, False, True, False, WINDOW, SB=0, SPLIT=True, INFO=True, PERSIST=PERSIST)

    # --- the mixed tiles, last first: exact for rows of tile <= m + 1 (the others enter _bwd_tile as rows beyond N,
    # which mask all their pairs, so their atomic additions are zero), pooled for the rest ---
    lo_mix = tl.maximum(p0 - 1, 0)
    for idx in range(0, p1 - 2 - lo_mix):
        m = p1 - 3 - idx
        ex = row_tile < m + 2
        lam_keep = lam
        if TAIL:
            dq, dq_sq, r, suf, lam, g_mu, g_vinf, g_vfa, g_ea, g_eta, g_kap, g_z = _bwd_tile(
                dq, dq_sq, r, suf, lam, g_mu, g_vinf, g_vfa, g_ea, g_eta, g_kap, g_z, q, q_sq, t_q, g_acc, du, gtot,
                dls, tl.where(ex, offs_m, N), m * BLOCK, ck_row, K, V, KSQ, T, DK, DVV, DKSQ, k_base, v_base, kn_base,
                t_base, dk_base, dv_base, skn, svn, sdkn, sdvn, N, mu, v_inf, vfa, EA, mua, log_eta, kappa, CS, LB, DCS,
                DLB, zr, win, D2, DV, BLOCK, True, IEEE, False, 0, False, True, False, WINDOW, SB=0, SPLIT=True, PERSIST=PERSIST,
                INFO=True)
        lam = tl.where(ex, lam, lam_keep)
        dq, dq_sq, r, suf, lam, g_vinf, g_vfa, g_eta, g_kap, g_z = _pool_bwd(
            dq, dq_sq, r, suf, lam, g_vinf, g_vfa, g_eta, g_kap, g_z, row_ok & (row_tile >= m + 2), m, q, q_sq, t_q,
            zr, g_acc, du, gtot, ck_row, row_idx, GS, RHO, K, V, KSQ, T, CS, LB, EA, k_base, v_base, kn_base, t_base,
            skn, svn, mu2, v_inf, vfa, mua2, log_eta, kappa, win, D2, DV, BLOCK, IEEE, PERSIST, STORE, WINDOW)

    # --- the tiles every row pools, last first ---
    for idx in range(0, p0 - 1 - first):
        dq, dq_sq, r, suf, lam, g_vinf, g_vfa, g_eta, g_kap, g_z = _pool_bwd(
            dq, dq_sq, r, suf, lam, g_vinf, g_vfa, g_eta, g_kap, g_z, row_ok, p0 - 2 - idx, q, q_sq, t_q, zr, g_acc,
            du, gtot, ck_row, row_idx, GS, RHO, K, V, KSQ, T, CS, LB, EA, k_base, v_base, kn_base, t_base, skn, svn,
            mu2, v_inf, vfa, mua2, log_eta, kappa, win, D2, DV, BLOCK, IEEE, PERSIST, STORE, WINDOW)
    g_vinf += tl.where(row_ok, lam, 0.0)                                       # the initial variance v_inf

    tl.store(DQ + (bh * N + offs_m[:, None]) * D2 + offs_d[None, :], dq, mask=row_ok[:, None])
    tl.store(DQSQ + bh * N + offs_m, dq_sq, mask=row_ok)
    tl.store(DZR + bh * N + offs_m, g_z, mask=row_ok)
    tl.atomic_add(GPAR + bh * 6 + 1, tl.sum(g_vinf, 0), sem="relaxed")
    tl.atomic_add(GPAR + bh * 6 + 2, tl.sum(g_eta, 0), sem="relaxed")
    tl.atomic_add(GPAR + bh * 6 + 3, tl.sum(g_kap, 0), sem="relaxed")
    tl.atomic_add(GPAR + bh * 6 + 4, tl.sum(g_vfa, 0), sem="relaxed")


@triton.jit
def _tiled_bwd_keys_kernel(Q, K, V, T, QSQ, KSQ, MU, VINF, VFA, EA, MUA, LOGETA, KAPPA, DACC, GS, RHO,
                           DK, DVV, DKSQ, CS, LB, DCS, DLB, ZR, GPAR,
                           sqb, sqh, sqn, skb, skh, skn, svb, svh, svn, sab, sah, san, stb,
                           sdkb, sdkh, sdkn, sdvb, sdvh, sdvn, H, N, NT, WIN,
                           D2: tl.constexpr, DV: tl.constexpr, BLOCK: tl.constexpr, R: tl.constexpr,
                           IEEE: tl.constexpr, PERSIST: tl.constexpr, WINDOW: tl.constexpr = False):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    offs_n = pid_n * BLOCK + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, D2)
    offs_v = tl.arange(0, DV)
    col_ok = offs_n < N
    k_base, v_base, kn_base, t_base = b * skb + h * skh, b * svb + h * svh, bh * N, b * stb
    k = tl.load(K + k_base + offs_n[:, None] * skn + offs_d[None, :], mask=col_ok[:, None], other=0.0)
    v = tl.load(V + v_base + offs_n[:, None] * svn + offs_v[None, :], mask=col_ok[:, None], other=0.0)
    k_sq = tl.load(KSQ + kn_base + offs_n, mask=col_ok, other=0.0)
    t_k = tl.load(T + t_base + tl.minimum(offs_n, N - 1))
    cs = tl.load(CS + kn_base + offs_n, mask=col_ok, other=1.0)
    lb = tl.load(LB + kn_base + offs_n, mask=col_ok, other=0.0)
    ea_k = tl.load(EA + kn_base + offs_n, mask=col_ok, other=1.0)
    t_e = tl.load(T + t_base + tl.minimum(pid_n * BLOCK + BLOCK - 1, N - 1))
    mu = tl.load(MU + h)
    v_inf = tl.load(VINF + h)
    vfa = tl.load(VFA + h)
    mua = tl.load(MUA + h)
    log_eta = tl.load(LOGETA + h)
    kappa = tl.load(KAPPA + h)
    mu2 = mu * LOG2E
    mua2 = mua * LOG2E
    vf = v.to(tl.float32)

    dk = tl.zeros([BLOCK, D2], dtype=tl.float32)
    dv = tl.zeros([BLOCK, DV], dtype=tl.float32)
    dk_sq = tl.zeros([BLOCK], dtype=tl.float32)
    dlb = tl.zeros([BLOCK], dtype=tl.float32)
    dcs = tl.zeros([BLOCK], dtype=tl.float32)
    cxr = tl.zeros([BLOCK], dtype=tl.float32)    # PERSIST: column sums of g_x R^2 and of -da a^2
    cva = tl.zeros([BLOCK], dtype=tl.float32)
    n_qb = tl.cdiv(N, R * BLOCK)
    if WINDOW:      # the row blocks whose first row's window still reaches this key tile (rows only get later)
        win = tl.load(WIN + h)
        last = (pid_n + 2) // R                  # (the tile's last key is the one a window reaches longest)
        for qb in range((pid_n + 2) // R, n_qb):
            last = tl.where(tl.load(T + t_base + tl.minimum(qb * R * BLOCK, N - 1)) - t_e <= win, qb + 1, last)
        n_qb = last
    else:
        win = 0.0
    for qb in range((pid_n + 2) // R, n_qb):     # the row blocks with rows that pool this key tile
        offs_m = qb * (R * BLOCK) + tl.arange(0, R * BLOCK)
        row_ok = offs_m < N
        pool = row_ok & (offs_m // BLOCK >= pid_n + 2)
        q = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * sqn + offs_d[None, :], mask=row_ok[:, None], other=0.0)
        q_sq = tl.load(QSQ + bh * N + offs_m, mask=row_ok, other=0.0)
        t_q = tl.load(T + t_base + tl.minimum(offs_m, N - 1))
        if WINDOW:  # rows past every key's window: a = 0, and their g_S, rho may be unwritten (a skipped tile)
            pool = pool & (t_q - t_e <= win)
        zr = tl.load(ZR + bh * N + offs_m, mask=row_ok, other=0.0)
        g_acc = tl.load(DACC + b * sab + h * sah + offs_m[:, None] * san + offs_v[None, :], mask=row_ok[:, None],
                        other=0.0)
        row_idx = (bh * N + tl.minimum(offs_m, N - 1)) * NT + pid_n
        g_s = tl.load(GS + row_idx, mask=pool, other=0.0)
        rho = tl.load(RHO + row_idx, mask=pool, other=0.0)
        ek, r2_raw, r2, sv, inv_s, log2_r_raw, lo, a, e_e, drift = _pool_pair(
            q, q_sq, t_q, zr, k, k_sq, t_k, cs, lb, ea_k, t_e, mu2, v_inf, vfa, mua2, log_eta, kappa, win, IEEE, PERSIST, WINDOW)
        if IEEE:
            dp = tl.dot(g_acc, tl.trans(vf), input_precision="ieee")
        else:
            dp = tl.dot(g_acc, tl.trans(vf))
        da = tl.where(pool[:, None], g_s[:, None] * (e_e * e_e)[None, :] + rho[:, None] * e_e[None, :] * dp, 0.0)
        pv = tl.where(pool[:, None], rho[:, None] * a * e_e[None, :], 0.0)    # each pair's weight on dacc_i
        if IEEE:
            dv += tl.dot(tl.trans(pv), g_acc, input_precision="ieee")
        else:
            dv += tl.dot(tl.trans(pv), g_acc)
        dlogr = tl.where((log2_r_raw < LOG_R_MAX * LOG2E) & (log2_r_raw > lo) & pool[:, None],
                         -da * a * (1.0 - a * drift[None, :]), 0.0)
        g_x = -dlogr
        dlb += tl.sum(dlogr, 0)
        if PERSIST:      # s_a = eta_a,j^2 per key: deta_a,j^2 and the per-head sums from column sums (below)
            cxr += tl.sum(g_x * r2, 0)
            cva += tl.sum(-da * a * a, 0)
        else:
            dcs += tl.sum(g_x * (kappa * r2 * inv_s - log_eta) * inv_s, 0)   # deta_a,j^2 (SPLIT: in DCS)
        dr2 = tl.where(r2_raw > 0.0, (-kappa * g_x) * inv_s, 0.0)
        dk_sq += tl.sum(dr2, 0)
        ds = -2.0 * ek * dr2
        qf = q.to(tl.float32)
        if IEEE:
            dk += tl.dot(tl.trans(ds), qf, input_precision="ieee")
        else:
            dk += tl.dot(tl.trans(ds), qf)
    if PERSIST:      # with cx = -dlb: deta_a,j^2 = (c cxr / s - beta cx) / s; dbeta = -sum_j cx_j log s_j;
        cx = -dlb    # dc = -sum_j cxr_j / s_j; dv_inf = sum_j cva_j (1 - E_ej^2); dv_f,a = 0 (E_a = 1)
        inv_sj = tl.where(col_ok, 1.0 / ea_k, 0.0)
        dcs = (kappa * cxr * inv_sj - log_eta * cx) * inv_sj
        e_k = tl.exp2(-mu2 * (t_e - t_k))                                     # E_ej of this key tile
        tl.atomic_add(GPAR + bh * 6 + 1, tl.sum(tl.where(col_ok, cva * (1.0 - e_k * e_k), 0.0), 0), sem="relaxed")
        tl.atomic_add(GPAR + bh * 6 + 2, tl.sum(tl.where(col_ok, -cx * (tl.log2(ea_k) / LOG2E), 0.0), 0),
                      sem="relaxed")
        tl.atomic_add(GPAR + bh * 6 + 3, tl.sum(-cxr * inv_sj, 0), sem="relaxed")
    # added to the tail's (written atomically by the rows pass, which has finished)
    dk_ptr = DK + b * sdkb + h * sdkh + offs_n[:, None] * sdkn + offs_d[None, :]
    dv_ptr = DVV + b * sdvb + h * sdvh + offs_n[:, None] * sdvn + offs_v[None, :]
    tl.store(dk_ptr, tl.load(dk_ptr, mask=col_ok[:, None], other=0.0) + dk, mask=col_ok[:, None])
    tl.store(dv_ptr, tl.load(dv_ptr, mask=col_ok[:, None], other=0.0) + dv, mask=col_ok[:, None])
    tl.store(DKSQ + kn_base + offs_n, tl.load(DKSQ + kn_base + offs_n, mask=col_ok, other=0.0) + dk_sq, mask=col_ok)
    tl.store(DLB + kn_base + offs_n, tl.load(DLB + kn_base + offs_n, mask=col_ok, other=0.0) + dlb, mask=col_ok)
    tl.store(DCS + kn_base + offs_n, tl.load(DCS + kn_base + offs_n, mask=col_ok, other=0.0) + dcs, mask=col_ok)


# (R, num_warps, num_stages): R model tiles per block of query rows (R * B_t rows, up to 128)
_BASE_CONFIGS = [(4, 2), (4, 3), (8, 2), (2, 2), (4, 1)]
_TUNED = {}


def _configs(tile):
    return [(rr,) + c for rr in (1, 2, 4) if rr * tile <= 128 for c in _BASE_CONFIGS]


def _tuned(key, run, tile):
    """The fastest of _configs(tile) for `run(cfg)` (median of 5 timed calls after 2 warm-ups), cached under key."""
    cfg = _TUNED.get(key)
    if cfg is not None:
        return cfg
    best, best_ms = None, float("inf")
    for cfg in _configs(tile):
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
        raise RuntimeError(f"no tiled DKA configuration fits for {key}")
    _TUNED[key] = best
    return best


def _prep(q, k, v, t, q_sq, k_sq, mu, v_inf, beta, c, rel, split):
    B, H, N, _ = q.shape
    q, k, v = (x if x.stride(-1) == 1 else x.contiguous() for x in (q, k, v))
    t = t.to(torch.float32).expand(B, N).contiguous()
    q_sq, k_sq = (x.to(torch.float32).contiguous() for x in (q_sq, k_sq))
    vfa, ea, mua = split
    consts = [x.to(torch.float32).expand(*s).contiguous()
              for x, s in ((mu, (H,)), (v_inf, (H,)), (vfa, (H,)), (ea, (B, H, N)), (mua, (H,)), (beta, (H,)),
                           (c, (H,)))]
    cs, lb, zr = (x.to(torch.float32).expand(B, H, N).contiguous() for x in rel)
    return q, k, v, t, q_sq, k_sq, consts, cs, lb, zr


def tiled_dka_forward(q, k, v, t, q_sq, k_sq, mu, v_inf, beta, c, rel, split, tile, config=None, ablate=0, win=None):
    """
    (acc, log_sig, ckpt, u) of tiled DKA (the rare relevance with persistent addressing), causal: q, k [B, H, N, 2D],
    v [B, H, N, Dv] (one dtype), t [B|1, N], q_sq, k_sq [B, H, N]; mu, v_inf, beta, c [H] (the value block's decay and
    v_inf; the relevance's beta and c = beta / d); rel = (eta_v,j^2, lb_j, zeta_i), split = (v_f,a [H], eta_a,j^2,
    mu_a [H]) as dka_fused_forward's. ckpt [B, H, N, cdiv(N, tile)]: the variance entering every key tile.
    config: (R, num_warps, num_stages), else tuned per shape on first use. ablate (benchmarking only, wrong values):
    bit 1 skips the exact tiles, bit 2 the checkpoints. win [H] (time units, or None): each head's window; a row does
    not observe keys older than it (as dka_fused_forward's), and the pooled tiles before every row's window are skipped.
    """
    B, H, N, D2 = q.shape
    DV = v.shape[-1]
    q, k, v, t, q_sq, k_sq, consts, cs, lb, zr = _prep(q, k, v, t, q_sq, k_sq, mu, v_inf, beta, c, rel, split)
    nt = triton.cdiv(N, tile)
    acc = torch.empty(B, H, N, DV, device=q.device, dtype=torch.float32)
    log_sig = torch.empty(B, H, N, device=q.device, dtype=torch.float32)
    u = torch.empty(B, H, N, device=q.device, dtype=torch.float32)
    ck = torch.empty(B, H, N, nt, device=q.device, dtype=torch.float32)

    def run(cfg):
        _tiled_fwd_kernel[(triton.cdiv(N, cfg[0] * tile), B * H)](
            q, k, v, t, q_sq, k_sq, *consts, acc, log_sig, ck, cs, lb, zr, u, wn,
            q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2), acc.stride(0), acc.stride(1), acc.stride(2), t.stride(0), H, N, nt,
            D2=D2, DV=DV, BLOCK=tile, R=cfg[0], IEEE=q.dtype == torch.float32, PERSIST=persist,
            TAIL=not ablate & 1, STORE=not ablate & 2, WINDOW=win is not None, num_warps=cfg[1], num_stages=cfg[2])

    persist = bool((split[2] == 0).all())
    wn = win.to(torch.float32).contiguous() if win is not None else consts[0]       # (a dummy pointer when off)
    run(config or _tuned(("fwd", N, D2, DV, q.dtype, B * H, tile, torch.cuda.get_device_name(q.device), persist,
                          ablate, win is not None), run, tile))
    return acc, log_sig, ck, u


def tiled_dka_backward(q, k, v, t, q_sq, k_sq, mu, v_inf, beta, c, rel, split, tile, acc, ckpt, u, dacc, dlog_sig,
                       du, config=None, ablate=0, win=None):
    """
    Gradients of tiled_dka_forward for upstream (dacc, dlog_sig, du): dq, dk, dv [B, H, N, .] float32 (with the paths
    through |q|^2 and |k|^2), dv_inf, dbeta, dc [H], dlb, dzeta [B, H, N], dv_f,a [H] and deta_a,j^2 [B, H, N] (mu, mu_a
    and eta_v,j^2 take none: the decays are fixed, and eta_v,j^2 enters R only through lb and the cap).
    config: ((R, num_warps, num_stages) of the rows pass, of the keys pass), else tuned per shape on first use.
    ablate (benchmarking only, wrong values): bit 1 skips the exact tiles, bit 2 the stores of g_S and rho. win: as
    tiled_dka_forward's.
    """
    B, H, N, D2 = q.shape
    DV = v.shape[-1]
    q, k, v, t, q_sq, k_sq, consts, cs, lb, zr = _prep(q, k, v, t, q_sq, k_sq, mu, v_inf, beta, c, rel, split)
    nt = triton.cdiv(N, tile)
    acc, u = acc.contiguous(), u.contiguous()
    dacc = dacc.to(torch.float32).contiguous()
    dlog_sig = dlog_sig.to(torch.float32).contiguous()
    du = du.to(torch.float32).contiguous()
    strides = (q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
               v.stride(0), v.stride(1), v.stride(2), acc.stride(0), acc.stride(1), acc.stride(2), t.stride(0))
    persist = bool((split[2] == 0).all())
    meta = dict(D2=D2, DV=DV, BLOCK=tile, IEEE=q.dtype == torch.float32, PERSIST=persist, WINDOW=win is not None)
    dev_key = (N, D2, DV, q.dtype, B * H, tile, torch.cuda.get_device_name(q.device), persist, ablate, win is not None)
    wn = win.to(torch.float32).contiguous() if win is not None else consts[0]

    def rows(cfg):
        out = dict(dq=torch.empty(B, H, N, D2, device=q.device, dtype=torch.float32),
                   dk=torch.zeros(B, H, N, D2, device=q.device, dtype=torch.float32),
                   dv=torch.zeros(B, H, N, DV, device=q.device, dtype=torch.float32),
                   dq_sq=torch.empty(B, H, N, device=q.device, dtype=torch.float32),
                   dk_sq=torch.zeros(B, H, N, device=q.device, dtype=torch.float32),
                   gpar=torch.zeros(B * H, 6, device=q.device, dtype=torch.float32),
                   dcs=torch.zeros(B, H, N, device=q.device, dtype=torch.float32),
                   dlb=torch.zeros(B, H, N, device=q.device, dtype=torch.float32),
                   dzr=torch.empty(B, H, N, device=q.device, dtype=torch.float32),
                   gs=torch.empty(B, H, N, nt, device=q.device, dtype=torch.float32),     # (the keys pass reads
                   rho=torch.empty(B, H, N, nt, device=q.device, dtype=torch.float32))    # only pooled entries)
        o = out
        _tiled_bwd_rows_kernel[(triton.cdiv(N, cfg[0] * tile), B * H)](
            q, k, v, t, q_sq, k_sq, *consts, acc, dacc, dlog_sig, ckpt, o["gs"], o["rho"], o["dq"], o["dk"], o["dv"],
            o["dq_sq"], o["dk_sq"], o["gpar"], cs, lb, o["dcs"], o["dlb"], zr, o["dzr"], u, du, *strides,
            o["dk"].stride(0), o["dk"].stride(1), o["dk"].stride(2), o["dv"].stride(0), o["dv"].stride(1),
            o["dv"].stride(2), H, N, nt, wn, R=cfg[0], **meta, TAIL=not ablate & 1, STORE=not ablate & 2,
            num_warps=cfg[1], num_stages=cfg[2])
        return out

    def keys(cfg, o):
        _tiled_bwd_keys_kernel[(nt, B * H)](
            q, k, v, t, q_sq, k_sq, *consts, dacc, o["gs"], o["rho"], o["dk"], o["dv"], o["dk_sq"], cs, lb, o["dcs"],
            o["dlb"], zr, o["gpar"], *strides, o["dk"].stride(0), o["dk"].stride(1), o["dk"].stride(2), o["dv"].stride(0),
            o["dv"].stride(1), o["dv"].stride(2), H, N, nt, wn, R=cfg[0], **meta, num_warps=cfg[1],
            num_stages=cfg[2])

    cfg_r = config[0] if config else _tuned(("rows",) + dev_key, rows, tile)
    o = rows(cfg_r)
    cfg_k = config[1] if config else _TUNED.get(("keys",) + dev_key)
    if cfg_k is None:                             # (the keys pass adds into o: tune on copies)
        cfg_k = _tuned(("keys",) + dev_key, lambda cfg: keys(cfg, {n: x.clone() for n, x in o.items()}), tile)
    keys(cfg_k, o)
    dq = o["dq"] + 2 * q.float() * o["dq_sq"][..., None]
    dk = o["dk"] + 2 * k.float() * o["dk_sq"][..., None]
    g = o["gpar"].view(B, H, 6).sum(0)
    return dq, dk, o["dv"], g[:, 1], g[:, 2], g[:, 3], o["dlb"], o["dzr"], g[:, 4], o["dcs"]


class FusedTiledDKA(torch.autograd.Function):
    """(acc, log_sig, u) of tiled DKA with the Triton forward and backward (FusedDKARel's interface for the rare
    relevance with persistent addressing): q, k, v [B, H, N, 2D | Dv], t [B|1, N] (no gradient), mu (no gradient),
    v_inf, beta, c [H], eta, lb, zr [B|1, H, N], vfa [H], ea [B|1, H, N], mua [H] (no gradient), tile, win [H] or None
    (no gradient)."""

    @staticmethod
    def forward(ctx, q, k, v, t, mu, v_inf, beta, c, eta, lb, zr, vfa, ea, mua, tile, win=None):
        q_sq, k_sq = q.float().pow(2).sum(-1), k.float().pow(2).sum(-1)
        acc, log_sig, ckpt, u = tiled_dka_forward(q, k, v, t, q_sq, k_sq, mu, v_inf, beta, c, (eta, lb, zr),
                                                  (vfa, ea, mua), tile, win=win)
        ctx.save_for_backward(q, k, v, t, mu, v_inf, beta, c, eta, lb, zr, vfa, ea, mua, acc, ckpt, u)
        ctx.tile, ctx.win = tile, win
        return acc, log_sig, u

    @staticmethod
    def backward(ctx, dacc, dlog_sig, du):
        q, k, v, t, mu, v_inf, beta, c, eta, lb, zr, vfa, ea, mua, acc, ckpt, u = ctx.saved_tensors
        if ctx.needs_input_grad[4] or ctx.needs_input_grad[13]:
            raise NotImplementedError("tiled DKA keeps the decays fixed (mu, mu_a are buffers in every preset)")
        dacc = torch.zeros_like(acc) if dacc is None else dacc
        dlog_sig = torch.zeros_like(acc[..., 0]) if dlog_sig is None else dlog_sig
        du = torch.zeros_like(u) if du is None else du
        q_sq, k_sq = q.float().pow(2).sum(-1), k.float().pow(2).sum(-1)
        dq, dk, dv, dv_inf, dbeta, dc, dlb, dzr, dvfa, dea = tiled_dka_backward(
            q, k, v, t, q_sq, k_sq, mu, v_inf, beta, c, (eta, lb, zr), (vfa, ea, mua), ctx.tile, acc, ckpt, u, dacc,
            dlog_sig, du, win=ctx.win)
        fit = lambda g, x: (g.sum(dim=0, keepdim=True) if g.shape != x.shape else g).to(x.dtype)   # [1, H, N] inputs
        return (dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), None, None, dv_inf.to(v_inf.dtype),
                dbeta.to(beta.dtype), dc.to(c.dtype), torch.zeros_like(eta), fit(dlb, lb), fit(dzr, zr),
                dvfa.to(vfa.dtype), fit(dea, ea), None, None, None)


@torch.compiler.disable      # the Triton launches and the tuner stay outside an enclosing torch.compile
def fused_tiled_dka_call(q, k, v, t, mu, v_inf, beta, c, eta, lb, zr, vfa, ea, mua, tile, win=None):
    return FusedTiledDKA.apply(q, k, v, t, mu, v_inf, beta, c, eta, lb, zr, vfa, ea, mua, tile, win)

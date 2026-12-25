"""
Fused DKA-C kernel (Triton) for the thread model's relevance with the lag-dependent variance, specified in
dka/fused_rel_reference.py: per pair

    w = log E - log s + log rel(x),   x = z_i + b_j - c R^2 / s - beta log s,   s = v_inf (1 - E^2) + eta_j^2,

with log rel(x) = -softplus(-x) (SIG, the relevance) or x (its rare-relevance limit); beta and c = beta / d per head,
eta_j^2 and the key-only part b_j of the log-odds per key (b_j formed outside the kernel), z_i = zeta_i per query. The
forward pass keeps the lean kernel's running maximum and sums (o1 = acc / l1, lse1 = m + log l1, lse2 = m + log l2
with l2 = sum p E; dka/fused.py), and the backward pass its two-kernel layout (dK/dV per key block, dQ per query block,
every sum within one program). Compared with the lean kernel, each pair also costs a reciprocal and a log of s, and the
sigmoid a softplus. The softmax exponentials are base 2.

PERSIST (split_dynamics with mu_a = 0 in every head, persistent addressing): E_a = 1, so the address test's s_a =
eta_a,j^2 and its reciprocal and log are per key ([1, BLOCK_N] rows), not per pair.

ROWB (sharpening, the layer's length tempering): beta is per query row, beta_i = tau_h + s_h log m_eff,i, and scales the
whole log-likelihood ratio, x = z_i + beta_i (g_j - R^2 / (d s) - log s); BB then holds the unscaled key term g_j and C
the head's 1 / d (so c_i = beta_i / d), and the backward pass returns dL/dbeta_i per row (from the dQ kernel) and dL/dg_j
per key, with no per-head dbeta or dc.
"""
import torch
import triton
import triton.language as tl
from triton.runtime.errors import OutOfResources

from .fused import _CONFIGS, _BWD_CONFIGS, _time_launch, row_dot

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _pair_logit(e, log2_e, sv, r2, zr, bb, beta, c, SIG: tl.constexpr, sp=None, ROWB: tl.constexpr = False):
    """The pair logit w in units of log2, and x in units of log2 (x2). sv: the test's variance; sp: the pooling's
    (-log s), None = sv (split_dynamics: the address block's s_a and the value block's s_v). ROWB: beta and c are
    [BLOCK_M] vectors (one per query row) and bb the unscaled key term g_j, so x = z + beta (g_j - ...)."""
    log2_s = tl.log2(sv)
    inv_sv = 1.0 / sv                            # (a [1, BLOCK_N] row under PERSIST)
    if sp is None:
        log2_p = log2_s
    else:
        log2_p = tl.log2(sp)
    if ROWB:
        x2 = ((zr * LOG2E)[:, None] + (beta * LOG2E)[:, None] * bb[None, :] - (c * LOG2E)[:, None] * (r2 * inv_sv)
              - beta[:, None] * log2_s)
    else:
        x2 = (zr * LOG2E)[:, None] + (bb * LOG2E)[None, :] - (c * LOG2E) * (r2 * inv_sv) - beta * log2_s
    if SIG:                                      # log2 sigmoid(x) = -log2(1 + 2^-x2), stable for either sign
        w = log2_e - log2_p - (tl.maximum(-x2, 0.0) + tl.log2(1.0 + tl.exp2(-tl.abs(x2))))
    else:
        w = log2_e - log2_p + x2
    return w, x2


@triton.jit
def _rel_fwd_tile(acc, l1, l2, m_i, q, q_sq, t_q, zr, offs_m, start_n, K, V, KSQ, ETA, BB, T, k_base, v_base,
                  kn_base, t_base, skn, svn, N, mu2, v_inf, vv, ev, mua2,  beta, c, win,
                  D2: tl.constexpr, DV: tl.constexpr, BLOCK_N: tl.constexpr, CAUSAL: tl.constexpr,
                  MASK: tl.constexpr, IEEE: tl.constexpr, SIG: tl.constexpr, WINDOW: tl.constexpr = False,
                  SPLIT: tl.constexpr = False, ROWB: tl.constexpr = False, PERSIST: tl.constexpr = False):
    """One key block: the pair logits and the update of the running maximum and sums."""
    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D2)
    offs_v = tl.arange(0, DV)
    if MASK:
        col_ok = offs_n < N
        k = tl.load(K + k_base + offs_n[:, None] * skn + offs_d[None, :], mask=col_ok[:, None], other=0.0)
        v = tl.load(V + v_base + offs_n[:, None] * svn + offs_v[None, :], mask=col_ok[:, None], other=0.0)
        k_sq = tl.load(KSQ + kn_base + offs_n, mask=col_ok, other=0.0)
        eta = tl.load(ETA + kn_base + offs_n, mask=col_ok, other=1.0)
        bb = tl.load(BB + kn_base + offs_n, mask=col_ok, other=0.0)
        t_k = tl.load(T + t_base + offs_n, mask=col_ok, other=0.0)
    else:
        k = tl.load(K + k_base + offs_n[:, None] * skn + offs_d[None, :])
        v = tl.load(V + v_base + offs_n[:, None] * svn + offs_v[None, :])
        k_sq = tl.load(KSQ + kn_base + offs_n)
        eta = tl.load(ETA + kn_base + offs_n)
        bb = tl.load(BB + kn_base + offs_n)
        t_k = tl.load(T + t_base + offs_n)
    if IEEE:                                                                    # float32 inputs: no TF32
        s = tl.dot(q, tl.trans(k), input_precision="ieee")
    else:
        s = tl.dot(q, tl.trans(k))                                              # float32 accumulation
    lag = t_q[:, None] - t_k[None, :]
    lag = tl.maximum(lag, 0.0) if CAUSAL else tl.abs(lag)
    log2_e = -mu2 * lag
    e = tl.exp2(log2_e)
    e2 = e * e
    if SPLIT and PERSIST:                        # persistent addressing: E_a = 1, s_a = eta_a,j^2 per key
        ek = tl.zeros_like(eta)[None, :] + 1.0
    elif SPLIT:                                  # the address block: E_a = e^{-mu_a lag} in the residual and test
        ek = tl.exp2(-mua2 * lag)
    else:
        ek = e
    ek2 = ek * ek
    sv = v_inf * (1.0 - ek2) + eta[None, :]                                     # s_ij >= eta_j^2 > 0
    r2 = tl.maximum(k_sq[None, :] + ek2 * q_sq[:, None] - 2.0 * ek * s, 0.0)
    if SPLIT:                                    # the value block's s_v = v_inf,v (1 - E^2) + eta_v,j^2 in -log s
        if MASK:
            evk = tl.load(ev + kn_base + offs_n, mask=col_ok, other=1.0)
        else:
            evk = tl.load(ev + kn_base + offs_n)
        w, x2 = _pair_logit(e, log2_e, sv, r2, zr, bb, beta, c, SIG, vv * (1.0 - e2) + evk[None, :], ROWB=ROWB)
    else:
        w, x2 = _pair_logit(e, log2_e, sv, r2, zr, bb, beta, c, SIG, ROWB=ROWB)
    if MASK:
        keep = col_ok[None, :]
        if CAUSAL:
            keep = keep & (offs_m[:, None] >= offs_n[None, :])
        if WINDOW:                               # keys older than the row's window
            keep = keep & (t_q[:, None] - t_k[None, :] <= win)
        w = tl.where(keep, w, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(w, 1))
    if WINDOW:      # a row with no key yet (a tile wholly before its window): keep its sums at 0, not NaN
        m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
    else:
        m_ref = m_new
    alpha = tl.exp2(m_i - m_ref)
    p = tl.exp2(w - m_ref[:, None])
    l1 = l1 * alpha + tl.sum(p, 1)
    l2 = l2 * alpha + tl.sum(p * e, 1)
    if IEEE:
        acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
    else:
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return acc, l1, l2, m_new


@triton.jit
def _rel_fwd_kernel(Q, K, V, T, QSQ, KSQ, ETA, BB, Z, MU, VINF, VV, EV, MUA, BETA, C, O, LSE1, LSE2, WIN, BROW,
                    sqb, sqh, sqn, skb, skh, skn, svb, svh, svn, sob, soh, son, stb, H, N,
                    D2: tl.constexpr, DV: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                    CAUSAL: tl.constexpr, IEEE: tl.constexpr, SIG: tl.constexpr, WINDOW: tl.constexpr = False,
                    SPLIT: tl.constexpr = False, ROWB: tl.constexpr = False, PERSIST: tl.constexpr = False):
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
    t_q = tl.load(T + b * stb + offs_m, mask=row_ok, other=0.0)
    zr = tl.load(Z + bh * N + offs_m, mask=row_ok, other=0.0)
    mu2 = tl.load(MU + h) * LOG2E
    v_inf = tl.load(VINF + h)
    vv = tl.load(VV + h)
    ev = EV                                      # each key's eta_v,j^2, read by the tiles (SPLIT)
    mua2 = tl.load(MUA + h) * LOG2E
    beta = tl.load(BETA + h)
    c = tl.load(C + h)
    if ROWB:                                     # one beta per query row (c = beta_i / d)
        beta = tl.load(BROW + bh * N + offs_m, mask=row_ok, other=1.0)
        c = beta * c
    k_base, v_base, kn_base, t_base = b * skb + h * skh, b * svb + h * svh, bh * N, b * stb

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l1 = tl.zeros([BLOCK_M], dtype=tl.float32)
    l2 = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, DV], dtype=tl.float32)
    if CAUSAL:
        diag = pid_m * BLOCK_M                       # key blocks before the diagonal: every pair visible, no masks
        if WINDOW:   # keys older than W_h = WIN[h] (time): blocks before every row's window skipped, blocks across
            win = tl.load(WIN + h)                   # a window's edge masked
            t_row0 = tl.load(T + b * stb + tl.minimum(diag, N - 1))
            t_row1 = tl.load(T + b * stb + tl.minimum(diag + BLOCK_M - 1, N - 1))
            first = diag * 0
            for s0 in range(0, diag, BLOCK_N):
                first = tl.where(t_row0 - tl.load(T + b * stb + s0 + BLOCK_N - 1) > win, s0 + BLOCK_N, first)
            for start_n in range(first, diag, BLOCK_N):
                if t_row1 - tl.load(T + b * stb + start_n) > win:
                    acc, l1, l2, m_i = _rel_fwd_tile(acc, l1, l2, m_i, q, q_sq, t_q, zr, offs_m, start_n, K, V, KSQ,
                                                     ETA, BB, T, k_base, v_base, kn_base, t_base, skn, svn, N, mu2,
                                                     v_inf, vv, ev, mua2,  beta, c, win, D2, DV, BLOCK_N, CAUSAL,
                                                     True, IEEE,
                                                     SIG,
                                                     True, SPLIT=SPLIT, ROWB=ROWB, PERSIST=PERSIST)
                else:
                    acc, l1, l2, m_i = _rel_fwd_tile(acc, l1, l2, m_i, q, q_sq, t_q, zr, offs_m, start_n, K, V, KSQ,
                                                     ETA, BB, T, k_base, v_base, kn_base, t_base, skn, svn, N, mu2,
                                                     v_inf, vv, ev, mua2,  beta, c, win, D2, DV, BLOCK_N, CAUSAL, False,
                                                     IEEE, SIG,
                                                     False, SPLIT=SPLIT, ROWB=ROWB, PERSIST=PERSIST)
        else:
            win = 0.0
            for start_n in range(0, diag, BLOCK_N):
                acc, l1, l2, m_i = _rel_fwd_tile(acc, l1, l2, m_i, q, q_sq, t_q, zr, offs_m, start_n, K, V, KSQ, ETA,
                                                 BB, T, k_base, v_base, kn_base, t_base, skn, svn, N, mu2, v_inf, vv,
                                                 ev, mua2,
                                                 beta, c, win, D2, DV, BLOCK_N, CAUSAL, False, IEEE, SIG, SPLIT=SPLIT, ROWB=ROWB, PERSIST=PERSIST)
        for start_n in range(diag, tl.minimum(diag + BLOCK_M, N), BLOCK_N):
            acc, l1, l2, m_i = _rel_fwd_tile(acc, l1, l2, m_i, q, q_sq, t_q, zr, offs_m, start_n, K, V, KSQ, ETA,
                                             BB, T, k_base, v_base, kn_base, t_base, skn, svn, N, mu2, v_inf, vv, ev,
                                             mua2, 
                                             beta,
                                             c, win, D2, DV, BLOCK_N, CAUSAL, True, IEEE, SIG, WINDOW, SPLIT=SPLIT, ROWB=ROWB, PERSIST=PERSIST)
    else:
        for start_n in range(0, N, BLOCK_N):
            acc, l1, l2, m_i = _rel_fwd_tile(acc, l1, l2, m_i, q, q_sq, t_q, zr, offs_m, start_n, K, V, KSQ, ETA,
                                             BB, T, k_base, v_base, kn_base, t_base, skn, svn, N, mu2, v_inf, vv, ev,
                                             mua2, 
                                             beta,
                                             c, 0.0, D2, DV, BLOCK_N, CAUSAL, True, IEEE, SIG, SPLIT=SPLIT, ROWB=ROWB, PERSIST=PERSIST)
    acc = acc / l1[:, None]
    tl.store(O + b * sob + h * soh + offs_m[:, None] * son + offs_v[None, :], acc.to(O.dtype.element_ty),
             mask=row_ok[:, None])
    tl.store(LSE1 + bh * N + offs_m, (m_i + tl.log2(l1)) / LOG2E, mask=row_ok)
    tl.store(LSE2 + bh * N + offs_m, (m_i + tl.log2(l2)) / LOG2E, mask=row_ok)


_TUNED = {}


def _prep(q, k, v, t, eta, b, z):
    B, H, N, _ = q.shape
    q, k, v = (x if x.stride(-1) == 1 else x.contiguous() for x in (q, k, v))
    t = t.to(torch.float32).expand(B, N).contiguous()
    eta, b, z = (x.to(torch.float32).expand(B, H, N).contiguous() for x in (eta, b, z))
    return q, k, v, t, eta, b, z


def rel_forward_triton(q, k, v, t, mu, v_inf, eta, beta, c, b, z, causal=True, sigmoid=False, config=None,
                       win=None, value=None, beta_row=None, persist=False):
    """(o1, lse1, lse2) of the fused forward pass (fused_rel_reference.rel_forward). q, k: [B, H, N, 2D]; v:
    [B, H, N, Dv] (one dtype); t: [B|1, N]; mu, v_inf, beta, c: [H]; eta, b, z: [B|1, H, N]. sigmoid: the relevance
    (else its rare limit). config: (BLOCK_M, BLOCK_N, num_warps, num_stages), else tuned per shape on first use.
    win [H] (time units) or None: each head's window (causal only); a row does not observe keys older than it.
    value = (v_inf,v [H], eta_v,j^2 [B|1, H, N], mu_a [H]): split_dynamics, the pooling's -log s at the value block's
    s_v = v_inf,v (1 - E^2) + eta_v,j^2, while the residual and the test s_a = v_inf (1 - E_a^2) + eta_j^2 take the
    address block's E_a = e^{-mu_a lag} (v_inf, eta then the address block's; mu_a has no gradient); None: one s and
    E. beta_row [B|1, H, N] or None: one beta per query row (sharpening); b is then the unscaled key term g_j and c the
    heads' 1 / d (beta unread). persist: value given with mu_a = 0 in every head (persistent addressing): the
    address test's terms per key."""
    B, H, N, D2 = q.shape
    if win is not None and not causal:
        raise ValueError("windows are causal")
    DV = v.shape[-1]
    q, k, v, t, eta, b, z = _prep(q, k, v, t, eta, b, z)
    q_sq, k_sq = row_dot(q, q), row_dot(k, k)
    split = value is not None
    value = (value[0], value[1].to(torch.float32).expand(B, H, N), value[2]) if split else (v_inf, eta, mu)
    heads = [x.to(torch.float32).contiguous() for x in (mu, v_inf, *value, beta, c)]     # (value unread if not split)
    o = torch.empty(B, H, N, DV, device=q.device, dtype=v.dtype)
    lse1 = torch.empty(B, H, N, device=q.device, dtype=torch.float32)
    lse2 = torch.empty_like(lse1)
    wn = win.to(torch.float32).contiguous() if win is not None else heads[0]     # (a dummy pointer when off)
    rowb = beta_row is not None
    brow = beta_row.to(torch.float32).expand(B, H, N).contiguous() if rowb else heads[0]
    args = (q, k, v, t, q_sq, k_sq, eta, b, z, *heads, o, lse1, lse2, wn, brow,
            q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2), o.stride(0), o.stride(1), o.stride(2), t.stride(0), H, N)
    meta = dict(D2=D2, DV=DV, CAUSAL=causal, IEEE=q.dtype == torch.float32, SIG=sigmoid, WINDOW=win is not None,
                SPLIT=split, ROWB=rowb, PERSIST=split and persist)

    def launch(cfg):
        bm, bn, nw, ns = cfg
        _rel_fwd_kernel[(triton.cdiv(N, bm), B * H)](*args, BLOCK_M=bm, BLOCK_N=bn, num_warps=nw, num_stages=ns,
                                                     **meta)

    if config is None:
        key = (N, D2, DV, q.dtype, causal, B * H, torch.cuda.get_device_name(q.device), sigmoid, win is not None,
               split, rowb, split and persist)
        if key not in _TUNED:
            timed = []
            for cfg in _CONFIGS:
                try:
                    timed.append((_time_launch(lambda: launch(cfg)), cfg))
                except OutOfResources:
                    continue
            if not timed:
                raise RuntimeError(f"no kernel configuration fits for {key}")
            _TUNED[key] = min(timed)[1]
        config = _TUNED[key]
    launch(config)
    return o, lse1, lse2


# ---------------------------------------------------------------------------------------------------------------------
# Backward pass (fused_rel_reference.rel_backward)
# ---------------------------------------------------------------------------------------------------------------------

@triton.jit
def _rel_bwd_core(q, k, v, do, q_sq, k_sq, eta, bb, t_q, zr, t_k, lse1, r12, dlse1, dlse2, dd, offs_m, offs_n, N,
                  mu2, v_inf, vv, ev, mua2,  beta, c, win, CAUSAL: tl.constexpr, MASK: tl.constexpr, IEEE: tl.constexpr,
                  SIG: tl.constexpr, WINDOW: tl.constexpr = False, SPLIT: tl.constexpr = False,
                  ROWB: tl.constexpr = False, PERSIST: tl.constexpr = False):
    """One tile: recomputes the pair terms and returns p, G_w, G_x, G_R2, G_qk, G_s, G_sp, E, R^2, s, q.k and the lag
    (lse1 in units of log2). SPLIT: G_s is dL/ds_a of the test and G_sp dL/ds_v of the pooling (else G_s both, G_sp
    zero), and the residual's transport ek is the address block's E_a (else E); ev: SPLIT, each key's eta_v,j^2
    [BLOCK_N]."""
    if IEEE:
        s = tl.dot(q, tl.trans(k), input_precision="ieee")
        dp = tl.dot(do, tl.trans(v), input_precision="ieee")
    else:
        s = tl.dot(q, tl.trans(k))
        dp = tl.dot(do, tl.trans(v))
    lag = t_q[:, None] - t_k[None, :]
    lag = tl.maximum(lag, 0.0) if CAUSAL else tl.abs(lag)
    log2_e = -mu2 * lag
    e = tl.exp2(log2_e)
    e2 = e * e
    if SPLIT and PERSIST:                        # (as the forward)
        ek = tl.zeros_like(eta)[None, :] + 1.0
    elif SPLIT:
        ek = tl.exp2(-mua2 * lag)
    else:
        ek = e
    ek2 = ek * ek
    sv = v_inf * (1.0 - ek2) + eta[None, :]
    inv_s = 1.0 / sv
    r2 = k_sq[None, :] + ek2 * q_sq[:, None] - 2.0 * ek * s
    kept = r2 > 0.0
    r2 = tl.where(kept, r2, 0.0)
    if SPLIT:
        sp = vv * (1.0 - e2) + ev[None, :]
        w, x2 = _pair_logit(e, log2_e, sv, r2, zr, bb, beta, c, SIG, sp, ROWB=ROWB)
    else:
        sp = sv
        w, x2 = _pair_logit(e, log2_e, sv, r2, zr, bb, beta, c, SIG, ROWB=ROWB)
    if MASK:
        keep = (offs_n[None, :] < N) & (offs_m[:, None] < N)
        if CAUSAL:
            keep = keep & (offs_m[:, None] >= offs_n[None, :])
        if WINDOW:
            keep = keep & (t_q[:, None] - t_k[None, :] <= win)
        w = tl.where(keep, w, float("-inf"))
    p = tl.exp2(w - lse1[:, None])
    g_w = p * (dp - dd[:, None] + dlse1[:, None] + (dlse2 * r12)[:, None] * e)
    if SIG:                                      # d log sigmoid(x) / dx = sigmoid(-x) = 1 / (1 + 2^x2)
        g_x = g_w / (1.0 + tl.exp2(x2))
    else:
        g_x = g_w
    if ROWB:                                     # one beta (and c = beta / d) per query row
        cm = c[:, None]
        bm = beta[:, None]
    else:
        cm = c
        bm = beta
    g_r2 = tl.where(kept, -cm * g_x * inv_s, 0.0)
    if SPLIT:                                    # dL/ds_a (the test) and dL/ds_v (the pooling's -log s_v)
        g_s = g_x * (cm * r2 * inv_s - bm) * inv_s
        g_sp = -g_w / sp
    else:
        g_s = (g_x * (cm * r2 * inv_s - bm) - g_w) * inv_s
        g_sp = g_s * 0.0
    g_qk = -2.0 * ek * g_r2
    return p, g_w, g_x, g_r2, g_qk, g_s, g_sp, e, ek, r2, sv, s, lag


@triton.jit
def _rel_bwd_dkdv_block(dk, dv, dk_sq, d_eta, d_b, p_mu, p_vinf, p_vv, p_ev, p_beta, p_c, start_m, Q, DO, QSQ, T, Z,
                        BROW, LSE1,
                        LSE2, DLSE1, DLSE2, DD, q_base, do_base, n_base, t_base, sqn, sdn, k, v, k_sq, eta, bb, t_k,
                        offs_n, N, mu2, v_inf, vv, ev, mua2,  beta, c, win, D2: tl.constexpr, DVD: tl.constexpr,
                        BLOCK_M: tl.constexpr, CAUSAL: tl.constexpr, MASK: tl.constexpr, IEEE: tl.constexpr,
                        NEED_MU: tl.constexpr, SIG: tl.constexpr, WINDOW: tl.constexpr = False,
                        SPLIT: tl.constexpr = False, ROWB: tl.constexpr = False, PERSIST: tl.constexpr = False):
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D2)
    offs_v = tl.arange(0, DVD)
    row_ok = offs_m < N
    q = tl.load(Q + q_base + offs_m[:, None] * sqn + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    do = tl.load(DO + do_base + offs_m[:, None] * sdn + offs_v[None, :], mask=row_ok[:, None], other=0.0)
    q_sq = tl.load(QSQ + n_base + offs_m, mask=row_ok, other=0.0)
    t_q = tl.load(T + t_base + offs_m, mask=row_ok, other=0.0)
    zr = tl.load(Z + n_base + offs_m, mask=row_ok, other=0.0)
    lse1 = tl.load(LSE1 + n_base + offs_m, mask=row_ok, other=0.0) * LOG2E
    lse2 = tl.load(LSE2 + n_base + offs_m, mask=row_ok, other=0.0) * LOG2E
    dlse1 = tl.load(DLSE1 + n_base + offs_m, mask=row_ok, other=0.0)
    dlse2 = tl.load(DLSE2 + n_base + offs_m, mask=row_ok, other=0.0)
    dd = tl.load(DD + n_base + offs_m, mask=row_ok, other=0.0)
    r12 = tl.exp2(lse1 - lse2)
    if ROWB:                                     # the rows' beta_i (c holds 1 / d)
        beta = tl.load(BROW + n_base + offs_m, mask=row_ok, other=1.0)
        c = beta * c
    p, g_w, g_x, g_r2, g_qk, g_s, g_sp, e, ek, r2, sv, s, lag = _rel_bwd_core(q, k, v, do, q_sq, k_sq, eta, bb, t_q, zr,
    t_k,
                                                                    lse1, r12, dlse1, dlse2, dd, offs_m, offs_n, N,
                                                                    mu2, v_inf, vv, ev, mua2,  beta, c, win, CAUSAL,
                                                                    MASK,
                                                                    IEEE, SIG,
                                                                    WINDOW, SPLIT=SPLIT, ROWB=ROWB, PERSIST=PERSIST)
    if IEEE:
        dv += tl.dot(tl.trans(p), do, input_precision="ieee")
        dk += tl.dot(tl.trans(g_qk), q, input_precision="ieee")
    else:
        dv += tl.dot(tl.trans(p.to(do.dtype)), do)
        dk += tl.dot(tl.trans(g_qk.to(q.dtype)), q)
    dk_sq += tl.sum(g_r2, 0)
    d_eta += tl.sum(g_s, 0)
    if ROWB:                                     # x = z + beta_i g_j - ...: dL/dg_j
        d_b += tl.sum(g_x * beta[:, None], 0)
    else:
        d_b += tl.sum(g_x, 0)
    p_vinf += tl.sum(g_s * (1.0 - ek * ek), 0)
    if SPLIT:
        p_vv += tl.sum(g_sp * (1.0 - e * e), 0)
        p_ev += tl.sum(g_sp, 0)
    p_beta += tl.sum(-g_x * (tl.log2(sv) / LOG2E), 0)
    p_c += tl.sum(-g_x * r2 / sv, 0)
    if NEED_MU:                                  # mu is learned only with learn_decay
        if SPLIT:                                # E only in log E, l2 and s_v (the residual and test take E_a)
            g_loge = g_w + (dlse2 * r12)[:, None] * p * e - 2.0 * vv * e * e * g_sp
        else:
            g_loge = (g_w + (dlse2 * r12)[:, None] * p * e
                      + e * (g_r2 * (2.0 * e * q_sq[:, None] - 2.0 * s) - 2.0 * v_inf * e * g_s))
        p_mu += tl.sum(-g_loge * lag, 0)
    return dk, dv, dk_sq, d_eta, d_b, p_mu, p_vinf, p_vv, p_ev, p_beta, p_c


@triton.jit
def _rel_bwd_dkdv(Q, K, V, T, QSQ, KSQ, ETA, BB, Z, DO, LSE1, LSE2, DLSE1, DLSE2, DD, MU, VINF, VV, EV, MUA, BETA, C,
                  DK, DV, DKSQ, DETA, DB, PMU, PVINF, PVV, PEV, PBETA, PC, WIN, BROW,
                  sqb, sqh, sqn, skb, skh, skn, svb, svh, svn, sdb, sdh, sdn, stb, H, N, NKB,
                  D2: tl.constexpr, DVD: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                  CAUSAL: tl.constexpr, IEEE: tl.constexpr, NEED_MU: tl.constexpr, SIG: tl.constexpr,
                  WINDOW: tl.constexpr = False, SPLIT: tl.constexpr = False, ROWB: tl.constexpr = False, PERSIST: tl.constexpr = False):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D2)
    offs_v = tl.arange(0, DVD)
    col_ok = offs_n < N
    k = tl.load(K + b * skb + h * skh + offs_n[:, None] * skn + offs_d[None, :], mask=col_ok[:, None], other=0.0)
    v = tl.load(V + b * svb + h * svh + offs_n[:, None] * svn + offs_v[None, :], mask=col_ok[:, None], other=0.0)
    k_sq = tl.load(KSQ + bh * N + offs_n, mask=col_ok, other=0.0)
    eta = tl.load(ETA + bh * N + offs_n, mask=col_ok, other=1.0)
    bb = tl.load(BB + bh * N + offs_n, mask=col_ok, other=0.0)
    t_k = tl.load(T + b * stb + offs_n, mask=col_ok, other=0.0)
    mu2 = tl.load(MU + h) * LOG2E
    v_inf = tl.load(VINF + h)
    vv = tl.load(VV + h)
    if SPLIT:                                    # each key's eta_v,j^2
        ev = tl.load(EV + bh * N + offs_n, mask=col_ok, other=1.0)
    else:
        ev = vv
    mua2 = tl.load(MUA + h) * LOG2E
    beta = tl.load(BETA + h)
    c = tl.load(C + h)
    q_base, do_base, n_base, t_base = b * sqb + h * sqh, b * sdb + h * sdh, bh * N, b * stb

    dk = tl.zeros([BLOCK_N, D2], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, DVD], dtype=tl.float32)
    dk_sq = tl.zeros([BLOCK_N], dtype=tl.float32)
    d_eta = tl.zeros([BLOCK_N], dtype=tl.float32)
    d_b = tl.zeros([BLOCK_N], dtype=tl.float32)
    p_mu = tl.zeros([BLOCK_N], dtype=tl.float32)
    p_vinf = tl.zeros([BLOCK_N], dtype=tl.float32)
    p_vv = tl.zeros([BLOCK_N], dtype=tl.float32)
    p_ev = tl.zeros([BLOCK_N], dtype=tl.float32)
    p_beta = tl.zeros([BLOCK_N], dtype=tl.float32)
    p_c = tl.zeros([BLOCK_N], dtype=tl.float32)

    n0 = pid_n * BLOCK_N
    end = N + 0 * n0                                 # query blocks from `end` on are past every key's window
    if WINDOW:
        win = tl.load(WIN + h)
        t_k0 = tl.load(T + b * stb + tl.minimum(n0, N - 1))
        t_k1 = tl.load(T + b * stb + tl.minimum(n0 + BLOCK_N - 1, N - 1))
        for s0 in range((n0 // BLOCK_M) * BLOCK_M, N, BLOCK_M):
            end = tl.where((tl.load(T + b * stb + s0) - t_k1 > win) & (s0 < end), s0, end)
    else:
        win = 0.0
        t_k0 = 0.0
    if CAUSAL and n0 + BLOCK_N <= N:
        # query blocks overlapping the key block need the causal mask; those after it see every key of the block
        lo = (n0 // BLOCK_M) * BLOCK_M
        diag_end = tl.minimum(((n0 + BLOCK_N + BLOCK_M - 1) // BLOCK_M) * BLOCK_M, N)
        for start_m in range(lo, tl.minimum(diag_end, end), BLOCK_M):
            dk, dv, dk_sq, d_eta, d_b, p_mu, p_vinf, p_vv, p_ev, p_beta, p_c = _rel_bwd_dkdv_block(
                dk, dv, dk_sq, d_eta, d_b, p_mu, p_vinf, p_vv, p_ev, p_beta, p_c, start_m, Q, DO, QSQ, T, Z, BROW, LSE1,
                LSE2, DLSE1,
                DLSE2, DD, q_base, do_base, n_base, t_base, sqn, sdn, k, v, k_sq, eta, bb, t_k, offs_n, N, mu2, v_inf,
                vv, ev, mua2,
                beta, c, win, D2, DVD, BLOCK_M, CAUSAL, True, IEEE, NEED_MU, SIG, WINDOW, SPLIT=SPLIT, ROWB=ROWB, PERSIST=PERSIST)
        for start_m in range(diag_end, end, BLOCK_M):
            if WINDOW:               # a query block with some pair beyond its window: masked
                if tl.load(T + b * stb + tl.minimum(start_m + BLOCK_M - 1, N - 1)) - t_k0 > win:
                    dk, dv, dk_sq, d_eta, d_b, p_mu, p_vinf, p_vv, p_ev, p_beta, p_c = _rel_bwd_dkdv_block(
                        dk, dv, dk_sq, d_eta, d_b, p_mu, p_vinf, p_vv, p_ev, p_beta, p_c, start_m, Q, DO, QSQ, T, Z, BROW,
                        LSE1, LSE2,
                        DLSE1, DLSE2, DD, q_base, do_base, n_base, t_base, sqn, sdn, k, v, k_sq, eta, bb, t_k, offs_n,
                        N, mu2, v_inf, vv, ev, mua2,  beta, c, win, D2, DVD, BLOCK_M, CAUSAL, True, IEEE, NEED_MU,
                        SIG, True,
                        SPLIT=SPLIT, ROWB=ROWB, PERSIST=PERSIST)
                else:
                    dk, dv, dk_sq, d_eta, d_b, p_mu, p_vinf, p_vv, p_ev, p_beta, p_c = _rel_bwd_dkdv_block(
                        dk, dv, dk_sq, d_eta, d_b, p_mu, p_vinf, p_vv, p_ev, p_beta, p_c, start_m, Q, DO, QSQ, T, Z, BROW,
                        LSE1, LSE2,
                        DLSE1, DLSE2, DD, q_base, do_base, n_base, t_base, sqn, sdn, k, v, k_sq, eta, bb, t_k, offs_n,
                        N, mu2, v_inf, vv, ev, mua2,  beta, c, win, D2, DVD, BLOCK_M, CAUSAL, False, IEEE, NEED_MU, SIG,
                        False, SPLIT=SPLIT, ROWB=ROWB, PERSIST=PERSIST)
            else:
                dk, dv, dk_sq, d_eta, d_b, p_mu, p_vinf, p_vv, p_ev, p_beta, p_c = _rel_bwd_dkdv_block(
                    dk, dv, dk_sq, d_eta, d_b, p_mu, p_vinf, p_vv, p_ev, p_beta, p_c, start_m, Q, DO, QSQ, T, Z, BROW, LSE1,
                    LSE2,
                    DLSE1, DLSE2, DD, q_base, do_base, n_base, t_base, sqn, sdn, k, v, k_sq, eta, bb, t_k, offs_n, N,
                    mu2, v_inf, vv, ev, mua2,  beta, c, win, D2, DVD, BLOCK_M, CAUSAL, False, IEEE, NEED_MU, SIG,
                    SPLIT=SPLIT, ROWB=ROWB, PERSIST=PERSIST)
    else:                            # non-causal, or the last (partial) key block: masks throughout
        lo = (n0 // BLOCK_M) * BLOCK_M if CAUSAL else 0
        for start_m in range(lo, end, BLOCK_M):
            dk, dv, dk_sq, d_eta, d_b, p_mu, p_vinf, p_vv, p_ev, p_beta, p_c = _rel_bwd_dkdv_block(
                dk, dv, dk_sq, d_eta, d_b, p_mu, p_vinf, p_vv, p_ev, p_beta, p_c, start_m, Q, DO, QSQ, T, Z, BROW, LSE1,
                LSE2, DLSE1,
                DLSE2, DD, q_base, do_base, n_base, t_base, sqn, sdn, k, v, k_sq, eta, bb, t_k, offs_n, N, mu2, v_inf,
                vv, ev, mua2,
                beta, c, win, D2, DVD, BLOCK_M, CAUSAL, True, IEEE, NEED_MU, SIG, WINDOW, SPLIT=SPLIT, ROWB=ROWB, PERSIST=PERSIST)

    dk += 2.0 * k.to(tl.float32) * dk_sq[:, None]           # the |k|^2 term of the pair gradients, fused
    tl.store(DK + b * skb + h * skh + offs_n[:, None] * skn + offs_d[None, :], dk.to(DK.dtype.element_ty),
             mask=col_ok[:, None])
    tl.store(DV + b * svb + h * svh + offs_n[:, None] * svn + offs_v[None, :], dv.to(DV.dtype.element_ty),
             mask=col_ok[:, None])
    tl.store(DKSQ + bh * N + offs_n, dk_sq, mask=col_ok)
    tl.store(DETA + bh * N + offs_n, d_eta, mask=col_ok)
    tl.store(DB + bh * N + offs_n, d_b, mask=col_ok)
    tl.store(PMU + bh * NKB + pid_n, tl.sum(tl.where(col_ok, p_mu, 0.0), 0))
    tl.store(PVINF + bh * NKB + pid_n, tl.sum(tl.where(col_ok, p_vinf, 0.0), 0))
    tl.store(PVV + bh * NKB + pid_n, tl.sum(tl.where(col_ok, p_vv, 0.0), 0))
    if SPLIT:                                    # per key: deta_v,j^2 [B, H, N]
        tl.store(PEV + bh * N + offs_n, p_ev, mask=col_ok)
    tl.store(PBETA + bh * NKB + pid_n, tl.sum(tl.where(col_ok, p_beta, 0.0), 0))
    tl.store(PC + bh * NKB + pid_n, tl.sum(tl.where(col_ok, p_c, 0.0), 0))


@triton.jit
def _rel_bwd_dq_block(dq, dq_sq, dz, dbr, start_n, K, V, KSQ, ETA, BB, T, k_base, v_base, n_base, t_base, skn, svn, q,
                      do, q_sq, t_q, zr, lse1, r12, dlse1, dlse2, dd, offs_m, N, mu2, v_inf, vv, ev, mua2,  beta, c,
                      win,
                      D2: tl.constexpr, DVD: tl.constexpr, BLOCK_N: tl.constexpr, CAUSAL: tl.constexpr,
                      MASK: tl.constexpr, IEEE: tl.constexpr, SIG: tl.constexpr, WINDOW: tl.constexpr = False,
                      SPLIT: tl.constexpr = False, ROWB: tl.constexpr = False, PERSIST: tl.constexpr = False, c0=1.0):
    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D2)
    offs_v = tl.arange(0, DVD)
    col_ok = offs_n < N
    k = tl.load(K + k_base + offs_n[:, None] * skn + offs_d[None, :], mask=col_ok[:, None], other=0.0)
    v = tl.load(V + v_base + offs_n[:, None] * svn + offs_v[None, :], mask=col_ok[:, None], other=0.0)
    k_sq = tl.load(KSQ + n_base + offs_n, mask=col_ok, other=0.0)
    eta = tl.load(ETA + n_base + offs_n, mask=col_ok, other=1.0)
    bb = tl.load(BB + n_base + offs_n, mask=col_ok, other=0.0)
    t_k = tl.load(T + t_base + offs_n, mask=col_ok, other=0.0)
    if SPLIT:                                    # each key's eta_v,j^2
        ev = tl.load(ev + n_base + offs_n, mask=col_ok, other=1.0)
    p, g_w, g_x, g_r2, g_qk, g_s, g_sp, e, ek, r2, sv, s, lag = _rel_bwd_core(q, k, v, do, q_sq, k_sq, eta, bb, t_q, zr,
    t_k,
                                                                    lse1, r12, dlse1, dlse2, dd, offs_m, offs_n, N,
                                                                    mu2, v_inf, vv, ev, mua2,  beta, c, win, CAUSAL,
                                                                    MASK,
                                                                    IEEE, SIG,
                                                                    WINDOW, SPLIT=SPLIT, ROWB=ROWB, PERSIST=PERSIST)
    if IEEE:
        dq += tl.dot(g_qk, k, input_precision="ieee")
    else:
        dq += tl.dot(g_qk.to(k.dtype), k)
    dq_sq += tl.sum(g_r2 * ek * ek, 1)
    dz += tl.sum(g_x, 1)
    if ROWB:                                     # dL/dbeta_i = sum_j G_x (g_j - R^2 / (d s) - log s)
        dbr += tl.sum(tl.where(g_x != 0.0, g_x * (bb[None, :] - c0 * r2 / sv - tl.log(sv)), 0.0), 1)
    return dq, dq_sq, dz, dbr


@triton.jit
def _rel_bwd_dq(Q, K, V, T, QSQ, KSQ, ETA, BB, Z, DO, LSE1, LSE2, DLSE1, DLSE2, DD, MU, VINF, VV, EV, MUA, BETA, C, DQ, DZ,
WIN, BROW, DBROW,
                sqb, sqh, sqn, skb, skh, skn, svb, svh, svn, sdb, sdh, sdn, stb, H, N,
                D2: tl.constexpr, DVD: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                CAUSAL: tl.constexpr, IEEE: tl.constexpr, SIG: tl.constexpr, WINDOW: tl.constexpr = False,
                SPLIT: tl.constexpr = False, ROWB: tl.constexpr = False, PERSIST: tl.constexpr = False):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D2)
    offs_v = tl.arange(0, DVD)
    row_ok = offs_m < N
    q = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * sqn + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    do = tl.load(DO + b * sdb + h * sdh + offs_m[:, None] * sdn + offs_v[None, :], mask=row_ok[:, None], other=0.0)
    q_sq = tl.load(QSQ + bh * N + offs_m, mask=row_ok, other=0.0)
    t_q = tl.load(T + b * stb + offs_m, mask=row_ok, other=0.0)
    zr = tl.load(Z + bh * N + offs_m, mask=row_ok, other=0.0)
    lse1 = tl.load(LSE1 + bh * N + offs_m, mask=row_ok, other=0.0) * LOG2E
    lse2 = tl.load(LSE2 + bh * N + offs_m, mask=row_ok, other=0.0) * LOG2E
    dlse1 = tl.load(DLSE1 + bh * N + offs_m, mask=row_ok, other=0.0)
    dlse2 = tl.load(DLSE2 + bh * N + offs_m, mask=row_ok, other=0.0)
    dd = tl.load(DD + bh * N + offs_m, mask=row_ok, other=0.0)
    r12 = tl.exp2(lse1 - lse2)
    mu2 = tl.load(MU + h) * LOG2E
    v_inf = tl.load(VINF + h)
    vv = tl.load(VV + h)
    ev = EV                                      # each key's eta_v,j^2, read by the tiles (SPLIT)
    mua2 = tl.load(MUA + h) * LOG2E
    beta = tl.load(BETA + h)
    c = tl.load(C + h)
    c0 = c
    if ROWB:                                     # one beta per query row (c = beta_i / d)
        beta = tl.load(BROW + bh * N + offs_m, mask=row_ok, other=1.0)
        c = beta * c
    k_base, v_base, n_base, t_base = b * skb + h * skh, b * svb + h * svh, bh * N, b * stb

    dq = tl.zeros([BLOCK_M, D2], dtype=tl.float32)
    dq_sq = tl.zeros([BLOCK_M], dtype=tl.float32)
    dz = tl.zeros([BLOCK_M], dtype=tl.float32)
    dbr = tl.zeros([BLOCK_M], dtype=tl.float32)
    if CAUSAL:
        diag = pid_m * BLOCK_M                   # key blocks before the diagonal: every pair visible (BLOCK_M % BLOCK_N == 0)
        if WINDOW:                               # as the forward
            win = tl.load(WIN + h)
            t_row0 = tl.load(T + b * stb + tl.minimum(diag, N - 1))
            t_row1 = tl.load(T + b * stb + tl.minimum(diag + BLOCK_M - 1, N - 1))
            first = diag * 0
            for s0 in range(0, diag, BLOCK_N):
                first = tl.where(t_row0 - tl.load(T + b * stb + s0 + BLOCK_N - 1) > win, s0 + BLOCK_N, first)
            for start_n in range(first, diag, BLOCK_N):
                if t_row1 - tl.load(T + b * stb + start_n) > win:
                    dq, dq_sq, dz, dbr = _rel_bwd_dq_block(dq, dq_sq, dz, dbr, start_n, K, V, KSQ, ETA, BB, T, k_base, v_base,
                                                      n_base, t_base, skn, svn, q, do, q_sq, t_q, zr, lse1, r12, dlse1,
                                                      dlse2, dd, offs_m, N, mu2, v_inf, vv, ev, mua2,  beta, c, win,
                                                      D2, DVD,
                                                      BLOCK_N,
                                                      CAUSAL, True, IEEE, SIG, True, SPLIT=SPLIT, ROWB=ROWB, PERSIST=PERSIST, c0=c0)
                else:
                    dq, dq_sq, dz, dbr = _rel_bwd_dq_block(dq, dq_sq, dz, dbr, start_n, K, V, KSQ, ETA, BB, T, k_base, v_base,
                                                      n_base, t_base, skn, svn, q, do, q_sq, t_q, zr, lse1, r12, dlse1,
                                                      dlse2, dd, offs_m, N, mu2, v_inf, vv, ev, mua2,  beta, c, win,
                                                      D2, DVD,
                                                      BLOCK_N,
                                                      CAUSAL, False, IEEE, SIG, False, SPLIT=SPLIT, ROWB=ROWB, PERSIST=PERSIST, c0=c0)
        else:
            win = 0.0
            for start_n in range(0, diag, BLOCK_N):
                dq, dq_sq, dz, dbr = _rel_bwd_dq_block(dq, dq_sq, dz, dbr, start_n, K, V, KSQ, ETA, BB, T, k_base, v_base,
                                                  n_base, t_base, skn, svn, q, do, q_sq, t_q, zr, lse1, r12, dlse1,
                                                  dlse2, dd, offs_m, N, mu2, v_inf, vv, ev, mua2,  beta, c, win, D2,
                                                  DVD,
                                                  BLOCK_N,
                                                  CAUSAL, False, IEEE, SIG, SPLIT=SPLIT, ROWB=ROWB, PERSIST=PERSIST, c0=c0)
        for start_n in range(diag, tl.minimum(diag + BLOCK_M, N), BLOCK_N):
            dq, dq_sq, dz, dbr = _rel_bwd_dq_block(dq, dq_sq, dz, dbr, start_n, K, V, KSQ, ETA, BB, T, k_base, v_base, n_base,
                                              t_base, skn, svn, q, do, q_sq, t_q, zr, lse1, r12, dlse1, dlse2, dd,
                                              offs_m, N, mu2, v_inf, vv, ev, mua2,  beta, c, win, D2, DVD, BLOCK_N,
                                              CAUSAL,
                                              True,
                                              IEEE, SIG, WINDOW, SPLIT=SPLIT, ROWB=ROWB, PERSIST=PERSIST, c0=c0)
    else:
        for start_n in range(0, N, BLOCK_N):
            dq, dq_sq, dz, dbr = _rel_bwd_dq_block(dq, dq_sq, dz, dbr, start_n, K, V, KSQ, ETA, BB, T, k_base, v_base, n_base,
                                              t_base, skn, svn, q, do, q_sq, t_q, zr, lse1, r12, dlse1, dlse2, dd,
                                              offs_m, N, mu2, v_inf, vv, ev, mua2,  beta, c, 0.0, D2, DVD, BLOCK_N,
                                              CAUSAL,
                                              True,
                                              IEEE, SIG, SPLIT=SPLIT, ROWB=ROWB, PERSIST=PERSIST, c0=c0)
    dq += 2.0 * q.to(tl.float32) * dq_sq[:, None]           # the |q|^2 term, fused
    tl.store(DQ + b * sqb + h * sqh + offs_m[:, None] * sqn + offs_d[None, :], dq.to(DQ.dtype.element_ty),
             mask=row_ok[:, None])
    tl.store(DZ + bh * N + offs_m, dz, mask=row_ok)
    if ROWB:
        tl.store(DBROW + bh * N + offs_m, dbr, mask=row_ok)


_TUNED_BWD = {}


def rel_backward_triton(q, k, v, t, mu, v_inf, eta, beta, c, b, z, o, lse1, lse2, do, dlse1, dlse2, causal=True,
                        sigmoid=False, config=None, need_mu=True, win=None, value=None, beta_row=None,
                        persist=False):
    """Gradients (dq, dk, dv, dmu, dv_inf, deta, dbeta, dc, db, dz) of rel_forward_triton
    (fused_rel_reference.rel_backward); deta, db, dz are [B, H, N] (sum them over the batch for inputs broadcast from
    [1, H, N]). config: ((BLOCK_M, BLOCK_N, num_warps, num_stages) of the dK/dV kernel, the same of the dQ kernel),
    else tuned per shape. value as rel_forward_triton's: dv_inf,v [H] and deta_v,j^2 [B, H, N] are then appended.
    beta_row as rel_forward_triton's: dbeta_i [B, H, N] is then appended last (dbeta and dc are then zero).
    """
    B, H, N, D2 = q.shape
    DV = v.shape[-1]
    q, k, v, t, eta, b, z = _prep(q, k, v, t, eta, b, z)
    do = do.contiguous()
    q_sq, k_sq, dd = row_dot(q, q), row_dot(k, k), row_dot(do, o.contiguous())
    lse1, lse2, dlse1, dlse2 = (x.float().contiguous() for x in (lse1, lse2, dlse1, dlse2))
    split = value is not None
    value = (value[0], value[1].float().expand(B, H, N), value[2]) if split else (v_inf, eta, mu)
    heads = [x.float().contiguous() for x in (mu, v_inf, *value, beta, c)]
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    dk_sq, deta, db, dz = (torch.empty_like(q_sq) for _ in range(4))
    strides = (q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
               v.stride(0), v.stride(1), v.stride(2), do.stride(0), do.stride(1), do.stride(2), t.stride(0), H, N)
    common = (q, k, v, t, q_sq, k_sq, eta, b, z, do, lse1, lse2, dlse1, dlse2, dd, *heads)
    rowb = beta_row is not None
    meta = dict(D2=D2, DVD=DV, CAUSAL=causal, IEEE=q.dtype == torch.float32, SIG=sigmoid, WINDOW=win is not None,
                SPLIT=split, ROWB=rowb, PERSIST=split and persist)
    wn = win.to(torch.float32).contiguous() if win is not None else heads[0]         # (a dummy pointer when off)
    brow = beta_row.to(torch.float32).expand(B, H, N).contiguous() if rowb else heads[0]
    dbrow = torch.empty_like(q_sq) if rowb else heads[0]
    partials = {}
    need_mu = bool(need_mu)

    def run_dkdv(cfg):
        bm, bn, nw, ns = cfg
        nkb = triton.cdiv(N, bn)
        parts = [torch.empty(B * H, nkb, device=q.device, dtype=torch.float32) for _ in range(6)]
        parts[3] = torch.empty(B, H, N, device=q.device, dtype=torch.float32)        # deta_v,j^2 per key
        _rel_bwd_dkdv[(nkb, B * H)](*common, dk, dv, dk_sq, deta, db, *parts, wn, brow, *strides, nkb, BLOCK_M=bm,
                                    BLOCK_N=bn, num_warps=nw, num_stages=ns, NEED_MU=need_mu, **meta)
        partials["parts"] = parts

    def run_dq(cfg):
        bm, bn, nw, ns = cfg
        _rel_bwd_dq[(triton.cdiv(N, bm), B * H)](*common, dq, dz, wn, brow, dbrow, *strides, BLOCK_M=bm, BLOCK_N=bn,
                                                 num_warps=nw, num_stages=ns, **meta)

    if config is None:
        key = (N, D2, DV, q.dtype, causal, B * H, torch.cuda.get_device_name(q.device), need_mu, sigmoid,
               win is not None, split, rowb, split and persist)
        if key not in _TUNED_BWD:
            best = []
            for run in (run_dkdv, run_dq):
                timed = []
                for cfg in _BWD_CONFIGS:
                    if run is run_dq and cfg[0] % cfg[1]:     # the dQ kernel's causal split needs BLOCK_M % BLOCK_N == 0
                        continue
                    try:
                        timed.append((_time_launch(lambda: run(cfg)), cfg))
                    except OutOfResources:
                        continue
                best.append(min(timed)[1])
            _TUNED_BWD[key] = tuple(best)
        config = _TUNED_BWD[key]
    run_dkdv(config[0])
    run_dq(config[1])
    p_mu, p_vinf, p_vv, _, p_beta, p_c = (x.view(B, H, -1).sum(dim=(0, 2)) for x in partials["parts"])
    p_ev = partials["parts"][3]
    dmu = p_mu if need_mu else torch.zeros_like(heads[0])
    if rowb:                                     # beta and c enter per row only
        p_beta, p_c = torch.zeros_like(p_beta), torch.zeros_like(p_c)
    return ((dq, dk, dv, dmu, p_vinf, deta, p_beta, p_c, db, dz) + ((p_vv, p_ev) if split else ())
            + ((dbrow,) if rowb else ()))


class FusedRel(torch.autograd.Function):
    """(o1, lse1, lse2) of the relevance update with the lag-dependent variance, with the Triton forward and backward.
    Inputs q, k, v [B, H, N, 2D | Dv] (one dtype), t [B|1, N], mu, v_inf, beta, c [H], eta, b, z [B|1, H, N]; sigmoid:
    the relevance (else its rare limit). vv [H], ev [B|1, H, N], mua [H] (split_dynamics): the value block's v_inf,v
    and each key's eta_v,j^2 and the address decay mu_a (no gradient), or None. beta_row [B|1, H, N] or None: one beta
    per query row (sharpening; b the unscaled key term, c = 1 / d, beta unread).
    """

    @staticmethod
    def forward(ctx, q, k, v, t, mu, v_inf, eta, beta, c, b, z, causal, sigmoid, win=None, vv=None, ev=None,
                mua=None, beta_row=None, persist=False):
        value = None if vv is None else (vv, ev, mua)
        o, lse1, lse2 = rel_forward_triton(q, k, v, t, mu, v_inf, eta, beta, c, b, z, causal, sigmoid, win=win,
                                           value=value, beta_row=beta_row, persist=persist)
        ctx.win, ctx.split, ctx.rowb, ctx.persist = win, value is not None, beta_row is not None, persist
        ctx.save_for_backward(q, k, v, t, mu, v_inf, eta, beta, c, b, z, o, lse1, lse2,
                              *(value if value is not None else ()), *((beta_row,) if beta_row is not None else ()))
        ctx.causal, ctx.sigmoid = causal, sigmoid
        return o, lse1, lse2

    @staticmethod
    def backward(ctx, do, dlse1, dlse2):
        q, k, v, t, mu, v_inf, eta, beta, c, b, z, o, lse1, lse2, *rest = ctx.saved_tensors
        value = rest[:3] if ctx.split else []
        beta_row = rest[-1] if ctx.rowb else None
        do = torch.zeros_like(o) if do is None else do
        dlse1 = torch.zeros_like(lse1) if dlse1 is None else dlse1
        dlse2 = torch.zeros_like(lse2) if dlse2 is None else dlse2
        need_mu = ctx.needs_input_grad[4]
        dq, dk, dv, dmu, dv_inf, deta, dbeta, dc, db, dz, *dvalue = rel_backward_triton(
            q, k, v, t, mu, v_inf, eta, beta, c, b, z, o, lse1, lse2, do.to(o.dtype), dlse1, dlse2, ctx.causal,
            ctx.sigmoid, need_mu=need_mu, win=ctx.win, value=tuple(value) if ctx.split else None, beta_row=beta_row,
            persist=ctx.persist)
        dbrow = dvalue.pop() if ctx.rowb else None
        fit = lambda g, x: (g.sum(dim=0, keepdim=True) if g.shape != x.shape else g).to(x.dtype)   # [1, H, N] inputs
        dvalue = (dvalue[0].to(value[0].dtype), fit(dvalue[1], value[1])) if ctx.split else (None, None)
        return (dq, dk, dv, None, dmu.to(mu.dtype) if need_mu else None, dv_inf.to(v_inf.dtype), fit(deta, eta),
                dbeta.to(beta.dtype), dc.to(c.dtype), fit(db, b), fit(dz, z), None, None, None, *dvalue, None,
                fit(dbrow, beta_row) if ctx.rowb else None, None)


@torch.compiler.disable      # the Triton launches and the tuner stay outside an enclosing torch.compile
def _rel_call(q, k, v, t, mu, v_inf, eta, beta, c, b, z, causal, sigmoid, win=None, vv=None, ev=None, mua=None,
              beta_row=None, persist=False):
    return FusedRel.apply(q, k, v, t, mu, v_inf, eta, beta, c, b, z, causal, sigmoid, win, vv, ev, mua, beta_row,
                          persist)


def rel_triton_update(p, t, Q, K, V, V_rot, cos, sin, config, tau, causal=True, eta_k=None, zeta=None, eta_a=None):
    """
    The layer's dV (and step) through the fused kernel, for weight 'relevance' (sigmoid) or 'rare_relevance' with the
    Gaussian f (exponential form) and the lag-dependent variance: the logit L + log E with L = -log s + log w_ij
    (dka.kernels.relevance_log_weight), beta and c = beta / d in the kernel, the key-only part b_j = beta (|K_j|^2 /
    (d Sigma_inf,j) + log Sigma_inf,j) formed here and zeta_i read per row. flex_update's interface; tau = beta [H]
    (None = 1), or [B|1, N, H] with length tempering (sharpening: one beta per query row, the kernel's ROWB, with the
    unscaled key term g_j); eta_k [B, N, H] each key's eta_j^2 (None: the head's); zeta [H] or [B, N, H].
    split_dynamics: eta_k the value block's eta_v,j^2 and eta_a [B, N, H] the address block's (None: the heads').
    """
    from .flex import combine, null_logit
    B, N, H, D, _ = Q.shape
    if 2 * D < 16 or (2 * D) & (2 * D - 1):
        raise ValueError(f"kernel='triton' needs 2 head_dim >= 16 and a power of two, got head_dim={D}")
    low = torch.is_autocast_enabled(Q.device.type)
    dtype = torch.get_autocast_dtype(Q.device.type) if low else Q.dtype
    f32 = torch.promote_types(dtype, torch.float32)
    flat = lambda X: X.flatten(-2).transpose(1, 2).to(dtype).contiguous()          # [B, H, N, 2D]
    q, k, v = flat(Q), flat(K), flat(V_rot)
    mu = p["mu"].to(f32)
    v_inf = torch.where(mu > 0, p["sigma_sq"].to(f32) / (2 * mu).clamp_min(1e-30), 0.0)   # (static heads: no forcing)
    rowb = tau is not None and tau.dim() == 3                       # sharpening: beta per query row [B|1, N, H]
    beta = tau.to(f32) if tau is not None and not rowb else torch.ones_like(mu)
    eta = (p["eta_sq"].to(f32).expand(B, N, H) if eta_k is None else eta_k.to(f32))   # [B, N, H]
    s_inf = v_inf + eta
    split = {}
    if config.split_dynamics:   # the test and background from the address block, -log s from the value block's
        # (flat_precision, M16: the value block's s_v = eta_v^2 at every lag)
        split = dict(vv=torch.zeros_like(v_inf) if config.flat_precision else v_inf, ev=eta.transpose(1, 2),
                     mua=p["mu_a"].detach().to(f32))
        v_inf = p["v_f_a"].to(f32)
        eta = p["eta_sq_a"].to(f32).expand(B, N, H) if eta_a is None else eta_a.to(f32)
        s_inf = p["v_inf_a"].to(f32) + eta
    K_sq = K.to(f32).pow(2).sum(dim=(-1, -2))                                        # [B, N, H]
    b = beta * (K_sq / (config.head_dim * s_inf) + torch.log(s_inf))
    if not config.background:   # M15, flat test s_a = eta_a^2: b_j = beta log eta_a^2 cancels the kernel's -beta log s
        b = beta * torch.log(eta)
    z = (zeta.to(f32) if zeta is not None else torch.zeros_like(mu)).expand(B, N, H)
    win = config.windows(mu.detach()) if config.window else None          # W_h, time units
    o1, lse1, lse2 = _rel_call(q, k, v, t.to(torch.float32), mu, v_inf, eta.transpose(1, 2), beta,
                               beta / config.head_dim, b.transpose(1, 2), z.transpose(1, 2), causal,
                               config.weight == "relevance", win, **split,
                               beta_row=tau.to(f32).transpose(1, 2) if rowb else None,
                               persist=config.split_dynamics and config.address_decay == "none")
    o1 = o1.to(f32).transpose(1, 2).reshape(B, N, H, D, 2)
    lse1, lse2 = lse1.transpose(1, 2), lse2.transpose(1, 2)                          # [B, N, H]
    rot = (cos, sin) if config.rotate_values else (None, None)
    return combine(o1, lse1, lse2, null_logit(p).to(f32), V.to(f32), *rot)

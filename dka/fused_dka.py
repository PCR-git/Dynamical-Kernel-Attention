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


@triton.jit
def _moebius_combine(a1, b1, c1, a2, b2, c2):
    """The composite of an earlier map (a1, b1, c1) and a later one (a2, b2, c2): M2 M1, renormalized to d = 1."""
    inv = libdevice.fast_dividef(1.0, c2 * b1 + 1.0)
    return (a2 * a1 + b2 * c1) * inv, (a2 * b1 + b2) * inv, (c2 * a1 + c1) * inv


@triton.jit
def _fwd_tile(acc, sig, ck_ptr, q, q_sq, t_q, offs_m, start_n, K, V, KSQ, T, k_base, v_base, kn_base, t_base,
              skn, svn, N, mu, v_inf, log_eta, kappa,
              D2: tl.constexpr, DV: tl.constexpr, BLOCK_N: tl.constexpr, MASK: tl.constexpr, IEEE: tl.constexpr,
              CKPT: tl.constexpr, ABLATE: tl.constexpr = 0):
    """One key tile: the variances by a scan along the keys, then the update of sig and acc. MASK: the diagonal tiles
    (keys after a row's own, and beyond N)."""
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
    else:
        k = tl.load(K + k_base + offs_n[:, None] * skn + offs_d[None, :])
        v = tl.load(V + v_base + offs_n[:, None] * svn + offs_v[None, :])
        k_sq = tl.load(KSQ + kn_base + offs_n)
        t_k = tl.load(T + t_base + offs_n)
        t_km1 = tl.load(T + t_base + tl.maximum(offs_n - 1, 0))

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
    r2 = tl.maximum(k_sq[None, :] + e * e * q_sq[:, None] - 2.0 * e * s, 0.0)
    log2_r = tl.minimum(log_eta * LOG2E + (kappa * LOG2E) * r2, LOG_R_MAX * LOG2E)
    if MASK:
        valid = col_ok[None, :] & (offs_n[None, :] <= offs_m[:, None])
        log2_r = tl.where(valid, log2_r, LOG_R_MAX * LOG2E)                     # never read: rejected keys
    inv_r = tl.exp2(-log2_r)                                                    # 1 / R (one exp per pair)

    # the tile's posterior variances: prefix composites of the key maps, applied to the entering variance
    rho = libdevice.fast_dividef(inv_r, v1[None, :] * inv_r + 1.0)             # 1 / (v1 + R)
    one_m = 1.0 - v1[None, :] * rho
    a = mb[None, :] * one_m
    b = v1[None, :] * one_m
    c = mb[None, :] * rho
    if ABLATE == 0:               # (ABLATE, benchmarking only: 1 skips this scan, 2 also the cumulative sum)
        a, b, c = tl.associative_scan((a, b, c), 1, _moebius_combine)
    sigma = libdevice.fast_dividef(a * sig[:, None] + b, c * sig[:, None] + 1.0)

    # gains, and the weights of the values: K_c times e^{D_e - D_c}, D the in-tile cumulative sums of
    # ell = log(1 - K) - mu dt, here in base 2 (lg2 and ex2 are single instructions); 1 - K >= eta^2 /
    # (v_inf + eta^2), so the log loses nothing
    kg = sigma * inv_r
    ell = tl.log2(1.0 - kg) - mu2 * dt[None, :]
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
        last = tl.minimum(offs_m, tl.minimum(start_n + BLOCK_N, N) - 1)        # the row's last key in the tile
        at_e = offs_n[None, :] == last[:, None]
        active = offs_m >= start_n
        sig = tl.where(active, tl.sum(tl.where(at_e, sigma, 0.0), 1), sig)
    else:
        sig = tl.sum(tl.where(offs_n[None, :] == start_n + BLOCK_N - 1, sigma, 0.0), 1)
    if IEEE:
        acc = scale[:, None] * acc + tl.dot(w, v, input_precision="ieee")
    else:
        acc = scale[:, None] * acc + tl.dot(w.to(v.dtype), v)
    return acc, sig


@triton.jit
def _dka_fwd_kernel(Q, K, V, T, QSQ, KSQ, MU, VINF, LOGETA, KAPPA, ACC, LOGSIG, CK,
                    sqb, sqh, sqn, skb, skh, skn, svb, svh, svn, sab, sah, san, stb, H, N, NT,
                    D2: tl.constexpr, DV: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                    IEEE: tl.constexpr, CKPT: tl.constexpr, ABLATE: tl.constexpr = 0):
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
    mu = tl.load(MU + h)
    v_inf = tl.load(VINF + h)
    log_eta = tl.load(LOGETA + h)
    kappa = tl.load(KAPPA + h)
    k_base, v_base, kn_base, t_base = b * skb + h * skh, b * svb + h * svh, bh * N, b * stb
    ck_row = CK + (bh * N + tl.minimum(offs_m, N - 1)) * NT                   # [BLOCK_M] row bases (if CKPT)

    sig = tl.zeros([BLOCK_M], dtype=tl.float32) + v_inf
    acc = tl.zeros([BLOCK_M, DV], dtype=tl.float32)
    diag = pid_m * BLOCK_M                       # key tiles before the diagonal: every pair visible, no masks
    for start_n in range(0, diag, BLOCK_N):
        acc, sig = _fwd_tile(acc, sig, ck_row + start_n // BLOCK_N, q, q_sq, t_q, offs_m, start_n, K, V, KSQ, T,
                             k_base, v_base, kn_base, t_base, skn, svn, N, mu, v_inf, log_eta, kappa,
                             D2, DV, BLOCK_N, False, IEEE, CKPT, ABLATE)
    for start_n in range(diag, tl.minimum(diag + BLOCK_M, N), BLOCK_N):
        acc, sig = _fwd_tile(acc, sig, ck_row + start_n // BLOCK_N, q, q_sq, t_q, offs_m, start_n, K, V, KSQ, T,
                             k_base, v_base, kn_base, t_base, skn, svn, N, mu, v_inf, log_eta, kappa,
                             D2, DV, BLOCK_N, True, IEEE, CKPT, ABLATE)

    tl.store(ACC + b * sab + h * sah + offs_m[:, None] * san + offs_v[None, :], acc, mask=row_ok[:, None])
    tl.store(LOGSIG + bh * N + offs_m, tl.log(sig), mask=row_ok)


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
                      ablate=0):
    """
    (acc, log_sig[, ckpt]) of the lean DKA forward pass (causal). q, k: [B, H, N, 2D]; v: [B, H, N, Dv] (same dtype);
    t: [B|1, N] increasing; q_sq, k_sq: [B, H, N]; mu, v_inf, log_eta_sq, kappa: [H]. acc [B, H, N, Dv] and log_sig
    [B, H, N] are float32; checkpoints=True also returns the variance entering each key tile, [B, H, N, cdiv(N, BN)].
    config: (BLOCK_M, BLOCK_N, num_warps, num_stages), else tuned per shape on first use. ablate (benchmarking only,
    wrong results): 1 skips the variance scan, 2 also the cumulative sum, to locate the kernel's cost.
    """
    B, H, N, D2 = q.shape
    DV = v.shape[-1]
    q, k, v = (x if x.stride(-1) == 1 else x.contiguous() for x in (q, k, v))
    t = t.to(torch.float32).expand(B, N).contiguous()
    q_sq, k_sq = (x.to(torch.float32).contiguous() for x in (q_sq, k_sq))
    consts = [x.to(torch.float32).contiguous() for x in (mu, v_inf, log_eta_sq, kappa)]
    acc = torch.empty(B, H, N, DV, device=q.device, dtype=torch.float32)
    log_sig = torch.empty(B, H, N, device=q.device, dtype=torch.float32)
    meta = dict(D2=D2, DV=DV, IEEE=q.dtype == torch.float32, CKPT=checkpoints, ABLATE=ablate)

    def make_args(bn):
        nt = triton.cdiv(N, bn)
        ck = (torch.empty(B, H, N, nt, device=q.device, dtype=torch.float32) if checkpoints
              else torch.empty(1, device=q.device, dtype=torch.float32))
        return (q, k, v, t, q_sq, k_sq, *consts, acc, log_sig, ck,
                q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
                v.stride(0), v.stride(1), v.stride(2), acc.stride(0), acc.stride(1), acc.stride(2), t.stride(0),
                H, N, nt)

    if config is None:
        key = (N, D2, DV, q.dtype, B * H, torch.cuda.get_device_name(q.device), checkpoints, ablate)
        config = _TUNED.get(key) or _tune(key, make_args, N, B * H, meta)
    args = make_args(config[1])
    _launch(config, args, N, B * H, meta)
    if checkpoints:
        return acc, log_sig, args[12]
    return acc, log_sig

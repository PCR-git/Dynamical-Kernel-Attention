import torch
import torch.nn.functional as F

from .config import DKAConfig
from .dkac_attention import MultiheadIsotropicDKAC
from .kernels import rotate, forcing_variance, dka_residual_norm_sq, relevance_log_weight, dot_residual
from .dka_kernels import (log_reliability, log_measurement_variance, step_noise, row_riccati_loop,
                          row_riccati_chunked, row_riccati_adjoint, row_riccati_frozen, kalman_log_weights,
                          dka_update, _diagonal, tiled_measurements, tiled_log_weights)


class MultiheadIsotropicDKA(MultiheadIsotropicDKAC):
    """
    Multi-head Isotropic Dynamical Kernel Attention, the exact estimator (Dynamical_Kernel_Attention.tex, Section
    "Exact Estimator (DKA)", Algorithm "DKA"; formerly Kalman Kernel Attention, KKA).

    The parameters, projections, residual, robust weights and proximal prior are DKA-C's (see
    MultiheadIsotropicDKAC); only the pooling differs. Each query i runs a scalar Kalman filter over the keys j <= i
    under the stationary prior, with measurement variances R_ij = eta^2 / w_ij^tau set by the robust weights
    w_ij (tempered by the learned tau_h, as DKA-C's content term), and its unrolled gains give the attention weights
    alpha_ij = K_ij prod_{j < tau <= i} (1 - K_i tau). The layer then takes the proximal step with the exact
    information S_i = J_i = 1 / Sigma_i - 1 / v_inf in place of DKA-C's composite one:

        dV_i = (Phi+_i * sum_j A_hat_ij V~_j - S_i V_i) / (gamma^-2 + S_i),
        A_hat_ij = alpha_ij E_ij / Sigma_i,   S_i = sum_j A_hat_ij E_ij,

    i.e. (m_i / Sigma_i - J_i V_i) / (gamma^-2 + J_i) with m_i the filter's mean. As in DKA-C, dV is scaled by the
    step gain alpha_h (config.step_gain) and output as the innovation (or the new estimate, config.output).

    The lean variant (config.flat_precision with robust_weight=False, the form a fused kernel computes) tests each
    residual against eta^2 at every lag with the exponential weight, log w = -tau R^2 / (nu eta^2); the forcing still
    enters through the filter's variance recursion.

    With config.anchor = "observation", the current estimate is instead the last observation of the row (noise
    gamma^2, not scored) and the output is the filter's mean, dV_i = Phi+_i * sum_j alpha_ij E_ij V~_j - V_i.

    With config.key_noise (ablation C3), each key's measurement noise eta_j^2 = eta_min^2 + softplus(u_j) is learned
    from its token and replaces the head's eta^2 in the test, in R_ij = eta_j^2 / w_ij and in the frozen variance's
    filter; the null slot keeps the head's eta^2, as in DKA-C. With kernel="triton" (lean), the fused kernel takes
    each key's log bias log(eta_j^2 / eta^2) and precision scale eta^2 / eta_j^2 (dka/fused_dka.py).

    With config.weight = "relevance" (or "rare_relevance"), the weights are the thread model's relevance against the
    background N(0, v_inf + eta_j^2) (dka.kernels.relevance_log_weight), R_ij = eta_j^2 / w_ij (Algorithm DKA). With
    config.obs_gain, each token's gain divides its query, key and value, and the query's gain multiplies the update.

    The weights are materialized ([B, N, N, H] tensors) with kernel="explicit"; kernel="triton" is the fused kernel
    of the lean variant (dka/fused_dka.py).

    The stick-breaking ladder (paper, Appendix "Stick-Breaking Ladder"; explicit kernel) removes, one at a time, what
    separates DKA from stick-breaking attention: variance="constant" (Sigma^- = eta^2, so K_ij = sigmoid(log w_ij)),
    weight="dot" (log w = zeta_h + beta_h 2 E Re<Q~_i, K~_j> / (d eta^2)), output="filter_mean" (W_o m_i, no proximal
    step), zero_rotations, zero_decay (mu = 0) and exclude_current (keys j < i). With all six, the filter mean is
    stick-breaking attention, m_i = sum_{j<i} sigmoid(l_ij) prod_{j<k<i} (1 - sigmoid(l_ik)) V_j.
    """

    def __init__(self, config: DKAConfig):
        if not isinstance(config, DKAConfig):
            raise TypeError("MultiheadIsotropicDKA needs a DKAConfig")
        super().__init__(config)
        if not config.zero_decay and not ((self.sde_params()["mu"] > 0) | self.static_mask).all():
            raise ValueError("DKA supports decaying heads only (every mu_h > 0), except static heads and the "
                             "stick-breaking ladder")

    def forward(self, Z_q, Z_k=None, Z_v=None, t_measure=None, causal=True, return_metadata=False, key_share=None):
        """Same interface and returns as MultiheadIsotropicDKAC.forward (key_share is not used). DKA is causal only."""
        if not causal:
            raise ValueError("DKA is a causal filter (causal=True)")
        c = self.config
        Z_k = Z_q if Z_k is None else Z_k
        Z_v = Z_q if Z_v is None else Z_v
        B, N, _ = Z_q.shape
        p = self.sde_params()
        mu = p["mu"]
        # static heads (mu = 0, no forcing): the filter's prior variance is arbitrary (it cancels in the update,
        # J_i = 1 / Sigma_i - 1 / v_inf = sum_j a_ij), here 1
        v_inf = torch.where(mu > 0, p["sigma_sq"] / (2 * mu).clamp_min(1e-30), torch.ones_like(mu))
        log_prior_precision = p["log_prior_precision"]                         # log gamma^-2
        if self.prior_mask is not None:     # static heads' null logit + log m_eff,i (tempering), m_eff,i = i + 1
            n = torch.arange(1, N + 1, device=Z_q.device).to(log_prior_precision.dtype)
            p["null_shift"] = (torch.log(n)[:, None] * self.prior_mask)[None]   # [1, N, H]

        if t_measure is None:
            t = torch.arange(N, device=Z_q.device, dtype=mu.dtype)[None]
        else:
            t = t_measure.to(mu.dtype)

        # --- Project and rotate into the stationary frame (Phi^-) ---
        gains = self._gains(Z_q, Z_k, Z_v)                                     # gamma_j (obs_gain), or None
        cos, sin, Q, K, V, V_rot = self._frame(p, Z_q, Z_k, Z_v, t, gains)
        mu_bar, v1 = step_noise(mu, v_inf, t)                                  # per key step [B|1, N, H]
        # each key's eta_j^2 [B, N, H] (key_noise, or the tied eta^2 / gamma_j^2), or None; with split_dynamics the
        # value block's (R = eta_v,j^2 / w, the filter) and the address block's eta_a,j^2 (the test)
        eta_k, eta_a_k = self._token_noise(p, Z_k, Z_v, K, gains)
        zeta = self._relevance_prior(Z_q)                                      # [H] or [B, N, H], or None

        if c.kernel == "triton":            # the fused kernel (lean, proximal): no per-pair weights
            if return_metadata:
                raise ValueError("return_metadata needs kernel='explicit'")
            tau = None if self.log_tau is None else torch.exp(self.log_tau)
            if c.variance == "constant":                                     # the stick-breaking ladder's rungs
                if c.weight != "dot" or c.output != "filter_mean" or eta_k is not None or c.window:
                    raise ValueError("kernel='triton' with variance='constant' is the stick-breaking kernel: weight "
                                     "'dot', output 'filter_mean', no key noise or window")
                from .fused_dka import triton_sb_update
                dV, S = triton_sb_update(p, t, Q, K, V, V_rot, cos, sin, c, tau, zeta)
            elif c.weight in ("relevance", "rare_relevance") and self.static_mask.any():
                dV, S = self._static_split_update(p, t, Q, K, V, V_rot, cos, sin, eta_k, zeta, eta_a_k)
            elif c.weight in ("relevance", "rare_relevance"):                # lag-dependent variance, zeta per row
                from .fused_dka import triton_dka_rel_update
                dV, S = triton_dka_rel_update(p, t, Q, K, V, V_rot, cos, sin, c, tau, eta_k=eta_k, zeta=zeta,
                                              eta_a=eta_a_k)
            else:
                from .fused_dka import triton_dka_update                     # imports Triton only when used
                dV, S = triton_dka_update(p, t, Q, K, V, V_rot, cos, sin, c, tau, eta_k=eta_k)
            dV, A_hat = dV.to(V.dtype), None
        else:
            # --- Rows in blocks when query_chunk is set (evaluation): rows are independent, and the rows i0..i1-1
            # need only the keys before i1 ---
            chunk = self.query_chunk if self.query_chunk and not return_metadata and N > self.query_chunk else N
            rows = []
            for i0 in range(0, N, chunk):    # keep the per-pair weights only for the metadata (one block then)
                r = self._filter_rows(p, t, Q, K, V, V_rot, cos, sin, mu_bar, v1, i0, min(i0 + chunk, N), eta_k,
                                      zeta, eta_a_k)
                rows.append(r if return_metadata else (r[0], None, r[2]))
            dV = torch.cat([r[0] for r in rows], dim=1)
            S = torch.cat([r[2] for r in rows], dim=1)
            A_hat = rows[0][1]                                                  # all rows (one block) for metadata
        null = torch.exp(log_prior_precision).expand(B, N, -1)                 # gamma^-2 [B, N, H]
        denom = null + S if c.anchor == "proximal" else None

        if self.step_gain is not None:
            dV = dV * self.step_gain[:, None, None].to(dV.dtype)                # dV [B, N, H, D, 2]
        if self.step_proj is not None:                                          # alpha_i per query [B, N, H]
            dV = dV * F.softplus(self.step_proj(Z_q)).to(dV.dtype)[..., None, None]
        X = dV + V if c.output in ("estimate", "filter_mean") else dV           # new estimate, or innovation
        if gains is not None:                                                   # times the query's gain gamma_i
            X = X * gains[3].to(X.dtype)[..., None, None]
        out = self.W_o(X.permute(0, 1, 4, 2, 3).reshape(B, N, -1))

        info = self._param_summary(p)
        if denom is not None:
            info["step_mean"] = (S / denom).detach().mean(dim=(0, 1))
        if return_metadata:
            if denom is None:      # observation variant: the weights are the filter's, the step is not defined
                info.update({"attn_mat": A_hat, "log_evidence": torch.log(S), "dV": dV})
            else:
                info.update(self._metadata(p, A_hat, null, S, S, torch.zeros_like(S), denom, dV))
        return out, info

    def _static_split_update(self, p, t, Q, K, V, V_rot, cos, sin, eta_k, zeta, eta_a):
        """
        The fused update with static heads: the decaying heads through DKA's kernel, the static heads (mu = 0, no
        forcing, E = 1) through DKA-C's (dka/fused_rel.py), whose pooling is then DKA's exact recursion (every key
        measures the same state: a_ij = w_ij / eta_v,j^2, S_i = sum_j a_ij, the same update) and which takes the
        static heads' sharpened beta per row. Returns (dV [B, N, H, D, 2], S [B, N, H]) as triton_dka_rel_update.
        """
        from .flex import null_logit as null_logit_of
        from .fused_dka import triton_dka_rel_update
        from .fused_rel import rel_triton_update
        H = self.static_mask.shape[0]
        idx_s = self.static_mask.nonzero().squeeze(1)
        idx_d = (~self.static_mask).nonzero().squeeze(1)

        def heads(x, idx, dim):
            return None if x is None else x.index_select(dim, idx)

        def params(idx):
            out = {}
            for k_, x in p.items():
                if k_ == "null_shift" and x is not None:
                    out[k_] = x.index_select(-1, idx)
                elif torch.is_tensor(x) and x.dim() >= 1 and x.shape[0] == H:
                    out[k_] = x.index_select(0, idx)
                else:
                    out[k_] = x
            return out

        def per_head(x, idx):                   # [H] or [B|1, N, H]
            return None if x is None else x.index_select(x.dim() - 1, idx)

        tau = self._tau(p, t, 0, t.shape[1])    # [H], or [B|1, N, H] with the static heads sharpened
        parts = []
        for idx, static in ((idx_d, False), (idx_s, True)):
            if idx.numel() == 0:
                continue
            args = (params(idx), t, heads(Q, idx, 2), heads(K, idx, 2), heads(V, idx, 2), heads(V_rot, idx, 2),
                    heads(cos, idx, 2), heads(sin, idx, 2), self.config)
            kw = dict(eta_k=heads(eta_k, idx, 2), zeta=per_head(zeta, idx), eta_a=heads(eta_a, idx, 2))
            if static:
                dV_s, step = rel_triton_update(*args, per_head(tau, idx), **kw)
                null = torch.exp(per_head(null_logit_of(p), idx).to(step.dtype))
                parts.append((dV_s, step * null / (1 - step).clamp_min(1e-12)))   # S = step gamma^-2 / (1 - step)
            else:
                tau_d = None if self.log_tau is None else torch.exp(self.log_tau).index_select(0, idx)
                parts.append(triton_dka_rel_update(*args, tau_d, **kw))
        order = torch.cat([idx_d, idx_s]).argsort()
        dV = torch.cat([q[0] for q in parts], dim=2).index_select(2, order)
        S = torch.cat([q[1] for q in parts], dim=2).index_select(2, order)
        return dV, S

    def _filter_rows(self, p, t, Q, K, V, V_rot, cos, sin, mu_bar, v1, i0, i1, eta_k=None, zeta=None, eta_a=None):
        """
        Rows (queries) i0..i1-1 over the keys 0..i1-1: reliabilities, each row's Kalman filter, its weights and
        the update. Returns (dV [B, n, H, D, 2], A_hat [B, n, i1, H] (the observation variant: alpha E), S [B, n, H]:
        the exact information J_i, logged as the evidence).
        eta_k [B, N, H]: each key's measurement noise eta_j^2 (config.key_noise, ablation C3; obs_gain='tied'), in the
        test, in R_ij = eta_j^2 / w_ij and in the frozen variance's unit-reliability filter; None: the head's eta^2.
        zeta: the relevance's prior log-odds, [H] or per query [B, N, H] (weight 'relevance', 'rare_relevance').
        eta_a [B, N, H]: split_dynamics, each key's address noise eta_a,j^2 (None: the head's eta_a^2).
        """
        c = self.config
        mu, eta_sq, log_prior_precision = p["mu"], p["eta_sq"], p["log_prior_precision"]
        if p.get("null_shift") is not None:     # the static heads' tempering: + log m_eff,i on the null logit
            log_prior_precision = log_prior_precision + p["null_shift"][:, i0:i1]
        if eta_k is not None:
            eta_sq = eta_k[:, None, :i1]                                        # [B, 1, i1, H]
        v_inf = torch.where(mu > 0, p["sigma_sq"] / (2 * mu).clamp_min(1e-30), torch.ones_like(mu))   # (as forward)
        n = i1 - i0
        lags = (t[:, i0:i1, None] - t[:, None, :i1]).abs()[..., None]          # [B|1, n, i1, 1]
        E = torch.exp(-mu * lags)
        if c.flat_precision:            # the residual tested against eta^2 at every lag (the forcing stays in the filter)
            Sigma_n = eta_sq.expand(E.shape) if eta_k is None else eta_sq      # (per key: broadcast in the test)
        else:
            Sigma_n = forcing_variance(mu, p["sigma_sq"], lags) + eta_sq         # s_ij = v_inf (1 - E^2) + eta^2
        if c.anchor == "observation":                                         # the anchor's noise, carried back
            Sigma_n = Sigma_n + E * E * torch.exp(-log_prior_precision)

        # --- Reliabilities and measurement variances ---
        tau = self._tau(p, t, i0, i1)           # [H], or [B|1, n, H] with the static heads sharpened
        if tau is not None and tau.dim() == 3:
            tau = tau[:, :, None, :]                                            # [B|1, n, 1, H]
        if c.split_dynamics:            # the address residual ||K~_j - E_a Q~_i||^2, its test and background
            E_a, s_a, s_inf_a = self._address_terms(p, lags, None if eta_a is None else eta_a[:, None, :i1])
            R_sq = dka_residual_norm_sq(Q[:, i0:i1], K[:, :i1], E_a, E_a * E_a)
        elif c.weight != "dot":
            R_sq = dka_residual_norm_sq(Q[:, i0:i1], K[:, :i1], E, E * E)      # ||K~_j - E Q~_i||^2
        if c.weight == "dot":           # the ladder's logit: zeta_h + beta_h 2 E Re<Q~_i, K~_j> / (d eta^2)
            if c.split_dynamics:        # (the address block's E_a and eta_a^2)
                x = -dot_residual(Q[:, i0:i1], K[:, :i1], E_a) / (c.head_dim * s_a)
            else:
                x = -dot_residual(Q[:, i0:i1], K[:, :i1], E) / (c.head_dim * eta_sq)
            zeta_r = zeta if zeta.dim() == 1 else zeta[:, i0:i1, None, :].to(x.dtype)
            log_w = zeta_r + (x if tau is None else tau * x)
        elif c.weight == "robust":
            log_w = log_reliability(R_sq, Sigma_n, p["nu"], c.head_dim, tau, c.robust_weight)
        else:                           # the relevance (Algorithm DKA): against the background N(0, v_inf + eta_j^2)
            K_sq = K[:, :i1].pow(2).sum(dim=(-1, -2))[:, None]                 # [B, 1, i1, H]
            zeta_r = zeta if zeta.dim() == 1 else zeta[:, i0:i1, None, :].to(Sigma_n.dtype)
            # split_dynamics: the address block's test and background; the filter keeps the value block's
            s_test, s_inf = (s_a, s_inf_a) if c.split_dynamics else (Sigma_n, v_inf + eta_sq)
            log_w = relevance_log_weight(R_sq, K_sq, s_test, s_inf, c.head_dim, zeta_r, tau,
                                         p["nu"] if c.robust_weight else None, rare=c.weight == "rare_relevance",
                                         background=c.background)
        if c.exclude_current:           # the query's own key is not scored: K_ii = 0
            own = torch.arange(i1, device=Q.device)[None, :] == torch.arange(i0, i1, device=Q.device)[:, None]
            log_w = log_w.masked_fill(own[None, :, :, None], float("-inf"))
        if c.window:                    # keys older than W_h = window_horizons / mu_h: not observed (as the kernel)
            log_w = log_w.masked_fill(lags > c.windows(mu), float("-inf"))
        log_R = log_measurement_variance(log_w, eta_sq)
        if c.anchor == "observation":                                         # own token: noise gamma^2, unscored
            own = torch.arange(i1, device=Q.device)[None, :] == torch.arange(i0, i1, device=Q.device)[:, None]
            log_R = torch.where(own[None, :, :, None], -log_prior_precision, log_R)

        if c.tile:                      # tiled DKA: pool the tiles before the row's last two (Eq. block_update)
            pos = torch.arange(i1, device=Q.device)
            e = ((pos // c.tile + 1) * c.tile - 1).clamp(max=i1 - 1)              # each key's tile's last key
            lag_e = (t[:, e] - t[:, :i1])[..., None]                             # [B|1, i1, 1]
            drift = forcing_variance(mu, p["sigma_sq"], lag_e)[:, None]           # v_inf (1 - E_ej^2) [B|1, 1, i1, H]
            if c.tile_pool == "exact":  # the key's noise plus the drift to t_e: a_ij = 1 / (R_ij + v_inf (1 - E_ej^2))
                log_a = -torch.log(torch.exp(log_R) + drift)     # (drift 0 at the tile's end: no log 0; R <= e^60)
            else:                       # DKA-C's tempered likelihood: a_ij = w_ij / s_ej, w_ij = eta_j^2 / R_ij
                eta_e = eta_sq[:, 0] if eta_sq.dim() == 4 else eta_sq             # [B, i1, H] or [H]
                s_e = eta_e if c.flat_precision else forcing_variance(mu, p["sigma_sq"], lag_e) + eta_e
                log_s = torch.log(s_e)
                log_a = torch.log(eta_sq) - log_R - (log_s if log_s.dim() == 1 else log_s[:, None])
            log_R, log_share, pooled = tiled_measurements(log_R, log_a, -mu * lag_e, c.tile, i0)

        # --- Row recursion and Kalman weights ---
        mb, vv = mu_bar[:, :i1], v1[:, :i1]
        if c.variance == "constant":    # Sigma^- = eta^2 before every key: K = w / (1 + w), no recursion
            log_K, log_1mK = F.logsigmoid(log_w), F.logsigmoid(-log_w)
            log_Sigma = torch.log(p["eta_sq"]) + _diagonal(log_1mK, i0)
        elif c.variance == "adjoint" and n == t.shape[1]:          # all rows: the hand-written backward
            log_K, log_1mK, log_Sigma = row_riccati_adjoint(log_R, mb, vv, v_inf, chunk=c.chunk)
        elif c.variance in ("chunked", "adjoint"):               # (a block of rows: the same forward values)
            log_K, log_1mK, log_Sigma = row_riccati_chunked(log_R, mb, vv, v_inf, chunk=c.chunk, i0=i0)
        elif c.variance == "loop":
            log_K, log_1mK, log_Sigma = row_riccati_loop(log_R, mb, vv, v_inf, i0=i0)
        else:
            eta_f = p["eta_sq"] if eta_k is None else eta_k[:, :i1]               # [H] or [B, i1, H]
            log_K, log_1mK, log_Sigma = row_riccati_frozen(log_R, mb, vv, v_inf, eta_f, i0=i0)
        log_alpha = kalman_log_weights(log_K, log_1mK, i0=i0)
        if c.tile:
            log_alpha = tiled_log_weights(log_alpha, log_share, pooled, c.tile)

        # --- Update (the counter-rotation Phi+ only when the values were rotated in) ---
        cos_i, sin_i = (cos[:, i0:i1], sin[:, i0:i1]) if c.rotate_values else (None, None)
        if c.output == "filter_mean":   # m_i = Phi+_i sum_j alpha_ij E_ij V~_j, returned as dV = m_i - V_i
            A_hat = torch.exp(log_alpha) * E
            M = torch.einsum("bijh,bjhdc->bihdc", A_hat, V_rot[:, :i1])
            M = M if cos_i is None else rotate(M, cos_i, sin_i)
            return M - V[:, i0:i1], A_hat, (A_hat * E).sum(dim=2)
        if c.anchor == "proximal":
            return dka_update(log_alpha, log_Sigma, E, V[:, i0:i1], V_rot[:, :i1], cos_i, sin_i, log_prior_precision)
        A_hat = torch.exp(log_alpha) * E
        M = torch.einsum("bijh,bjhdc->bihdc", A_hat, V_rot[:, :i1])
        dV = (M if cos_i is None else rotate(M, cos_i, sin_i)) - V[:, i0:i1]
        return dV, A_hat, torch.exp(-log_Sigma) - 1 / v_inf                    # the row's information, for logging

import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from dka.flex import biased_attention
from dka.init import init_spectrally_coupled_rope
from ..config import AttentionConfig
from .pos_encoding import RoPE, SCRoPE, XPos, get_alibi_slopes


def softmax_plus_one(scores, null_logit=0.0):
    """exp(s_j) / (exp(b) + sum_k exp(s_k)) over the last dim: softmax with an extra null logit b (default 0)."""
    b = null_logit.to(scores.dtype) if torch.is_tensor(null_logit) else scores.new_tensor(null_logit)
    m = torch.maximum(scores.amax(dim=-1, keepdim=True), b)
    e = torch.exp(scores - m)
    return e / (e.sum(dim=-1, keepdim=True) + torch.exp(b - m))


SB_REPO = os.environ.get("STICKBREAKING_REPO", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))), "ext", "stickbreaking-attention"))


def official_stick_breaking():
    """sb_attn of the official stick-breaking kernels (github.com/shawntan/stickbreaking-attention, imported from its
    clone at SB_REPO, not installed): (q, k, v [B, H, L, D], inv_temp, attend_current) -> (out, remainder [B, H, L])."""
    if SB_REPO not in sys.path:
        sys.path.insert(0, SB_REPO)
    from stickbreaking_attention.sb_attn import sb_attn
    return sb_attn


def stick_breaking(scores, i0=0, current=False):
    """
    Stick-breaking attention weights (Tan et al., 2025) of queries i = i0 .. i0 + nq - 1 over keys j (last two dims):

        A_ij = sigmoid(s_ij) prod_{j < k < i} (1 - sigmoid(s_ik)),   j < i   (as published),

    in log space; unnormalized (the weight left over goes nowhere; the first query has no keys). current=True
    includes the query's own key (j, k <= i), as DKA's filter does. It is DKA's unrolled Kalman weights with no
    transport, a frozen variance and a dot product in place of the log-weight (Dynamical_Kernel_Attention.tex,
    "Limits of the exact estimator"). scores [..., nq, L] must be finite everywhere: the causal mask is applied here.
    """
    nq, L = scores.shape[-2:]
    C = torch.cumsum(F.logsigmoid(-scores), dim=-1)                          # sum_{k <= j} log(1 - sigmoid(s_ik))
    rows = torch.arange(nq, device=scores.device)
    last = rows + i0 - (0 if current else 1)                                 # each query's newest key
    C_last = C[..., rows, last.clamp(min=0)][..., None]                      # the sum up to that key
    log_A = F.logsigmoid(scores) + C_last - C
    future = torch.arange(L, device=scores.device)[None, :] > last[:, None]
    return torch.exp(log_A.masked_fill(future, float("-inf")))


# scaled_dot_product_attention's backends in order of preference. PyTorch's own choice falls back to the
# memory-efficient kernel where flash attention is not built (e.g. compute capability 12.0, RTX 50xx), although
# cuDNN's is 2-3x faster there; math is the reference (CPU, float64)
_SDPA_PRIORITY = [SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                  SDPBackend.MATH]


class MultiHeadAttentionLayer(nn.Module):
    """Baseline multi-head dot-product attention (presets B1-B11); see AttentionConfig for the options."""

    def __init__(self, config: AttentionConfig):
        super().__init__()
        self.config = c = config
        self.query_chunk = None       # evaluation memory: process the queries in blocks of this size (None = all)
        self.num_heads = c.n_heads
        self.head_dim = c.width // c.n_heads

        # Projections for Q, K, V, and final output
        self.query_projection = nn.Linear(c.d_model, c.width)
        self.key_projection = nn.Linear(c.d_model, c.width)
        self.value_projection = nn.Linear(c.d_model, c.width)
        self.output_projection = nn.Linear(c.width, c.d_model)

        if c.rope == "rope":
            self.rope = RoPE(self.head_dim, base=c.rope_base, yarn_original_length=c.yarn_original_length,
                             keep_fraction=c.rope_fraction)
        elif c.rope == "sc_rope":
            self.rope = SCRoPE(self.head_dim, n_heads=c.n_heads, base=c.rope_base,
                               yarn_original_length=c.yarn_original_length)
        elif c.rope == "xpos":
            self.rope = XPos(self.head_dim)
        else:
            self.rope = None

        # Static heads, without rotation or distance bias; length tempering in them. With ALiBi, the heads of smallest
        # slope (not monotone in the head index unless n_heads is a power of 2: 12 heads end on 2^-3.5); else the last
        static = torch.arange(c.n_heads) >= c.n_heads - c.static_heads
        if c.alibi and c.static_heads:
            static = torch.zeros(c.n_heads, dtype=torch.bool)
            static[get_alibi_slopes(c.n_heads).flatten().argsort()[:c.static_heads]] = True
        self.register_buffer("static_mask", static if c.static_heads else None, persistent=False)
        self.temper_slope = (nn.Parameter(torch.full((c.n_heads,), math.log(math.expm1(0.01))))
                             if c.length_temper else None)

        if c.alibi:
            slopes = get_alibi_slopes(c.n_heads)                                  # [1, H, 1, 1]
            if c.alibi_coupled:                       # ascending: the smallest slope to SC-RoPE's lowest frequencies
                slopes = slopes.flatten().sort().values.view(1, -1, 1, 1)
            self.register_buffer("alibi_slopes", slopes * (~static).to(slopes.dtype).view(1, -1, 1, 1))

        if c.decay_damping is not None:
            _, mu = init_spectrally_coupled_rope(c.n_heads, self.head_dim // 2, b=c.decay_damping, base=c.rope_base)
            self.register_buffer("mu", mu)

        if c.bias_damping is not None:
            _, mu = init_spectrally_coupled_rope(c.n_heads, self.head_dim // 2, b=c.bias_damping, base=c.rope_base)
            self.register_buffer("bias_slopes", (2 * c.bias_slope_scale * mu).view(1, -1, 1, 1))  # log h = -2 mu dt

        if c.kerple_log:
            self.kerple_p = nn.Parameter(2 * torch.rand(c.n_heads))
            self.kerple_a = nn.Parameter(torch.rand(c.n_heads))

        if c.learned_null:
            self.null_logit = nn.Parameter(torch.zeros(1, c.n_heads, 1, 1))   # b_h: the null slot holds V_i

        # Token-dependent scalars per head (zero weights): gate alpha_i (from 1), null weight n_i (from 1), key bias
        # (from 0)
        self.gate_proj = self._scalar_proj(math.log(math.e - 1)) if c.gate else None
        self.null_proj = self._scalar_proj(math.log(math.expm1(1 - 1e-3))) if c.query_null else None
        self.key_bias_proj = self._scalar_proj(0.0) if c.key_bias else None

        if c.sb_remainder:           # r_h: the remainder bias of stick-breaking attention
            self.remainder_bias = nn.Parameter(torch.zeros(1, c.n_heads, 1, self.head_dim))
        if c.output == "update":     # gamma_h^-2 = softplus(g_h), from 1: the null slot of the stick-breaking update
            self.null_weight = nn.Parameter(torch.full((1, c.n_heads, 1, 1), math.log(math.e - 1)))
        self.group_norm = nn.GroupNorm(c.n_heads, c.width) if c.sb_group_norm else None

        if c.qk_norm:                # g_h of the score g_h cos(q, k)
            self.log_qk_gain = nn.Parameter(torch.full((1, c.n_heads, 1, 1), 0.5 * math.log(self.head_dim)))

    def _scalar_proj(self, bias):
        """A per-head scalar from the token: x -> w_h . x + b_h [B, L, H], zero weights and bias `bias`."""
        proj = nn.Linear(self.config.d_model, self.config.n_heads)
        nn.init.zeros_(proj.weight)
        nn.init.constant_(proj.bias, bias)
        return proj

    def forward(self, x, t_measure=None, causal=True, return_metadata=False):
        """
        Self-attention over regular positions. x: [B, L, d_model].
        Returns (out [B, L, d_model], {"attn_mat": attention weights [B, H, L, L]}).
        return_metadata is accepted for interface compatibility with the RFA layer (the weights are always returned).
        t_measure [B, L] (irregular series; tokens in time order): RoPE's angles and ALiBi's distances use the
        measurement times in place of the positions 0..L-1 (plain RoPE and ALiBi, the explicit kernel); causality
        stays by token order.
        """
        c = self.config
        if t_measure is not None and (c.rope not in (None, "rope") or c.kernel == "fused" or self.static_mask is not None
                                      or c.yarn_original_length is not None or c.bias_damping is not None
                                      or c.kerple_log or c.decay_damping is not None):
            raise ValueError("t_measure is supported with plain RoPE / ALiBi and the explicit kernel only")
        self._t = t_measure
        B, L, _ = x.shape
        Q = self.query_projection(x).view(B, L, self.num_heads, self.head_dim)
        K = self.key_projection(x).view(B, L, self.num_heads, self.head_dim)
        V = self.value_projection(x).view(B, L, self.num_heads, self.head_dim)

        if c.rope == "xpos":
            Q, K = self.rope(Q), self.rope(K, key=True)
        elif self.rope is not None and t_measure is not None:
            Q, K = self.rope(Q, t_measure), self.rope(K, t_measure)
        elif self.rope is not None:
            if self.static_mask is not None:         # the static heads keep their unrotated Q and K
                keep = self.static_mask.view(1, 1, -1, 1)
                Q, K = torch.where(keep, Q, self.rope(Q)), torch.where(keep, K, self.rope(K))
            else:
                Q, K = self.rope(Q), self.rope(K)

        # [B, H, L, D_head]
        Q, K, V = Q.transpose(1, 2), K.transpose(1, 2), V.transpose(1, 2)
        if c.qk_norm:                # rotations preserve the norm; sqrt(head_dim) cancels the score's 1 / sqrt(d)
            g = torch.exp(self.log_qk_gain) * math.sqrt(self.head_dim)
            Q = g * Q / Q.pow(2).sum(-1, keepdim=True).add(1e-6).sqrt()
            K = K / K.pow(2).sum(-1, keepdim=True).add(1e-6).sqrt()
        if self.temper_slope is not None:            # static heads' scores times tau(i) = 1 + s_h log(i + 1)
            log_m = torch.log(torch.arange(1, L + 1, device=Q.device,
                                           dtype=torch.promote_types(Q.dtype, torch.float32)))
            s = F.softplus(self.temper_slope) * self.static_mask
            Q = Q * (1 + s[:, None] * log_m[None, :]).to(Q.dtype)[None, :, :, None]
        if c.kernel == "fused":
            context = self._fused(Q, K, V, causal).transpose(1, 2).reshape(B, L, c.width)
            return self.output_projection(context), {"attn_mat": None}
        token = lambda proj: proj(x).transpose(1, 2)[..., None]                    # [B, H, L, 1]
        log_null = (torch.log(1e-3 + F.softplus(token(self.null_proj))).to(Q.dtype)
                    if self.null_proj is not None else None)
        key_bias = ((F.softplus(token(self.key_bias_proj)) - math.log(2)).transpose(-2, -1).to(Q.dtype)
                    if self.key_bias_proj is not None else None)                  # [B, H, 1, L]
        chunk = self.query_chunk if self.query_chunk and L > self.query_chunk else L
        rows = [self._rows(Q, K, V, i0, min(i0 + chunk, L), causal, log_null, key_bias)
                for i0 in range(0, L, chunk)]
        context = torch.cat([r[0] for r in rows], dim=2)                          # [B, H, L, D_head]
        if self.gate_proj is not None:                                            # alpha_i per query and head
            context = context * F.softplus(token(self.gate_proj)).to(context.dtype)
        context = context.transpose(1, 2).reshape(B, L, c.width)
        if self.group_norm is not None:                                           # each head's output normalized
            context = self.group_norm(context.reshape(B * L, c.width)).view(B, L, c.width)
        attn_weights = rows[0][1] if len(rows) == 1 else None   # the full matrix only without chunking
        return self.output_projection(context), {"attn_mat": attn_weights}

    def _fused(self, Q, K, V, causal):
        """kernel='fused': the same attention without materializing the weights (Q, K, V: [B, H, L, D_head])."""
        c = self.config
        if c.stick_breaking:                         # the official Triton kernel (Tan et al., 2025)
            sb_attn = official_stick_breaking()
            context, rem = sb_attn(Q.contiguous(), K.contiguous(), V.contiguous(),
                                   inv_temp=1 / math.sqrt(self.head_dim), attend_current=c.sb_current)
            if c.sb_remainder:                       # + (1 - sum_j A_ij) r_h
                context = context + rem[..., None].to(context.dtype) * self.remainder_bias.to(context.dtype)
            return context
        L = K.shape[2]
        scale = 1 / math.sqrt(self.head_dim)
        if c.yarn_original_length is not None and c.rope in ("rope", "sc_rope"):
            scale = scale * self.rope.yarn_logit_scale(L)
        slopes = None
        if c.alibi:
            slopes = self.alibi_slopes.view(-1)
        if c.bias_damping is not None:
            slopes = self.bias_slopes.view(-1) if slopes is None else slopes + self.bias_slopes.view(-1)
        null = 0.0 if c.softmax_plus_one else (self.null_logit.view(1, -1, 1) if c.learned_null else None)
        if slopes is None and null is None:
            with sdpa_kernel(_SDPA_PRIORITY, set_priority=True):
                context = F.scaled_dot_product_attention(Q, K, V, is_causal=causal, scale=scale)
            mass = 1.0
        else:
            dtype = V.dtype
            f32 = torch.promote_types(dtype, torch.float32)       # the bias and null slot in at least float32
            q, k, v = (X.to(dtype).contiguous() for X in (Q, K, V))
            zero = torch.zeros(self.num_heads, device=Q.device)
            context, lse = biased_attention(q, k, v, (zero if slopes is None else slopes).to(f32).contiguous(),
                                            scale, causal)
            mass = 1.0
            if null is not None:                     # weight on the keys: Z / (Z + e^b), Z = e^lse
                mass = torch.sigmoid(lse.to(f32) - null)[..., None]
                context = (context.to(f32) * mass).to(dtype)
        if c.output == "innovation":                 # sum_j w_j (V_j - V_i)
            context = context - mass * V
        return context

    def _rows(self, Q, K, V, i0, i1, causal, log_null=None, key_bias=None):
        """Attention of queries i0..i1-1 over all keys (Q, K, V: [B, H, L, D_head]): (context rows, weights).
        log_null [B, H, L, 1]: each query's null logit (query_null); key_bias [B, H, 1, L]: each key's bias."""
        c = self.config
        L = K.shape[2]
        scores = torch.matmul(Q[:, :, i0:i1], K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if c.yarn_original_length is not None and c.rope in ("rope", "sc_rope"):
            scores = scores * self.rope.yarn_logit_scale(L)

        pos = torch.arange(L, device=Q.device)
        dist = (pos[i0:i1, None] - pos[None, :]).abs()  # [nq, L]
        if getattr(self, "_t", None) is not None:       # measurement times: [B, 1, nq, L]
            t = self._t.to(scores.dtype)
            dist = (t[:, i0:i1, None] - t[:, None, :]).abs()[:, None]
        if c.alibi:
            scores = scores - self.alibi_slopes * dist
        if c.bias_damping is not None:
            scores = scores - self.bias_slopes * dist
        if c.kerple_log:
            p = self.kerple_p.clamp(min=0.01).view(1, -1, 1, 1)
            a = self.kerple_a.clamp(min=0.01).view(1, -1, 1, 1)
            scores = scores - p * torch.log1p(a * dist)
        if key_bias is not None:
            scores = scores + key_bias
        if c.stick_breaking:                         # causal by construction (the mask is applied inside)
            if not causal:
                raise ValueError("stick-breaking attention is causal")
            attn_weights = stick_breaking(scores, i0, current=c.sb_current)
        else:
            if causal:
                scores = scores.masked_fill(pos[None, :] > pos[i0:i1, None], float("-inf"))
            if c.softmax_plus_one:                   # an extra null logit 0: weights sum to at most 1
                attn_weights = softmax_plus_one(scores)
            elif c.learned_null:                     # null logit b_h, whose value is V_i (enters below)
                attn_weights = softmax_plus_one(scores, self.null_logit)
            elif log_null is not None:               # null logit log n_i per query, value V_i
                attn_weights = softmax_plus_one(scores, log_null[:, :, i0:i1])
            else:
                attn_weights = F.softmax(scores, dim=-1)
        if c.decay_damping is not None:
            attn_weights = attn_weights * torch.exp(-self.mu.view(1, -1, 1, 1) * dist)
        context = torch.matmul(attn_weights, V)
        if c.output == "innovation":                 # sum_j w_j V_j + w_null V_i - V_i = sum_j w_j (V_j - V_i)
            context = context - attn_weights.sum(dim=-1, keepdim=True) * V[:, :, i0:i1]
        elif c.output == "update":                   # (sum_j A_ij V_j - A_i V_i) / (gamma^-2 + A_i)
            A = attn_weights.sum(dim=-1, keepdim=True)
            context = (context - A * V[:, :, i0:i1]) / (F.softplus(self.null_weight) + A)
        if c.sb_remainder:                           # + (1 - A_i) r_h
            context = context + (1 - attn_weights.sum(dim=-1, keepdim=True)) * self.remainder_bias
        return context, attn_weights

"""Typed configuration of the transformer backbones (the RFA, DKA and DKA-C layers are configured by dka.RFAConfig,
dka.DKAConfig and dka.DKACConfig)."""

from dataclasses import dataclass
from typing import Literal, Optional, Union

from dka import RFAConfig, DKACConfig, DKAConfig


@dataclass(frozen=True)
class AttentionConfig:
    """
    Baseline multi-head dot-product attention with optional positional mechanisms:

        rope:          None (NoPE) | "rope" | "sc_rope" | "xpos"   rotary embedding of queries and keys
        alibi:         linear distance bias on the logits
        decay_damping: exponential decay of the attention weights, mu_h = damping * omega_h,max
                       (applied after the softmax, as in RFA); None = no decay
        bias_damping:  linear distance bias -2 mu_h |i - j| on the logits (before the softmax), mu_h = damping *
                       omega_h,max: DKA-C's log h with zeta = 0, i.e. ALiBi with frequency-coupled slopes; None = none

        kerple_log:    KERPLE's logarithmic bias -p_h log(1 + a_h |i - j|) on the logits, p_h and a_h learned per head
                       (initialized uniform on [0, 2] and [0, 1], clamped at 0.01, as in the KERPLE code)
        softmax_plus_one: an extra null logit 0 in the softmax (Miller, 2023), so a head can attend to nothing
        stick_breaking: stick-breaking attention (Tan et al., 2025) instead of the softmax: key j < i takes the
                       fraction sigmoid(s_ij) of the weight left over by the newer keys j < k < i, unnormalized: DKA's
                       Kalman weights with no transport and a frozen variance
        sb_current:    stick-breaking: the query's own key included (j <= i), as DKA's filter (not as published)
        sb_remainder:  stick-breaking: the remainder bias of Tan et al., (1 - sum_j A_ij) r_h added to each head's
                       output, with a learned vector r_h per head (init 0)
        sb_group_norm: stick-breaking: group normalization of each head's output before W_o (Tan et al.)
        output:        "estimate" = W_o sum_j w_j V_j (standard) or "innovation" = W_o (sum_j w_j V_j - V_i), DKA-C's
                       output form, so the attention returns a change of the current value; "update" (stick-breaking
                       only) = W_o (sum_j A_ij V_j - A_i V_i) / (gamma_h^-2 + A_i), A_i = sum_j A_ij: DKA's update with
                       the stick-breaking weights, a null slot of learned weight gamma_h^-2 per head (init 1) in place
                       of the unassigned weight
        learned_null:  innovation only: a null slot with value V_i and a learned logit b_h per head (init 0), so
                       the output is sum_j w_j (V_j - V_i) with sum_j w_j = 1 - w_null (DKA-C's null: the current
                       estimate, against softmax_plus_one's zero)
        gate:          a step alpha_i = softplus(w_h . x_i + b_h) per query and head on the attention output before
                       W_o (after the innovation's - V_i), from 1 (zero weights)
        query_null:    innovation only: a null slot with value V_i and weight n_i = 1e-3 + softplus(w_h . x_i + b_h)
                       per query (logit log n_i), from n = 1 (logit 0, as learned_null at init)
        key_bias:      a bias softplus(w_h . x_j + b_h) - log 2 per key and head added to every logit for key j, from
                       0 (zero weights, b = 0): the content-dependent key precision of DKA-C's key_noise, for dot products
        qk_norm:       unit-normalize queries and keys after the rotation; the score is g_h cos(q, k) with a learned
                       gain per head (log-parameterized, init sqrt(head_dim)): the directional test of polar DKA-C,
                       bounded for every key
        yarn_original_length: training length; if set, RoPE / SC-RoPE apply YaRN zero-shot beyond it (inference)
        rope_base:     base of the RoPE / SC-RoPE spectrum (and of the coupled decays and bias slopes)
        bias_slope_scale: multiplies the coupled bias slopes 2 mu_h (1 = DKA-C's prediction; tests whether it is best)
        bias_decay_floor: a floor on the coupled decays mu_h behind the slopes (as DKA-C's horizon cap: 1 / (1.5 L)
                       caps every horizon at 1.5 L), or None
        alibi_coupled: ALiBi's slopes assigned to SC-RoPE's heads by frequency, the smallest slope to the head of lowest
                       frequencies (head 0), as DKA-C couples each head's decay to its spectrum; needs rope='sc_rope'
        rope_fraction: p-RoPE (Barbero et al., 2025): the fraction p of RoPE's frequencies kept, the highest; the
                       lowest (1 - p) D / 2 are unrotated (NoPE). 1 = RoPE; their best was p = 0.75
        static_heads:  n static heads, DKA-C's static heads in dot-product attention: no rotation and no distance bias
                       (NoPE). With ALiBi, its n slowest heads (smallest slopes), as DKA-C makes its slowest heads static;
                       otherwise the last n (RoPE's heads share one spectrum, so the choice is arbitrary)
        length_temper: DKA-C's length tempering in the static heads: their scores times tau(i) = 1 + s_h log(i + 1)
                       (m_eff = i + 1 keys at query i, E = 1), s_h = softplus(.) learned from 0.01. DKA-C's tau_h + s_h
                       log m_eff with tau_h = 1, since a base temperature is absorbed by the scale of W_q
        kernel:        "explicit" (the weights are materialized and returned) or "fused": without a distance bias or
                       null slot, scaled_dot_product_attention (flash / memory-efficient kernels); with them,
                       FlexAttention (the bias as a score_mod, the null slot from the log-sum-exp). Weights are not
                       returned. Not with decay_damping or kerple_log

    The baselines of the paper are B1 = rope, B2 = alibi, B3 = rope + decay, B4 = sc_rope + decay,
    B5 = sc_rope + coupled linear bias, B6 = kerple_log, B7 = xpos, B8 = NoPE, B9 = rope + softmax plus one,
    B10 = B5 + softmax plus one, B11 = stick-breaking (NoPE, as published; B11.rope with RoPE, B11.rbgn with the
    remainder bias and group norm, B11.upd with DKA's update).
    """

    d_model: int
    n_heads: int
    width: int                       # total query/key/value width across heads
    rope: Optional[Literal["rope", "sc_rope", "xpos"]] = "rope"
    alibi: bool = False
    decay_damping: Optional[float] = None
    bias_damping: Optional[float] = None
    kerple_log: bool = False
    softmax_plus_one: bool = False
    stick_breaking: bool = False
    sb_current: bool = False
    sb_remainder: bool = False
    sb_group_norm: bool = False
    yarn_original_length: Optional[int] = None
    rope_base: float = 10000.0
    bias_slope_scale: float = 1.0
    bias_decay_floor: Optional[float] = None
    rope_fraction: float = 1.0
    alibi_coupled: bool = False
    output: Literal["estimate", "innovation", "update"] = "estimate"
    learned_null: bool = False
    gate: bool = False
    step_gain: bool = False          # a learned step alpha_h per head on the attention output (from 1), any kernel
    query_null: bool = False
    key_bias: bool = False
    qk_norm: bool = False
    static_heads: int = 0
    length_temper: bool = False
    kernel: Literal["explicit", "fused"] = "explicit"

    def __post_init__(self):
        if self.static_heads and (not 0 < self.static_heads < self.n_heads or self.rope not in (None, "rope", "sc_rope")
                                  or self.decay_damping is not None
                                  or (self.bias_damping is not None and self.rope != "sc_rope")
                                  or self.kerple_log or self.yarn_original_length is not None):
            raise ValueError("static_heads needs 0 < static_heads < n_heads, RoPE, SC-RoPE (with its coupled bias, "
                             "B5: the lowest-frequency heads static) or ALiBi (or NoPE), and no decay, KERPLE or YaRN")
        if self.alibi_coupled and (not self.alibi or self.rope != "sc_rope"):
            raise ValueError("alibi_coupled needs alibi=True and rope='sc_rope'")
        if self.rope_fraction != 1.0 and (self.rope != "rope" or not 0 < self.rope_fraction < 1):
            raise ValueError("rope_fraction (p-RoPE) needs rope='rope' and 0 < rope_fraction < 1")
        if self.length_temper and not self.static_heads:
            raise ValueError("length_temper tempers the static heads: it needs static_heads >= 1")
        if self.kernel not in ("explicit", "fused"):
            raise ValueError(f"kernel must be 'explicit' or 'fused', got {self.kernel!r}")
        if self.kernel == "fused" and (self.decay_damping is not None or self.kerple_log):
            raise ValueError("kernel='fused' does not support decay_damping or kerple_log")
        if self.output not in ("estimate", "innovation", "update"):
            raise ValueError(f"output must be 'estimate', 'innovation' or 'update', got {self.output!r}")
        if (self.output == "update" or self.sb_current or self.sb_remainder or self.sb_group_norm) \
                and not self.stick_breaking:
            raise ValueError("output='update', sb_current, sb_remainder and sb_group_norm need stick_breaking")
        if self.output == "update" and self.sb_remainder:
            raise ValueError("output='update' puts the null slot where the remainder bias would go: not both")
        if self.learned_null and (self.output != "innovation" or self.softmax_plus_one):
            raise ValueError("learned_null needs output='innovation' and no softmax_plus_one")
        if self.query_null and (self.output != "innovation" or self.softmax_plus_one or self.learned_null):
            raise ValueError("query_null needs output='innovation', no softmax_plus_one and no learned_null")
        if self.step_gain and self.gate:
            raise ValueError("gate (a step per query) replaces step_gain (one per head); set one")
        if (self.gate or self.query_null or self.key_bias) and self.kernel != "explicit":
            raise ValueError("gate, query_null and key_bias need kernel='explicit'")
        if self.stick_breaking and (self.softmax_plus_one or self.learned_null or self.query_null
                                    or self.output == "innovation" or self.kernel != "explicit"):
            raise ValueError("stick_breaking replaces the softmax: no null slots, output 'estimate' or 'update', "
                             "kernel='explicit'")
        if self.width % self.n_heads != 0:
            raise ValueError(f"width={self.width} is not divisible by n_heads={self.n_heads}")
        if self.rope not in (None, "rope", "sc_rope", "xpos"):
            raise ValueError(f"rope must be None, 'rope', 'sc_rope' or 'xpos', got {self.rope!r}")


@dataclass(frozen=True)
class BackboneConfig:
    """
    A stack of pre-norm residual blocks, x + attn(norm1(x)) then x + ffn(norm2(x)), with a ReLU (GPT-2) or SwiGLU
    (Llama) feedforward network, a final norm, and optional d->d projections around the stack.
    """

    attention: Union[RFAConfig, DKAConfig, DKACConfig, AttentionConfig]
    n_blocks: int
    ffn_dim: int
    norm: Optional[Literal["layer", "rms"]] = "layer"  # None = no normalization layers at all
    ffn: Literal["relu", "swiglu"] = "relu"  # swiglu: W2 (silu(W1 x) * W3 x), ffn_dim the hidden width
    attn_norm: bool = True           # normalize the block input before attention
    ffn_norm: bool = True            # normalize before the feedforward network
    io_projections: bool = True      # needed when the backbone is used directly as a regressor; redundant
                                     # inside a LanguageModel (embedding and LM head already provide them)

    def __post_init__(self):
        if self.norm not in (None, "layer", "rms"):
            raise ValueError(f"norm must be None, 'layer' or 'rms', got {self.norm!r}")
        if self.ffn not in ("relu", "swiglu"):
            raise ValueError(f"ffn must be 'relu' or 'swiglu', got {self.ffn!r}")

    @property
    def d_model(self):
        return self.attention.d_model

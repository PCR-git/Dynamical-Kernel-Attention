"""
Named model configurations from the paper, as overrides of the notebook-style `args`.

    args = make_args("M3", device=device)     # defaults + preset + any overrides
    model = build_language_model(args)

Presets starting with "B" are dot-product baselines (TransformerNetwork), those starting with "D" are DKA-C,
those starting with "K" are DKA (the exact estimator, a Kalman filter per query), the others are RFA. RFA presets ending in ".I" output the innovation W_o (V_bar - V) instead of the
estimate W_o V_bar (the published runs).
"""

from argparse import Namespace

import torch.nn as nn

# Defaults shared by every model (paper setup: 6 blocks, d=256, 8 heads, trained at L=512)
BASE_ARGS = dict(
    # Architecture
    vocab_size=50257, d_e=256, d_k_total=256, d_v_total=256, n_heads=8, num_blocks=6,
    seq_len=512,                      # training context; also sets the decay scale when scale_decay_by_time_interval
    use_real_input_norm=True, use_real_output_norm=True, use_outer_residual=True,
    norm_type="layer", ffn_type="relu",  # the 20M layout (GPT-2); the 152M runs use "rms" and "swiglu" (Llama)
    grad_checkpointing=False,         # recompute blocks in backward (much less memory, ~30% slower)
    io_projections=True,              # extra d->d maps around the blocks (as in the published runs)
    compute_metadata=False,           # return attention matrices etc. in eval mode (for plots)

    # RFA dynamics
    use_SC_RoPE=False, damping=0.05, zero_frac=0.25,
    use_log_linear_decay=True, scale_decay_by_time_interval=True, max_fixed_decay=5.0,
    omega_rescale=1.0, learn_rotations=False,
    rope_base=10000.0,                # base of the RoPE spectrum (RoPE, SC-RoPE, SC-RFA and SC-DKA-C frequencies)
    bias_slope_scale=1.0,             # B5 / B10: multiplies the coupled slopes 2 mu_h (1 = DKA-C's prediction)

    # RFA noise model
    use_ss_process_noise=False, target_ss_process_var=0.1, target_measurement_var=1.0,

    # RFA attention weights and ablation switches
    use_robust_weight=True, additive_bias_type=1, multiplicative_bias_type=1,
    use_full_residual_norm=1, rotate_values=True, zero_rotations=False, lambda_real_zero=False,
    zero_process_noise=False, zero_key_measurement_noise=False,

    # Numerics
    epsilon=1e-5, min_exponent=-10, max_exponent=0,

    # Attention family of the non-baseline presets: "rfa", "dkac" (DKA-C) or "dka" (DKA, exact pooling)
    attention_type="rfa",
    rfa_output="estimate",            # RFA: "estimate" (published runs) or "innovation" (paper Alg. 1, as DKA-C)
    rfa_prior="flat",                 # RFA: "flat" (the paper) or "tokens" (DKA-C's null slot, gamma^-2 worth c_h tokens)
    rfa_init_prior_weight=1.0,        # initial c_h for rfa_prior="tokens"

    # DKA-C (only used when attention_type="dkac"; dynamics and noise use the RFA flags above)
    dka_prior="tokens",               # null slot gamma^-2 = c_h / eta^2 ("tokens"), c_h S_bar ("window"), "direct", or "none"
    dka_init_prior_weight=1.0,        # initial c_h: the prior is worth c_h agreeing tokens
    dka_init_prior_var=1.0,           # initial gamma^2 for dka_prior="direct"
    dka_inflation=None,               # None = stationary prior; zeta in [0, 1) = initial variance inflation (App. F)
    dka_learn_inflation=True,
    dka_saturation=None,              # None = independent tokens; n_sat > 0 = evidence saturates at n_sat / eta^2 (R12)
    dka_learn_saturation=True,
    dka_temperature=False,            # True = learned inverse temperature per head on DKA-C's content term
    dka_output="innovation",          # "innovation" = W_o dV (the paper) or "estimate" = W_o (V + dV), as RFA's runs

    # DKA, the exact estimator (only used when attention_type="dka"; the DKA-C flags above keep their meaning)
    dka_variance="chunked",           # row recursion: "chunked" (exact), "adjoint" (exact, less memory), "loop" or "frozen"
    dka_chunk=16,                     # chunk size of the chunked scan
    dka_anchor="proximal",            # "proximal" (the paper) or "observation" (ablation)

    # Baseline attention (only used by "B" presets)
    use_rope=True, use_alibi=False, use_relative_decay_vanilla=False, use_sc_linear_bias=False,
    use_kerple_log=False, use_xpos=False, use_softmax_one=False,
    use_stick_breaking=False,         # B11: stick-breaking attention (Tan et al., 2025) instead of the softmax
    baseline_output="estimate",       # "innovation" = W_o (sum_j w_j V_j - V_i), DKA-C's output form
    baseline_null=False,              # innovation only: null slot with value V_i and a learned logit per head
    baseline_qk_norm=False,           # unit-normalized queries and keys, score g_h cos(q, k) (polar DKA-C's test)
    yarn_original_length=None,        # inference: e.g. --set yarn_original_length=512 applies YaRN to RoPE models
)

_SC = dict(use_SC_RoPE=True, scale_decay_by_time_interval=False, use_log_linear_decay=False)
def sc_base(b, horizon, n_heads=8, n_freqs=16):
    """RoPE base for which the slowest SC head has decay horizon 1/mu = `horizon` tokens at damping b.

    The SC spectrum splits base^(-k / (H F)), k = 0..H F - 1, across H heads of F frequencies, highest first, and
    mu_h = b omega_h,max. The fastest head has omega_max = 1, so its horizon is 1/b whatever the base; the slowest
    head's largest frequency is base^(-(H - 1) F / (H F)), so its horizon is base^((H - 1) / H) / b.
    """
    return (horizon * b) ** (n_heads / (n_heads - 1))


# Spectra for the paper-size model (8 heads of 16 frequencies), parametrized by b and the slowest horizon.
# 625 tokens is D3's slowest horizon (b = 5, base 10000), about 1.2 L.
_BASE_B02 = sc_base(0.2, 625)       # ~249
_BASE_B05 = sc_base(0.5, 625)       # ~710
_DKAC = dict(attention_type="dkac", zero_frac=0.0)
_DKA = dict(attention_type="dka", zero_frac=0.0)
_NO_DLE = dict(zero_process_noise=True, zero_key_measurement_noise=True, additive_bias_type=0, multiplicative_bias_type=0)

PRESETS = {
    # --- Baselines ---
    "B1":   dict(use_rope=True, use_alibi=False),                                   # RoPE
    "B2":   dict(use_rope=False, use_alibi=True),                                   # ALiBi
    "B3":   dict(use_rope=True, use_alibi=False, use_relative_decay_vanilla=True,   # RoPE + decay
                 use_SC_RoPE=False, damping=0.05),
    "B4":   dict(use_rope=False, use_alibi=False, use_relative_decay_vanilla=True,  # SC-RoPE + decay
                 use_SC_RoPE=True, damping=0.05),
    "B5":   dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True,          # SC-RoPE + coupled linear bias
                 use_SC_RoPE=True, damping=5.0),                                   # slopes 2 mu_h, as D3 / M3
    "B6":   dict(use_rope=False, use_alibi=False, use_kerple_log=True),             # KERPLE-log
    "B7":   dict(use_rope=False, use_alibi=False, use_xpos=True),                   # xPos
    "B8":   dict(use_rope=False, use_alibi=False),                                  # NoPE
    "B9":   dict(use_rope=True, use_alibi=False, use_softmax_one=True),             # RoPE + softmax plus one
    "B1.I": dict(use_rope=True, use_alibi=False, baseline_output="innovation"),     # RoPE, innovation output
    "B1.I.null": dict(use_rope=True, use_alibi=False, baseline_output="innovation",  # + null slot holding V_i
                      baseline_null=True),
    # Token-dependent twins of DKA-C's .gate / .cq / .etaj: a step alpha_i on the output (B1.gate, B1.I.gate), a null
    # weight n_i per query (B1.I.nullq, against B1.I.null), a bias per key (B1.kbias)
    "B1.gate": dict(use_rope=True, use_alibi=False, baseline_gate=True),
    "B1.I.gate": dict(use_rope=True, use_alibi=False, baseline_output="innovation", baseline_gate=True),
    "B1.I.nullq": dict(use_rope=True, use_alibi=False, baseline_output="innovation", baseline_null_query=True),
    "B1.kbias": dict(use_rope=True, use_alibi=False, baseline_key_bias=True),
    "B10":  dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True,          # B5 + softmax plus one: DKA-C
                 use_SC_RoPE=True, damping=5.0, use_softmax_one=True),             # without the noise model
    # stick-breaking (Tan et al., 2025): as published (no positions, keys j < i), with its remainder bias and group
    # norm, with RoPE, and with DKA's update (a null slot gamma^-2 in place of the unassigned weight)
    "B11":  dict(use_rope=False, use_alibi=False, use_stick_breaking=True),
    "B11.rbgn": dict(use_rope=False, use_alibi=False, use_stick_breaking=True, sb_remainder=True, sb_group_norm=True),
    "B11.rope": dict(use_rope=True, use_alibi=False, use_stick_breaking=True),
    "B11.upd": dict(use_rope=False, use_alibi=False, use_stick_breaking=True, baseline_output="update"),
    # --- RFA models ---
    "M1":   dict(use_log_linear_decay=False, damping=0.05),                         # Isotropic RFA
    "M2":   dict(_SC, damping=0.05),                                                # SC-RFA (in-window)
    "M3":   dict(_SC, damping=5.0, zero_frac=0.0, target_ss_process_var=0.5),       # SC-RFA (extrapolation)
    # --- Structural ablations of M2 ---
    "M2.1": dict(_SC, damping=0.05, use_robust_weight=False),                       # exponential weight
    "M2.2": dict(_SC, damping=0.05, **_NO_DLE),                                     # flat prior
    "M2.3": dict(_SC, damping=0.05, multiplicative_bias_type=0),                    # no multiplicative gate
    "M2.4": dict(_SC, damping=0.05, rotate_values=False),                           # no value rotations
    "M2.5": dict(_SC, damping=0.05, zero_rotations=True),                           # no rotations
    "M2.6": dict(_SC, damping=0.0, use_robust_weight=False, use_full_residual_norm=0, # pure rotation
                 lambda_real_zero=True, max_fixed_decay=0.0, **_NO_DLE),
    # Minimal SC-RFA: rotary dot-product attention plus only the additive precision bias
    # -log(sigma^2 dt + eta^2 + gamma^2) (zero decay, exponential weight, no gate, no value rotation).
    # damping=0.05 is kept so sigma^2 is initialized coupled to the spectrum (2 * 0.05 * omega_max * 0.1).
    # (Trained 2026-10-23 as run "M2.8", before the presets were renumbered to match the paper.)
    "M2.7": dict(_SC, damping=0.05, lambda_real_zero=True, use_robust_weight=False, use_full_residual_norm=0,
                 multiplicative_bias_type=0, rotate_values=False),
    # Rotary limit: M2.6 without value rotation, i.e. exactly rotary dot-product attention (conjugate-pair
    # frequencies, learned temperature), RoPE implemented inside RFA. Add --set use_SC_RoPE=False for the
    # standard (unpartitioned) RoPE spectrum in every head.
    # (Trained 2026-10-18/19 as runs "M2.7" and "M2.7_rope_spec", before the renumbering.)
    "M2.8": dict(_SC, damping=0.0, use_robust_weight=False, use_full_residual_norm=0,
                 lambda_real_zero=True, max_fixed_decay=0.0, rotate_values=False, **_NO_DLE),
    # --- RFA with the innovation output (comparable with DKA-C) ---
    "M1.I": dict(use_log_linear_decay=False, damping=0.05, rfa_output="innovation"),
    "M2.I": dict(_SC, damping=0.05, rfa_output="innovation"),
    "M3.I": dict(_SC, damping=5.0, zero_frac=0.0, target_ss_process_var=0.5, rfa_output="innovation"),
    # --- DKA-C models (counterparts of M1-M3, with slow heads instead of zero-decay heads) ---
    "D1":   dict(_DKAC, use_log_linear_decay=False, damping=0.05),                   # Isotropic DKA-C
    "D2":   dict(_DKAC, **_SC, damping=0.05),                                        # SC-DKA-C (in-window)
    "D3":   dict(_DKAC, **_SC, damping=5.0, target_ss_process_var=0.5),              # SC-DKA-C (extrapolation)
    # Variance inflation (App. F), learned from zeta = 0.5
    "D2.Z": dict(_DKAC, **_SC, damping=0.05, dka_inflation=0.5),
    "D3.Z": dict(_DKAC, **_SC, damping=5.0, target_ss_process_var=0.5, dka_inflation=0.5),
    # Evidence saturation (R12), learned from n_sat = 1 (D2's evidence within 512 tokens is ~0.1-1 agreeing tokens)
    "D2.S": dict(_DKAC, **_SC, damping=0.05, dka_saturation=1.0),
    "D3.S": dict(_DKAC, **_SC, damping=5.0, target_ss_process_var=0.5, dka_saturation=1.0),
    # No null slot (gamma^-2 = 0), stationary measurement model kept: isolates the null slot (vs D2 / D3)
    "D2.N": dict(_DKAC, **_SC, damping=0.05, dka_prior="none"),
    "D3.N": dict(_DKAC, **_SC, damping=5.0, target_ss_process_var=0.5, dka_prior="none"),
    # Learned inverse temperature on the content term (frees kappa from nu; -log Sigma and the null slot unchanged)
    "D3.T": dict(_DKAC, **_SC, damping=5.0, target_ss_process_var=0.5, dka_temperature=True),
    # --- Spectrum: b sets each head's Q = 1 / (2b) (phase advance 1/b rad over its horizon 1/mu), the base sets
    # the range. Bases chosen so the slowest head keeps D3's horizon 1/mu = 625 tokens (see _BASE_B02 above).
    # These include the learned temperature (as RFA does); the .noT variants turn it off.
    "D3.b02": dict(_DKAC, **_SC, damping=0.2, rope_base=_BASE_B02, target_ss_process_var=0.5, dka_temperature=True),
    "D3.b05": dict(_DKAC, **_SC, damping=0.5, rope_base=_BASE_B05, target_ss_process_var=0.5, dka_temperature=True),
    "D3.b02.noT": dict(_DKAC, **_SC, damping=0.2, rope_base=_BASE_B02, target_ss_process_var=0.5),
    "D3.b05.noT": dict(_DKAC, **_SC, damping=0.5, rope_base=_BASE_B05, target_ss_process_var=0.5),
    # b = 1 and 2 at the same slowest horizon (625 tokens): locate the extrapolation boundary along b
    "D3.b1": dict(_DKAC, **_SC, damping=1.0, rope_base=sc_base(1.0, 625), target_ss_process_var=0.5, dka_temperature=True),
    "D3.b2": dict(_DKAC, **_SC, damping=2.0, rope_base=sc_base(2.0, 625), target_ss_process_var=0.5, dka_temperature=True),
    # b = 0.5 at RoPE's base 10^4 (the best SC-RFA damping in the RFA paper) and its RFA twin, no zero-decay heads
    "D3.b05.r1e4": dict(_DKAC, **_SC, damping=0.5, target_ss_process_var=0.5, dka_temperature=True),
    "M3.b05.r1e4": dict(_SC, damping=0.5, zero_frac=0.0, target_ss_process_var=0.5),
    "D3.b1.r1e4": dict(_DKAC, **_SC, damping=1.0, target_ss_process_var=0.5, dka_temperature=True),   # b = 1, base 10^4
    "M3.b1.r1e4": dict(_SC, damping=1.0, zero_frac=0.0, target_ss_process_var=0.5),
    # --- DKA, the exact estimator (formerly KKA), at D3.b1.r1e4's spectrum (RoPE's base 10^4, b = 1, no zero-decay
    # heads, learned temperature): the same parameters as DKA-C. K3.F = frozen variance (stick-breaking with DKA's
    # logits), K3.O = the observation variant, K3.noT = no temperature, K3.A = K3 with the adjoint backward of the
    # row recursion (the same model, less memory; recommended for runs)
    "K3": dict(_DKA, **_SC, damping=1.0, target_ss_process_var=0.5, dka_temperature=True),
    "K3.F": dict(_DKA, **_SC, damping=1.0, target_ss_process_var=0.5, dka_temperature=True, dka_variance="frozen"),
    "K3.O": dict(_DKA, **_SC, damping=1.0, target_ss_process_var=0.5, dka_temperature=True,
                 dka_anchor="observation"),
    "K3.noT": dict(_DKA, **_SC, damping=1.0, target_ss_process_var=0.5),
    "K3.A": dict(_DKA, **_SC, damping=1.0, target_ss_process_var=0.5, dka_temperature=True, dka_variance="adjoint"),
    # The lean DKA (the form a fused kernel computes, as DKA-C's D7 .lean): each residual tested against eta^2 at every
    # lag, exponential weight; the forcing stays in the filter. K3.exp / K3.flat: one change each (as D3 / D6)
    "K3.lean": dict(_DKA, **_SC, damping=1.0, target_ss_process_var=0.5, dka_temperature=True, dka_variance="adjoint",
                    dka_flat_precision=True, use_robust_weight=False),
    "K3.lean.tr": dict(_DKA, **_SC, damping=1.0, target_ss_process_var=0.5, dka_temperature=True,
                       dka_flat_precision=True, use_robust_weight=False, dka_kernel="triton"),   # K3.lean, fused kernel
    "K3.exp": dict(_DKA, **_SC, damping=1.0, target_ss_process_var=0.5, dka_temperature=True, dka_variance="adjoint",
                   use_robust_weight=False),
    "K3.flat": dict(_DKA, **_SC, damping=1.0, target_ss_process_var=0.5, dka_temperature=True, dka_variance="adjoint",
                    dka_flat_precision=True),
    "M3.b1.r1e4.lean": dict(_SC, damping=1.0, zero_frac=0.0, target_ss_process_var=0.5, rfa_flat_precision=True,
                            use_robust_weight=False),      # the lean RFA (flat precision, exponential weight)
    # b = 2 at base 10^4 (slowest horizon ~1581): with b = 0.5, 1, 5 the spectrum sweep at RoPE's base
    "D3.b2.r1e4": dict(_DKAC, **_SC, damping=2.0, target_ss_process_var=0.5, dka_temperature=True),
    # Output form and null slot at b = 1, base 10^4: DKA-C in RFA's estimate form, and RFA with DKA-C's null slot
    # (innovation form), which keeps the flat prior on past states (evidence sum a, not sum a E^2)
    "D3.b1.r1e4.est": dict(_DKAC, **_SC, damping=1.0, target_ss_process_var=0.5, dka_temperature=True,
                           dka_output="estimate"),
    "M3.b1.r1e4.null": dict(_SC, damping=1.0, zero_frac=0.0, target_ss_process_var=0.5, rfa_output="innovation",
                            rfa_prior="tokens"),
    "D3.b1.r1e4.N": dict(_DKAC, **_SC, damping=1.0, target_ss_process_var=0.5, dka_temperature=True,
                         dka_prior="none"),                                 # without the null slot
    "D3.b05.r1e4.N": dict(_DKAC, **_SC, damping=0.5, target_ss_process_var=0.5, dka_temperature=True,
                          dka_prior="none"),                                # without the null slot
    # Fair controls at the same spectrum: SC-RFA (no zero-decay heads) and RoPE with the same base
    # Slowest-horizon sweep at b = 0.2 and 0.5, with the temperature: a half and a quarter of D3's 625 tokens
    # (D3.b05 at 625 does not extrapolate: its phases turn ~1/b rad per horizon over lags never seen in training)
    "D3.b02.h312": dict(_DKAC, **_SC, damping=0.2, rope_base=sc_base(0.2, 312.5), target_ss_process_var=0.5,
                      dka_temperature=True),
    "D3.b02.h156": dict(_DKAC, **_SC, damping=0.2, rope_base=sc_base(0.2, 156.25), target_ss_process_var=0.5,
                      dka_temperature=True),
    "D3.b05.h312": dict(_DKAC, **_SC, damping=0.5, rope_base=sc_base(0.5, 312.5), target_ss_process_var=0.5,
                      dka_temperature=True),
    "D3.b05.h156": dict(_DKAC, **_SC, damping=0.5, rope_base=sc_base(0.5, 156.25), target_ss_process_var=0.5,
                      dka_temperature=True),
    "M3.b02": dict(_SC, damping=0.2, rope_base=_BASE_B02, zero_frac=0.0, target_ss_process_var=0.5),
    "M3.b05": dict(_SC, damping=0.5, rope_base=_BASE_B05, zero_frac=0.0, target_ss_process_var=0.5),
    "B1.b02": dict(use_rope=True, use_alibi=False, rope_base=_BASE_B02),
    "B1.b05": dict(use_rope=True, use_alibi=False, rope_base=_BASE_B05),
    # B5 (and B10, for the 2x2 ablation) at the new spectra, and B5 with the slopes 2 mu_h scaled by 0.5 and 2:
    # is DKA-C's predicted slope (log h = -2 mu dt) the best one?
    "B5.b02": dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True, use_SC_RoPE=True,
                  damping=0.2, rope_base=_BASE_B02),
    "B5.b02.x05": dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True, use_SC_RoPE=True,
                  damping=0.2, rope_base=_BASE_B02, bias_slope_scale=0.5),
    "B5.b02.x2": dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True, use_SC_RoPE=True,
                  damping=0.2, rope_base=_BASE_B02, bias_slope_scale=2.0),
    "B5.b05": dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True, use_SC_RoPE=True,
                  damping=0.5, rope_base=_BASE_B05),
    "B5.b05.x05": dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True, use_SC_RoPE=True,
                  damping=0.5, rope_base=_BASE_B05, bias_slope_scale=0.5),
    "B5.b05.x2": dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True, use_SC_RoPE=True,
                  damping=0.5, rope_base=_BASE_B05, bias_slope_scale=2.0),
    "B10.b02": dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True, use_SC_RoPE=True,
                  damping=0.2, rope_base=_BASE_B02, use_softmax_one=True),
    "B10.b05": dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True, use_SC_RoPE=True,
                  damping=0.5, rope_base=_BASE_B05, use_softmax_one=True),
    # B5 and B10 at DKA-C's best spectrum (b = 1, base 10^4), the controls for D3.b1.r1e4
    "B5.b1.r1e4": dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True, use_SC_RoPE=True, damping=1.0),
    "B10.b1.r1e4": dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True, use_SC_RoPE=True, damping=1.0,
                        use_softmax_one=True),
}


# --- Ablation suite at base 10^4, for each candidate b: the full DKA-C (D3.<b>.r1e4) with one component removed ---
#   .N      no null slot                       .est    estimate output W_o (V + dV)
#   .noT    no learned temperature (tau = 1)   .exp    exponential weight instead of the Student-t
#   .noVR   no value rotation                  .noR    no rotations (decay only)
#   .flat   flat precision Sigma_n = eta^2     .mu0    mu = 0 (rotation only; forcing kept: Sigma_n = eta^2 + sigma^2 dt)
#   .nonSC  RoPE frequencies in every head, decays kept (frequency and decay uncoupled)
#   .nonSC.prope  .nonSC with p-RoPE: in heads with horizon > 512, frequencies with period > 512 set to 0
#   .prope  p-RoPE on the SC spectrum (the slow heads' frequencies all have periods > 512: they become decay-only)
#   .cap3 / .cap5  decay ceiling mu_h <= c / 512: the fast heads keep their high frequencies over the window
#           (E(512) = e^-c), slow heads unchanged; RoPE-like localization within the window
#   .Z      variance inflation from zeta = 0.5 (toward RFA's flat prior)
#   .qkn    QK normalization (an addition, not a removal)
#   .mix    contamination-model weight sigmoid(lambda + beta_h) instead of the Student-t (with the learned temperature)
#   .polar  polar geometry: key direction vs query direction (lag-invariant match), precision E^2 |K|^2 / Sigma_n,
#           each value aggregated undivided by E (the direction is unbiased; DKA-C divides out the attenuation)
#   .polar.qkn  .polar with QK normalization (the spherical geometry the polar model assumes; keeps the bound)
#   .polar.const / .polar.mag  polar appendix with the test and the information separated (residual polar_obs):
#           d^2 = 2 kappa^obs (1 - cos), kappa^obs = m^2 / Sigma_{n,t} (no E), information E^2 kappa^obs, null
#           c_h kappa_ii, sigma_t^2 = eta^2 + rho^2 m^2; forcing v_inf (1 - E^2) (.const) or m^2 (1 - E^2) / 2d (.mag)
#   .polar.const.nomag  .polar.const with a learned m_h^2 per head in place of every key magnitude m_j^2 (the
#           ablation of the magnitude-dependent precision: magnitudes enter only through the directions)
#   .polar.const.minfo  the key magnitude m_j^2 in the information and the null slot only; the test at a common,
#           learned scale per head (case weights and a common scale, notes/mm_derivation.tex): magnitude can only
#           raise a key's weight, whereas in .polar.const it mostly lowered it
#   .polar.const.mt / .polar.mag.mt  the test at the measurement scale sigma_t^2 (no forcing), the forcing only in
#           the information (candidate A of notes/polar_notes.tex): weights non-increasing in the lag for every key
#   .dot    dot-product content: .exp with the residual's |K|^2 and E^2 |Q|^2 terms dropped, logit
#           -log Sigma_n + 2 E Re<Q~, K~> / (nu Sigma_n); everything else as DKA-C (compare with .exp)
#   .dot.noE  .dot without the attenuation on the content term: -log Sigma_n + 2 Re<Q~, K~> / (nu Sigma_n)
#   .plain    plain values: weight A E^2 on U v_j instead of A E (estimate U v_j, not U v_j / E), weights sum <= 1
#   .plain.dot.noE  .dot.noE with plain values
#   .mtest    the match tested against the measurement noise eta^2 alone, influence 1/Sigma_n (test_scale)
#   .stest    the match tested against its own Sigma_test with a separate forcing, starting equal to DKA-C's
#   .kgain    a capped gain per key (at most 10 nats), log g_j = 10 sigmoid(u_h . K_j + b_h) from the unrotated key,
#             on its information only: strong keys can rise above the null slot (far recall), the test unchanged
#   .etaj     per-key measurement noise from the key's token, eta_j^2 = e^-5 eta_0^2 + softplus(w . z_j + b), in Sigma_n
#             (bias and test; the null slot keeps gamma^-2 = c_h / eta^2), from eta^2; .etak the same from the key's magnitude,
#             softplus(a_h + b_h |K_j| / sqrt(2 d_h))
#   .cq       per-query prior strength c_i = 1e-3 + softplus(w . z_i + b) in place of c_h, from c = 1
#   .gate     per-query step alpha_i = softplus(w . z_i + b) on dV, from 1 (RoPE twins: B1.gate, B1.I.gate)
#   .lmu      learned decay per head, from the coupling b = 1: fully covered heads free (horizon <= L), others b >= 1
#   .lmu.mid  .lmu with the uncovered heads also free to slow down to horizon L / 2 (E(L) <= e^-2), if not already
#             slower: at b = 1 the middle heads (horizons 100, 32) may slow, the slow ones (3162, 1000, 316) may not;
#             the covered (fast) heads start 10x weaker, at b = 0.1 (do they strengthen back?); b moves in log space,
#             at 0.1x the learning rate (per step at most ~0.01% in b - floor; ~11 log units over the run)
#   .lean     flat precision and the exponential weight (.flat + .exp): the logit log E - tau R^2 / (nu eta^2), the
#             cheapest form for a fused kernel
# plus the RFA twin with the null slot (M3.<b>.r1e4.null) and the endpoints without the noise model: B5 (rotations
# and the coupled linear bias 2 mu_h), B10 (B5 + softmax plus one), and B10 with the slopes scaled by 0.5 and 2.
_ABLATIONS = {"N": dict(dka_prior="none"), "est": dict(dka_output="estimate"), "noT": dict(dka_temperature=False),
              "exp": dict(use_robust_weight=False), "noVR": dict(rotate_values=False), "noR": dict(zero_rotations=True),
              "nonSC": dict(use_SC_RoPE=False), "Z": dict(dka_inflation=0.5), "qkn": dict(dka_qk_norm=True),
              "mix": dict(dka_weight="mixture"), "flat": dict(dka_flat_precision=True), "mu0": dict(dka_zero_decay=True),
              # the thread model (paper's ablations): C1 relevance with zeta_h from 0, C2 its rare-relevance limit,
              # C5 zeta_i read from the query; C3 learned gain and noise (gamma_max = 2, eta_min^2 = e^-5 eta^2), the gain
              # alone (.gam), and C4 the gain with tied noise, eta_j = eta / gamma_j
              "rel": dict(dka_weight="relevance"), "rare": dict(dka_weight="rare_relevance"),
              "relq": dict(dka_weight="relevance", dka_relevance_prior="query"),
              "gam": dict(dka_obs_gain="free"), "gam.etaj": dict(dka_obs_gain="free", dka_key_noise="token"),
              "kla": dict(dka_obs_gain="tied"),
              "vrl": dict(dka_learn_value_rotation=True),       # value-rotation rate learned per head, from 1
              "nonSC.prope": dict(use_SC_RoPE=False, prope_length=512), "prope": dict(prope_length=512),
              "cap3": dict(dka_decay_cap=3 / 512), "cap5": dict(dka_decay_cap=5 / 512),
              "polar": dict(dka_residual="polar"), "polar.qkn": dict(dka_residual="polar", dka_qk_norm=True),
              "dot": dict(use_robust_weight=False, dka_residual="dot"),
              "dot.noE": dict(use_robust_weight=False, dka_residual="dot_noE"),
              "plain": dict(dka_plain_values=True),
              "mtest": dict(dka_test_scale="measurement"), "stest": dict(dka_test_scale="split"),
              "lmu": dict(dka_learn_decay=True),
              "kgain": dict(dka_key_gain_cap=10.0),
              "etaj": dict(dka_key_noise="token"), "etak": dict(dka_key_noise="magnitude"),
              "cq": dict(dka_query_prior=True), "gate": dict(dka_token_step=True),
              "lmu.mid": dict(dka_learn_decay=True, dka_learn_decay_cap=0.5, dka_learn_decay_param="log",
                              dka_learn_decay_init=0.1, train_decay_lr_scale=0.1),
              "lean": dict(dka_flat_precision=True, use_robust_weight=False),
              "plain.dot.noE": dict(use_robust_weight=False, dka_residual="dot_noE", dka_plain_values=True),
              # polar head (paper v8): the Euclidean head with the key-frame residual replaced by the cosine of
              # normalized Q and K, beta (c - 1), tested at the constant scale eta^2 (does not weaken with lag);
              # values rescaled by 1 / E, h = E^2 and the null slot as in DKA-C
              "dot.noE.qkn.mtest": dict(use_robust_weight=False, dka_residual="dot_noE", dka_qk_norm=True,
                                        dka_test_scale="measurement"),
              # the same cosine tested at Sigma_n(lag), so its selectivity falls as Sigma_n grows with lag
              "dot.noE.qkn": dict(use_robust_weight=False, dka_residual="dot_noE", dka_qk_norm=True),
              # the decayed cosine E c: the direction's concentration falls as E (decorrelation), tested at eta^2
              "dot.qkn.mtest": dict(use_robust_weight=False, dka_residual="dot", dka_qk_norm=True,
                                    dka_test_scale="measurement"),
              "polar.const": dict(dka_residual="polar_obs", dka_polar_forcing="constant"),
              "polar.mag": dict(dka_residual="polar_obs", dka_polar_forcing="magnitude"),
              "polar.const.nomag": dict(dka_residual="polar_obs", dka_polar_forcing="constant",
                                        dka_polar_magnitude="constant"),
              "polar.const.minfo": dict(dka_residual="polar_obs", dka_polar_forcing="constant",
                                        dka_polar_magnitude="information"),
              "polar.const.mt": dict(dka_residual="polar_obs", dka_polar_forcing="constant",
                                     dka_polar_test="measurement"),
              "polar.mag.mt": dict(dka_residual="polar_obs", dka_polar_forcing="magnitude",
                                   dka_polar_test="measurement")}
for _tag, _b in (("b1", 1.0), ("b05", 0.5)):
    _full = dict(_DKAC, **_SC, damping=_b, target_ss_process_var=0.5, dka_temperature=True)
    for _name, _change in _ABLATIONS.items():
        PRESETS.setdefault(f"D3.{_tag}.r1e4.{_name}", dict(_full, **_change))
    PRESETS.setdefault(f"M3.{_tag}.r1e4.null", dict(_SC, damping=_b, zero_frac=0.0, target_ss_process_var=0.5,
                                                    rfa_output="innovation", rfa_prior="tokens"))
    PRESETS.setdefault(f"M3.{_tag}.r1e4.I", dict(_SC, damping=_b, zero_frac=0.0, target_ss_process_var=0.5,
                                                 rfa_output="innovation"))           # RFA in innovation form
    # Fine-tunes of the trained D3.<b>.r1e4 for 2 epochs at peak lr 1e-4: .keyS.ft carries each layer's evidence
    # share into the next layer's key noise (key_evidence, starting exactly at DKA-C); .ft is the control
    _ft = dict(init_from=f"D3.{_tag}.r1e4", train_epochs=2, train_lr=1e-4)
    PRESETS.setdefault(f"D3.{_tag}.r1e4.ft", dict(_full, **_ft))
    PRESETS.setdefault(f"D3.{_tag}.r1e4.keyS.ft", dict(_full, dka_key_evidence=True, **_ft))
    _b5 = dict(use_rope=False, use_alibi=False, use_sc_linear_bias=True, use_SC_RoPE=True, damping=_b)
    PRESETS.setdefault(f"B5.{_tag}.r1e4", _b5)
    PRESETS.setdefault(f"B10.{_tag}.r1e4", dict(_b5, use_softmax_one=True))
    PRESETS.setdefault(f"B10.{_tag}.r1e4.I", dict(_b5, baseline_output="innovation", baseline_null=True))  # B5 + null V_i
    # Polar DKA-C's prediction in standard attention: B10.<b>.r1e4.I with QK normalization (score g_h cos(q, k), bounded
    # for every key) and the polar slope mu_h (E, not the Euclidean E^2: bias_slope_scale 0.5 of B5's 2 mu_h)
    PRESETS.setdefault(f"B10.{_tag}.r1e4.I.qkn", dict(_b5, baseline_output="innovation", baseline_null=True,
                                                      baseline_qk_norm=True, bias_slope_scale=0.5))
    # the same with the Euclidean slope 2 mu_h (B5's): separates the normalization from the slope
    PRESETS.setdefault(f"B10.{_tag}.r1e4.I.qkn.x2", dict(_b5, baseline_output="innovation", baseline_null=True,
                                                         baseline_qk_norm=True))
    for _x, _s in (("x05", 0.5), ("x2", 2.0)):
        PRESETS.setdefault(f"B10.{_tag}.r1e4.{_x}", dict(_b5, use_softmax_one=True, bias_slope_scale=_s))
    # Spectral coupling in RoPE with DKA-C's innovation output (against B1.I, RoPE + innovation): B5.<b>.r1e4.nobias.I has the
    # spectrally coupled frequencies (each head a band of RoPE's) and no decay; B5.<b>.r1e4.I adds the decay bias
    PRESETS.setdefault(f"B5.{_tag}.r1e4.nobias.I", dict(_b5, bias_slope_scale=0.0, baseline_output="innovation"))
    PRESETS.setdefault(f"B5.{_tag}.r1e4.I", dict(_b5, baseline_output="innovation"))

# More seeds of the headline models (the published runs use seed 2025): <preset>.s2 and .s3 train with 2026 and 2027
for _base in ("B1", "B2", "M3.b1.r1e4", "D3.b1.r1e4", "D3.b1.r1e4.qkn"):     # .qkn: the polar head (Q, K normalized)
    for _k, _seed in (("s2", 2026), ("s3", 2027)):
        PRESETS.setdefault(f"{_base}.{_k}", dict(PRESETS[_base], train_seed=_seed))
    # the production settings: fused kernels (FlexAttention / flash attention) and bf16 autocast in training
    PRESETS.setdefault(f"{_base}.fx", dict(PRESETS[_base], dka_kernel="flex", train_bf16=True))

# RoPE base at b = 1, at the training lengths 512 and 1024 (20M, WikiText-103, 8 x 1024 tokens per step at 1024, so
# tokens per step and epochs are unchanged): D3.b1.r<base>[.L1024]. The slowest head's horizon is base^(7/8) (601,
# 3162, 12940 tokens), i.e. 1.2, 6.2, 25 L at 512 and 0.6, 3.1, 12.6 L at 1024
for _name, _rb in (("r1500", 1500.0), ("r1e4", 1e4), ("r5e4", 5e4)):
    _p = dict(PRESETS["D3.b1.r1e4"], rope_base=_rb)
    if _name != "r1e4":
        PRESETS.setdefault(f"D3.b1.{_name}", _p)
    PRESETS.setdefault(f"D3.b1.{_name}.L1024", dict(_p, seq_len=1024, train_batch_size=8))
PRESETS.setdefault("B1.L1024", dict(PRESETS["B1"], seq_len=1024, train_batch_size=8))   # RoPE at 1024, the reference
# The lean DKA-C (D6) through the Triton kernel in bf16, as the scaled runs compute it: the check of the fused training
# path against the explicit D3.b1.r1e4.lean (WikiText-103, 512), before the base sweep on PG-19
PRESETS.setdefault("D3.b1.r1e4.lean.tr", dict(PRESETS["D3.b1.r1e4.lean"], dka_kernel="triton", train_bf16=True))

# The base sweep (20M, PG-19): the rule for the RoPE base against the training length, before the scaled runs. The
# lean DKA-C through Triton in bf16 at b = 1, trained at L = 512 / 1024 / 2048 / 4096 on 1.76B tokens of PG-19 (a fixed
# random subset, one pass, as many tokens as the WikiText-103 runs, in 15 parts), 8192 tokens per step. At b = 1 the
# slowest head's horizon is base^(7/8); D3.b1.lean.p<L>.h<3|6|12> set it to 3.1 / 6.2 / 12.4 L (half, once and twice
# the 6.2 L of base 10^4 at 512), i.e. base = 10^4 (f L / 512)^(8/7) with f = 1/2, 1, 2. B1.p<L>: RoPE (base 10^4)
# through its fused kernel, the reference at each length. Run with train_lm --dataset pg19.
_PGS = dict(train_bf16=True, train_max_tokens=1.76e9, train_epochs=15)
for _L in (512, 1024, 2048, 4096):
    for _tag, _f in (("h1.5", 0.25), ("h3", 0.5), ("h6", 1.0), ("h12", 2.0)):     # h1.5 added 2026-11-23
        PRESETS.setdefault(f"D3.b1.lean.p{_L}.{_tag}",
                           dict(PRESETS["D3.b1.r1e4.lean"], **_PGS, dka_kernel="triton", seq_len=_L,
                                train_batch_size=8192 // _L, rope_base=1e4 * (_f * _L / 512) ** (8 / 7)))
    PRESETS.setdefault(f"B1.p{_L}", dict(PRESETS["B1"], **_PGS, dka_kernel="flex", seq_len=_L,
                                         train_batch_size=8192 // _L))
    # ALiBi at each length (added 2026-11-22, so the 20M grid has all three models)
    PRESETS.setdefault(f"B2.p{_L}", dict(PRESETS["B2"], **_PGS, dka_kernel="flex", seq_len=_L,
                                         train_batch_size=8192 // _L))
# A check before the 152M runs (not reported): DKA-C h3 and RoPE at 20M with RMSNorm and SwiGLU, the only change
for _L in (512, 1024):
    PRESETS.setdefault(f"D3.b1.lean.p{_L}.h3.pp", dict(PRESETS[f"D3.b1.lean.p{_L}.h3"], norm_type="rms",
                                                        ffn_type="swiglu"))
    PRESETS.setdefault(f"B1.p{_L}.pp", dict(PRESETS[f"B1.p{_L}"], norm_type="rms", ffn_type="swiglu"))
# Why does DKA-C trail RoPE at 152M (added 2026-11-30)? DKA-C h6 and RoPE at 20M, 512: .wd adds only weight decay 0.1 on
# matrices and embeddings (AdamW, Adam's betas 0.9 / 0.999); .gpt3 is the full 152M recipe (RMSNorm, SwiGLU, AdamW with
# betas 0.9 / 0.95, weight decay 0.1, no io projections, embedding init N(0, 0.02))
for _key in ("D3.b1.lean.p512.h6", "B1.p512", "B2.p512"):
    PRESETS.setdefault(f"{_key}.wd", dict(PRESETS[_key], train_weight_decay=0.1, train_betas=(0.9, 0.999)))
    PRESETS.setdefault(f"{_key}.gpt3", dict(PRESETS[_key], norm_type="rms", ffn_type="swiglu", train_weight_decay=0.1,
                                            train_betas=(0.9, 0.95), io_projections=False, train_embed_init_std=0.02))
PRESETS.setdefault("D3.b1.lean.p512.h6.wd.sg", dict(PRESETS["D3.b1.lean.p512.h6.wd"], dka_step_gain=True))   # .wd + step gain alpha_h on dV
PRESETS.setdefault("D3.b1.lean.p512.h6.wd.qkn", dict(PRESETS["D3.b1.lean.p512.h6.wd"], dka_qk_norm=True))   # .wd + QK-norm (learned length s_h, not decayed)
PRESETS.setdefault("D3.b1.lean.p512.h1.5.wd", dict(PRESETS["D3.b1.lean.p512.h1.5"], train_weight_decay=0.1, train_betas=(0.9, 0.999)))   # horizon fix under decay
PRESETS.setdefault("B1.p512.wd.b2051", dict(PRESETS["B1.p512.wd"], rope_base=PRESETS["D3.b1.lean.p512.h1.5"]["rope_base"]))   # RoPE + decay at the base of DKA-C h1.5 (2051): the small base without the decay horizons
PRESETS.setdefault("D3.b1.lean.p512.h1.5.gpt3", dict(PRESETS["D3.b1.lean.p512.h1.5"], norm_type="rms", ffn_type="swiglu", train_weight_decay=0.1, train_betas=(0.9, 0.95), io_projections=False, train_embed_init_std=0.02, dka_step_gain=True, dka_lean_params=True))   # the 20M analogue of the 152M DKA-C: same recipe (incl. embedding init 0.02) and per-head scalars (c, tau, alpha)
# Static heads (paper, Appendix "Static Heads"; added 2026-12-02): h1.5.wd with its slowest head static (mu = 0, omega = 0):
# .static without length tempering, .static.ts with tau_h(i) = tau_h + s_h log m_eff,i in the static head, .static.ta in every head
PRESETS.setdefault("D3.b1.lean.p512.h1.5.wd.static", dict(PRESETS["D3.b1.lean.p512.h1.5.wd"], dka_static_heads=1, dka_length_temper=None))   # untempered (DKA-C-S defaults to tempering the static heads)
PRESETS.setdefault("D3.b1.lean.p512.h1.5.wd.static.ts", dict(PRESETS["D3.b1.lean.p512.h1.5.wd.static"], dka_kernel="explicit", dka_length_temper="static"))
# The controlled comparison for Table tab:static (added 2026-12-12): RoPE and ALiBi (.wd) with one static head (NoPE: no
# rotation, ALiBi slope 0 in its slowest head), tempered as DKA-C's (.static.ts), the only change from B1 / B2.p512.wd
for _key in ("B1.p512.wd", "B2.p512.wd"):
    PRESETS.setdefault(f"{_key}.static.ts", dict(PRESETS[_key], baseline_static_heads=1, baseline_length_temper=True))
# RoPE + ALiBi with their own (uncoupled) spectrum and slopes, for Table tab:ablation (added 2026-12-12): B2 with RoPE,
# against D18 (rotary + ALiBi-form bias with slopes coupled to the spectrum)
PRESETS.setdefault("B2.rope", dict(PRESETS["B2"], use_rope=True))
# Coupling against mechanism (added 2026-12-13), WikiText-103 as B2.rope: .sc = RoPE + ALiBi coupled, DKA-C's spectrum split
# across heads (SC-RoPE, base 10^4) with ALiBi's slopes in order (the smallest on the lowest frequencies);
# D3.b1.r1e4.nonSC.alibi = DKA-C with RoPE's frequencies in every head and decays mu_h = m_h / 2 (log h = ALiBi's bias),
# so that it differs from B2.rope only by DKA-C's mechanism. RoPE + ALiBi with DKA-C's own decays is D18 (B5.b1.r1e4)
PRESETS.setdefault("B2.rope.sc", dict(PRESETS["B2.rope"], baseline_sc_rope=True, baseline_alibi_coupled=True))
PRESETS.setdefault("D3.b1.r1e4.nonSC.alibi", dict(PRESETS["D3.b1.r1e4"], use_SC_RoPE=False, dka_decay_init="alibi"))
# p-RoPE (Barbero et al.: the lowest quarter of RoPE's frequencies unrotated, p = 0.75, their best) for Table tab:static
# (added 2026-12-13): B1.p512.wd with only that change
PRESETS.setdefault("B1.p512.wd.prope", dict(PRESETS["B1.p512.wd"], baseline_rope_fraction=0.75))
# RoPE-base spectrum (h6 = base 1e4 at 512, horizons 6.18 L, 1.95 L, 0.62 L, ...) with the heads over the horizon made static
# and tempered instead of compressing the spectrum: .static.ts the slowest only, .static2.ts both heads with horizon > L
for _n, _tag in ((1, "static.ts"), (2, "static2.ts")):
    PRESETS.setdefault(f"D3.b1.lean.p512.h6.wd.{_tag}", dict(PRESETS["D3.b1.lean.p512.h6.wd"], dka_static_heads=_n, dka_length_temper="static"))   # Triton
    # the same with Brownian heads (static + the forcing of their coupled decay, Sigma = eta^2 + sigma^2 dt, KERPLE-like)
    PRESETS.setdefault(f"D3.b1.lean.p512.h6.wd.{_tag.replace('static', 'brown')}", dict(PRESETS[f"D3.b1.lean.p512.h6.wd.{_tag}"], dka_brownian_static=True, dka_kernel="explicit"))   # Sigma grows with lag: explicit only
# Length prior (added 2026-12-13): DKA-C-S with the static head's null logit + log m_eff,i (a prior 1 / m_eff that any one
# key is the match), the only change from .static.ts: does it stop the static head's drift beyond 16k?
PRESETS.setdefault("D3.b1.lean.p512.h6.wd.static.ts.lp", dict(PRESETS["D3.b1.lean.p512.h6.wd.static.ts"], dka_length_prior=True))
PRESETS.setdefault("D3.b1.lean.p512.h6.wd.static.ts.nd", dict(PRESETS["D3.b1.lean.p512.h6.wd.static.ts"], dka_zero_decay=True))   # no decay (mu = 0 in every head), otherwise static.ts: is decay needed beyond the static head?
PRESETS.setdefault("D3.b1.lean.p512.h6.wd.static4.ts.nd", dict(PRESETS["D3.b1.lean.p512.h6.wd.static.ts.nd"], dka_static_heads=4))   # no decay, the 4 heads with no full rotation within L = 512 static: does seeing a full period suffice?
PRESETS.setdefault("D3.b1.lean.p512.h6.wd.static4.ts", dict(PRESETS["D3.b1.lean.p512.h6.wd"], dka_static_heads=4, dka_length_temper="static"))   # its pair with decay: the 4 heads static, the rotating heads keep the coupled decay
PRESETS.setdefault("D3.b1.lean.p512.h1.5.wd.static.ta", dict(PRESETS["D3.b1.lean.p512.h1.5.wd.static"], dka_length_temper="all"))   # Triton (per-row kappa, 2026-12-03)
PRESETS.setdefault("D3.b1.lean.p512.h6.wd.static.ta", dict(PRESETS["D3.b1.lean.p512.h6.wd.static.ts"], dka_length_temper="all",
                                                          dka_kernel="explicit"))   # DKA-C-S with every head tempered, explicit kernel: DKA-Clock (.clk) differs from it only by the clock
# Content-driven clock (dka/clock.py, added 2026-12-11): DKA-Clock = .static.ta with one clock per decaying head driving the
# decay and the rotation, explicit kernel (the fused kernels take one time per position, with no gradient); .win adds
# the window rule (k = 3, lambda = 1e-3)
PRESETS.setdefault("D3.b1.lean.p512.h6.wd.static.ta.clk", dict(PRESETS["D3.b1.lean.p512.h6.wd.static.ta"],
                                                             dka_clock="shared"))
PRESETS.setdefault("D3.b1.lean.p512.h6.wd.static.ta.clk.win", dict(PRESETS["D3.b1.lean.p512.h6.wd.static.ta.clk"],
                                                                 dka_clock_weight=1e-3, dka_clock_k=3.0))   # DKA-C-S with every head tempered (RoPE's ladder; as .h1.5.wd.static.ta on the compressed one, 2026-12-10)
for _tag, _f in (("h0.75", 0.125), ("h3", 0.5)):   # the horizon under the full recipe (added 2026-12-02)
    PRESETS.setdefault(f"D3.b1.lean.p512.{_tag}.gpt3", dict(PRESETS["D3.b1.lean.p512.h1.5.gpt3"], rope_base=1e4 * _f ** (8 / 7)))
PRESETS.setdefault("D3.b1.lean.p512.h6.tr", dict(PRESETS["D3.b1.lean.p512.h6"], dka_transition=True))   # + linear transition Phi(1/L) after the update
PRESETS.setdefault("D3.b1.lean.p512.h6.wd.fe", dict(PRESETS["D3.b1.lean.p512.h6.wd"], dka_kernel="explicit", dka_far_evidence=True))   # .wd + far-field bound S_eff = S / (1 + v_inf T), explicit path

# Learned-decay diagnostics (D3.b1.r1e4.lmu went NaN by step 99): 5000 steps on the full run's schedule, logging the
# decay and gradient norms every step and dumping the state before the first non-finite step; .eager without
# torch.compile (inductor returned non-finite gradients for qk_norm / flat precision before), .lr01 with the decay at
# 0.1 x the learning rate (Adam moves each parameter by ~lr per step whatever its gradient, so clipping cannot slow it)
_DIAG = dict(PRESETS["D3.b1.r1e4.lmu"], train_stop_after=5000, train_diagnose=True)
PRESETS.setdefault("D3.b1.r1e4.lmu.diag", _DIAG)
PRESETS.setdefault("D3.b1.r1e4.lmu.diag.eager", dict(_DIAG, train_compile=False))
PRESETS.setdefault("D3.b1.r1e4.lmu.diag.lr01", dict(_DIAG, train_decay_lr_scale=0.1))

# The scale-up on PG-19: 12 layers x 768, 12 heads (152M, embedding tied to the output head; about 20 tokens per
# parameter for one pass), fused kernels (DKA-C:
# the lean variant, flat precision and the exponential weight, through dka/fused.py; the others: dka_kernel="flex") and
# bf16, micro-batches of 8192 tokens accumulated to 262k tokens per optimizer step, learning rate 6e-4, embedding
# init N(0, 0.02), one pass over PG-19 (3.07B tokens) in 10 parts: <base>.pg<1024|2048|4096>. The learning-rate check:
# <base>.pg<context>.lr<lr>, 300M tokens (a fixed subset of the pass) in 3 parts, same schedule shape
_PG = dict(d_e=768, d_k_total=768, d_v_total=768, n_heads=12, num_blocks=12, dka_kernel="flex", train_bf16=True,
           train_grad_accum=32, train_lr=6e-4, train_epochs=10, train_embed_init_std=0.02)
for _base in ("B1", "B2", "M3.b1.r1e4", "D3.b1.r1e4"):
    for _ctx in (1024, 2048, 4096):
        _pg = dict(PRESETS[_base], **_PG, seq_len=_ctx, train_batch_size=8192 // _ctx)
        if _base.startswith("D3"):     # DKA-C scales up as the lean variant, through its own fused kernel
            _pg.update(dka_flat_precision=True, use_robust_weight=False, dka_kernel="triton")
        PRESETS.setdefault(f"{_base}.pg{_ctx}", _pg)
        for _lr in (3e-4, 6e-4, 1.2e-3):
            PRESETS.setdefault(f"{_base}.pg{_ctx}.lr{_lr:g}", dict(_pg, train_lr=_lr, train_max_tokens=3e8,
                                                                    train_epochs=3))

# The 152M runs (decided 2026-11-23): RMSNorm and SwiGLU (the Llama layout) in place of LayerNorm and ReLU, training
# lengths 512-4096, DKA-C (lean, Triton) at the base rule h6 of the 20M sweep (decided 2026-11-25: slowest horizon
# 10^(7/2) L / 512 = 6.2 L, base = sc_base(1, 6.2 L, 12 heads)), RoPE at base 10^4, ALiBi: <B1|B2|D3.b1>.pp<L>, and
# the learning-rate check at 1024, .pp1024.lr<rate> (0.3B tokens). The learning-rate check keeps the base it started
# with, 10^4 (L / 1024)^(8/7): meant as h3, but the exponent 8/7 is for 8 heads, so with 12 heads it gives 4.5-4.8 L.
# Decided 2026-11-26: the full runs (not the learning-rate check) also follow the GPT-3 recipe: AdamW, betas (0.9, 0.95),
# weight decay 0.1 on matrices and embeddings, and no extra d->d maps around the blocks (io_projections). The 20M
# models keep Adam and the maps, as in the ablations.
_PP = dict(norm_type="rms", ffn_type="swiglu")
_PP_RECIPE = dict(train_weight_decay=0.1, train_betas=(0.9, 0.95), io_projections=False)
for _base, _key in (("B1", "B1"), ("B2", "B2"), ("D3.b1.r1e4", "D3.b1")):
    for _ctx in (512, 1024, 2048, 4096):
        _pg = dict(PRESETS[_base], **_PG, **_PP, seq_len=_ctx, train_batch_size=8192 // _ctx)
        _lr_base = {}
        if _base.startswith("D3"):
            _pg.update(dka_flat_precision=True, use_robust_weight=False, dka_kernel="triton",
                       rope_base=sc_base(1.0, 10 ** 3.5 * _ctx / 512, n_heads=_PG["n_heads"]))
            _lr_base = dict(rope_base=1e4 * (_ctx / 1024) ** (8 / 7))
            # decided 2026-12-02: the full runs at h1.5 (slowest horizon 1.5 L), which extrapolates under weight decay
            # at 20M where h6 fails; .h6 keeps the earlier base (the D3.b1.pp512 run of 2026-11-26)
            PRESETS.setdefault(f"{_key}.pp{_ctx}.h6", dict(_pg, **_PP_RECIPE))
            _h15 = dict(rope_base=sc_base(1.0, 0.25 * 10 ** 3.5 * _ctx / 512, n_heads=_PG["n_heads"]),
                        dka_step_gain=True, dka_lean_params=True)   # alpha_h on dV (weight decay); only live scalars
            PRESETS.setdefault(f"{_key}.pp{_ctx}", dict(_pg, **_PP_RECIPE, **_h15))
        else:
            PRESETS.setdefault(f"{_key}.pp{_ctx}", dict(_pg, **_PP_RECIPE))
        for _lr in (3e-4, 6e-4, 1.2e-3):
            PRESETS.setdefault(f"{_key}.pp{_ctx}.lr{_lr:g}", dict(_pg, **_lr_base, train_lr=_lr,
                                                                  train_max_tokens=3e8, train_epochs=3))

# No lift (decided 2026-12-03): every model with d -> d projections, heads of standard width (DKA-C and RFA read a
# head's d channels as d / 2 complex coordinates, one frequency each, no (+omega, -omega) duplicate): 124M instead of
# 152M at 12 x 768. .nl at 20M (17.6M, the full recipe as .gpt3) and at scale; DKA-C-S (.S): RoPE base 10^4 with every
# head whose horizon base^((H - 1 - j) / H) exceeds L static and tempered in the static heads (the default), 2 at 20M
# / 512 and 3 / 2 / 2 / 1 at scale at 512 / 1024 / 2048 / 4096. RFA (M3.b1) at 20M at DKA-C's h1.5 spectrum.
_n_static = lambda H, L: sum(1e4 ** ((H - 1 - j) / H) > L for j in range(H))
for _key in ("B1.p512", "B2.p512", "D3.b1.lean.p512.h1.5"):
    PRESETS.setdefault(f"{_key}.nl", dict(PRESETS[f"{_key}.gpt3"], no_lift=True))
# Which part of the .gpt3 recipe costs RoPE ~8 ppl at 20M (added 2026-12-09)? .wd.nl = weight decay + no lift only
# (LayerNorm, ReLU, betas 0.9 / 0.999, io projections, embedding init N(0, 1)); each ablation adds back one change
PRESETS.setdefault("B1.p512.wd.nl", dict(PRESETS["B1.p512.wd"], no_lift=True))
PRESETS.setdefault("B1.p512.wd.nl.b95", dict(PRESETS["B1.p512.wd.nl"], train_betas=(0.9, 0.95)))
PRESETS.setdefault("B1.p512.wd.nl.noio", dict(PRESETS["B1.p512.wd.nl"], io_projections=False))
PRESETS.setdefault("B1.p512.wd.nl.emb02", dict(PRESETS["B1.p512.wd.nl"], train_embed_init_std=0.02))
# The direct comparison with the standard 19.4M WikiText-103 models (added 2026-12-03): RoPE, ALiBi, DKA-C, RFA of the
# extrapolation table with only no_lift (d -> d projections, one frequency per coordinate), everything else as there;
# DKA-C-S is DKA-C with its 2 heads of horizon > 512 static and tempered (no lifted counterpart).
for _key in ("B1", "B2", "D3.b1.r1e4", "M3.b1.r1e4"):
    PRESETS.setdefault(f"{_key}.nl", dict(PRESETS[_key], no_lift=True))
PRESETS.setdefault("D3.b1.r1e4.S.nl", dict(PRESETS["D3.b1.r1e4.nl"], dka_static_heads=_n_static(8, 512)))
# Static heads x decay on the standard 19.4M setup (WikiText-103, the extrapolation-table DKA-C, lifted; added
# 2026-12-04): the n slowest heads static (heads 0..n-1, mu = sigma^2 = 0, omega = 0; 4 = every head with no full
# rotation within L = 512),
# tempered in the static heads only (the default); .nd: pure rotation in the other heads (no decay and no forcing:
# Sigma_n = eta^2 at every lag), the static heads as in S<n>. n = 0: D3.b1.r1e4 and D3.b1.r1e4.S0.nd (unlike .mu0,
# which keeps the forcing, so Sigma_n grows with lag).
PRESETS.setdefault("D3.b1.r1e4.S0.nd", dict(PRESETS["D3.b1.r1e4"], dka_zero_decay=True, dka_pure_rotation=True))
for _n in (1, 2, 4):
    PRESETS.setdefault(f"D3.b1.r1e4.S{_n}", dict(PRESETS["D3.b1.r1e4"], dka_static_heads=_n))
    PRESETS.setdefault(f"D3.b1.r1e4.S{_n}.nd", dict(PRESETS[f"D3.b1.r1e4.S{_n}"], dka_zero_decay=True,
                                                   dka_pure_rotation=True))
    if _n <= 2:   # Brownian static heads: they keep their coupled forcing, Sigma_n = eta^2 + sigma^2 dt
        PRESETS.setdefault(f"D3.b1.r1e4.S{_n}.br", dict(PRESETS[f"D3.b1.r1e4.S{_n}"], dka_brownian_static=True))
PRESETS.setdefault("D3.b1.r1e4.trans",dict(PRESETS["D3.b1.r1e4"], dka_transition=True))   # superseded by .trans.paper: dt free in sign, FFN unscaled (not the paper's form)
PRESETS.setdefault("D3.b1.r1e4.trans.paper", dict(PRESETS["D3.b1.r1e4.trans"], dka_transition_paper=True))   # the Polar paper's linear transition: Phi(dt) on the output, dt = softplus > 0 per layer (init 1 / L), FFN scaled by dt
PRESETS.setdefault("D3.b1.lean.p512.S.nl", dict(PRESETS["D3.b1.lean.p512.h1.5.nl"], rope_base=1e4,
                                                dka_static_heads=_n_static(8, 512)))
PRESETS.setdefault("M3.b1.p512.nl", dict(PRESETS["M3.b1.r1e4"], **_PGS, **_PP, **_PP_RECIPE, dka_kernel="flex",
                                         seq_len=512, train_batch_size=16, train_embed_init_std=0.02, no_lift=True,
                                         rope_base=PRESETS["D3.b1.lean.p512.h1.5"]["rope_base"]))
for _ctx in (512, 1024, 2048, 4096):
    for _key in ("B1", "B2", "D3.b1"):
        PRESETS.setdefault(f"{_key}.pp{_ctx}.nl", dict(PRESETS[f"{_key}.pp{_ctx}"], no_lift=True))
    PRESETS.setdefault(f"D3.b1.S.pp{_ctx}.nl", dict(PRESETS[f"D3.b1.pp{_ctx}.nl"], rope_base=1e4,
                                                    dka_static_heads=1))
# 1 static head at every length (2026-12-10), not the rule's 3 / 2 / 2 / 1: at 20M / 512 the second static head (horizon
# 1000 = 1.95 L) cost 1.7 ppl at 32k (static2.ts vs static.ts). S2 at 1024 keeps the rule's 2 (the 2154 = 2.1 L head).
# RoPE + ALiBi (standard spectrum and slopes, as B2.rope on WikiText-103), the main baseline from 2026-12-13: at 20M on
# PG-19 with weight decay (as B2.p512.wd) and at 124M (as B2.pp<L>.nl), plus the 0.3B-token recipe checks at 1024
PRESETS.setdefault("B2.rope.p512.wd", dict(PRESETS["B2.p512.wd"], use_rope=True))
for _ctx in (1024, 2048, 4096):
    PRESETS.setdefault(f"B2.rope.pp{_ctx}.nl", dict(PRESETS[f"B2.pp{_ctx}.nl"], use_rope=True))
for _key in ("B2.rope.pp1024.nl", "D3.b1.pp1024.nl"):
    PRESETS.setdefault(f"{_key}.short", dict(PRESETS[_key], train_max_tokens=3e8, train_epochs=3))
# ALiBi-S at 124M / 1024 (added 2026-12-13), the main table's fifth baseline: one static head (its slowest, slope 0),
# tempered as DKA-C-S, the only change from B2.pp1024.nl (as B2.p512.wd.static.ts at 20M)
PRESETS.setdefault("B2.pp1024.nl.static.ts", dict(PRESETS["B2.pp1024.nl"], baseline_static_heads=1,
                                                  baseline_length_temper=True))
PRESETS.setdefault("D3.b1.S2.pp1024.nl", dict(PRESETS["D3.b1.S.pp1024.nl"],
                                              dka_static_heads=_n_static(_PG["n_heads"], 1024)))
# Short checks of the 124M recipe before the full runs (added 2026-12-13): 0.3B tokens over 3 epochs as the .lr checks,
# DKA-C-S (never trained at scale) at the shared learning rate 6e-4, and no-lift RoPE as the reference
for _key in ("B1.pp1024.nl", "D3.b1.S.pp1024.nl"):
    PRESETS.setdefault(f"{_key}.short", dict(PRESETS[_key], train_max_tokens=3e8, train_epochs=3))
# RFA at scale (added 2026-12-08), the third baseline of the main table at 1024: the recipe of the 124M runs, at the
# h1.5 spectrum of D3.b1.pp1024 (as M3.b1.p512.nl at 20M)
PRESETS.setdefault("M3.b1.pp1024.nl", dict(PRESETS["M3.b1.r1e4"], **_PG, **_PP, **_PP_RECIPE, seq_len=1024,
                                           train_batch_size=8, no_lift=True,
                                           rope_base=PRESETS["D3.b1.pp1024"]["rope_base"]))


# Tracking drifting values (added 2026-12-14; dka/training/tracking.py, the paper's tab:tracking): <model>.trk, the
# 19.4M presets' attention at 1 block x 128 (8 heads), trained at 512 on fresh sequences, 3 seeds each, tested at 512
# and 2048. DKA (lean, fused kernel) and its frozen-variance variant; DKA-C as its lean twin (the same weight, flat
# precision and exponential, so that only the pooling differs); stick-breaking as published, + remainder bias and
# group norm, + RoPE, + DKA's update; RoPE + ALiBi.
PRESETS.setdefault("K3.lean.F", dict(PRESETS["K3.lean"], dka_variance="frozen"))     # lean DKA, frozen variance
# Ablation C3 (added 2026-12-17): lean DKA with content-dependent measurement noise, eta_j^2 = e^-5 eta_0^2 +
# softplus(w . z_j + b) from the key's token (starts at eta^2); K3.lean.etaj explicit, K3.lean.tr.etaj the fused kernel
PRESETS.setdefault("K3.lean.etaj", dict(PRESETS["K3.lean"], dka_key_noise="token"))
PRESETS.setdefault("K3.lean.tr.etaj", dict(PRESETS["K3.lean.tr"], dka_key_noise="token"))
_TRK = dict(task="tracking", num_blocks=1, d_e=128, d_k_total=128, d_v_total=128, n_heads=8, seq_len=512,
            train_batch_size=32, train_lr=1e-3, track_steps=8000, track_seeds=(2025, 2026, 2027),
            track_eval_lengths=(512, 2048), track_eval_seqs=(512, 128), track_eval_batch=(32, 2))
for _base in ("K3.lean.tr", "K3.lean.F", "K3.lean.etaj", "D3.b1.r1e4.lean", "B11", "B11.rbgn", "B11.rope", "B11.upd",
              "B2.rope"):
    PRESETS.setdefault(f"{_base}.trk", dict(PRESETS[_base], **_TRK))
# Pilot of harder task settings (2026-12-14; the first task left every model within 5% of the oracle): bursty reports
# (active spells of 32 positions, idle ones of 256 at 2% of the rate), alone, with noise variance 1 and drift time 512,
# and with drift time 256; 1 seed, 3000 steps. <base>.trkp.<setting>
_TRK_PILOT = {"burst": dict(burst_len=32.0), "burst.n1c512": dict(burst_len=32.0, obs_var=1.0, corr_time=512.0),
              "burst.c256": dict(burst_len=32.0, corr_time=256.0)}
for _base in ("K3.lean.tr", "K3.lean.F", "B11", "B2.rope"):
    for _name, _task in _TRK_PILOT.items():
        PRESETS.setdefault(f"{_base}.trkp.{_name}", dict(PRESETS[_base], **dict(
            _TRK, track_task=_task, track_steps=3000, track_seeds=(2025,), track_eval_seqs=(256, 64))))
# PhysioNet 2012 forecasting (added 2026-12-15; dka/training/physionet.py, t-PatchGNN's protocol): <model>.p12, the
# 19.4M presets' attention at 2 blocks x 128 (8 heads), batch 32, lr 1e-3, early stopping on validation MSE (patience
# 10), seeds 1-5 as t-PatchGNN; measurement times (units of 6 min) as t_measure in every model. .p12p = 1-seed pilot
_P12 = dict(task="physionet", num_blocks=2, d_e=128, d_k_total=128, d_v_total=128, n_heads=8, train_batch_size=32,
            train_lr=1e-3, p12_seeds=(1, 2, 3, 4, 5), p12_patience=10, p12_max_epochs=200, p12_eval_batch=16)
for _base in ("K3.lean.tr", "K3.lean.tr.etaj", "K3.lean.F", "D3.b1.r1e4.lean.tr", "B2.rope", "B1", "B11", "B11.rope"):
    PRESETS.setdefault(f"{_base}.p12", dict(PRESETS[_base], **_P12))
    PRESETS.setdefault(f"{_base}.p12p", dict(PRESETS[_base], **dict(_P12, p12_seeds=(1,))))

# The harder task chosen from the pilot (bursty reports; the gaps to the oracle about doubled for stick-breaking, the
# noisier or faster-drifting settings narrowed them): <base>.trk2, otherwise as .trk
for _base in ("K3.lean.tr", "K3.lean.F", "K3.lean.etaj", "D3.b1.r1e4.lean", "B11", "B11.rbgn", "B11.rope", "B11.upd",
              "B2.rope"):
    PRESETS.setdefault(f"{_base}.trk2", dict(PRESETS[_base], **dict(_TRK, track_task=_TRK_PILOT["burst"])))

# The reference DKA (K3.ref) and DKA-C (D3.ref) of the paper's small-scale studies (Appendix "Reference and Full
# Models"): the rare-relevance weight with the background, the lag-dependent variance, a fixed observation model and a
# learned value-rotation rate per head, on the fused kernels. Ablations A2 (.nobg: the Welsch weight, no background;
# explicit kernel), A10 (.full: sigmoid relevance, prior per query, learned gain and noise) and A22 (K3.ref.frz:
# DKA's frozen variance; explicit kernel)
for _key, _base in (("K3.ref", "K3"), ("D3.ref", "D3.b1.r1e4")):
    _ref = dict(PRESETS[_base], use_robust_weight=False, dka_weight="rare_relevance", dka_learn_value_rotation=True,
                dka_kernel="triton", dka_step_gain=True)   # a learned step alpha_h per head (since 2026-12-21)
    PRESETS.setdefault(_key, _ref)
    PRESETS.setdefault(f"{_key}.nobg", dict(_ref, dka_weight="robust", dka_kernel="explicit"))
    PRESETS.setdefault(f"{_key}.full", dict(_ref, dka_weight="relevance", dka_relevance_prior="query",
                                            dka_obs_gain="free", dka_key_noise="token"))
PRESETS.setdefault("K3.ref.frz", dict(PRESETS["K3.ref"], dka_variance="frozen", dka_kernel="explicit"))
# The stick-breaking ladder (paper, Appendix "Stick-Breaking Ladder"; added 2026-12-19): K3.ref.sbl<k> takes the first k
# steps from the reference DKA to stick-breaking attention, cumulatively, on the explicit kernel: 1 constant filter
# variance (K = sigmoid(zeta + l)), 2 dot-product logit (no background, norm terms or lag-dependent test), 3 the filter's
# mean as the output (no null slot, proximal step or step alpha_h; stick-breaking with DKA's decay and rotation), 4 no rotation,
# 5 no decay, 6 the query's own key excluded (stick-breaking attention, with DKA's per-head zeta_h and beta_h)
_SB_LADDER = (dict(dka_variance="constant"), dict(dka_weight="dot"), dict(dka_output="filter_mean", dka_step_gain=False),
              dict(zero_rotations=True), dict(dka_zero_decay=True), dict(dka_exclude_current=True))
_step = dict(PRESETS["K3.ref"], dka_kernel="explicit")
for _k, _change in enumerate(_SB_LADDER, 1):
    _step = dict(_step, **_change)
    PRESETS.setdefault(f"K3.ref.sbl{_k}", _step)
_SBL_MODELS = tuple(f"K3.ref.sbl{_k}" for _k in range(1, len(_SB_LADDER) + 1))

# The synthetic tasks (Appendix "Synthetic Tasks") for every model of their table: S1 .trk2 (labeled tracking, bursty),
# S2 .ovw (frequency against recency: bursts of correlated reports against single newer ones), S3 .trk3 (S1 in
# continuous time: Poisson arrivals, the times given to every model); .thr.k<K>.s<sep> (unlabeled threads: K = 4 or 16
# threads in R^8, separation v_inf / eta^2 = 4, 1 or 0.5) was the first S2, dropped from the paper 2026-12-19
_SYN_MODELS = ("K3.ref", "K3.ref.nobg", "K3.ref.frz", "K3.ref.full", "D3.ref", "D3.ref.nobg", "D3.ref.full",
               "B11", "B11.rbgn", "B11.rope", "B11.upd", "B2.rope", "B1", "B2")
# Since 2026-12-19 every paper task uses the small language models' layout (_ARCH: no lift, RMSNorm, SwiGLU, no
# input / output projections; no weight decay, as the task trainers' Adam); the S1 / S3 runs before that (lifted,
# LayerNorm, ReLU) are in C:/dka_runs/archive_lifted_synthetic_2026-12-19. These presets are assigned, not
# setdefault, so they replace the older .trk2 of the stick-breaking models above
_ARCH = dict(no_lift=True, norm_type="rms", ffn_type="swiglu", io_projections=False)
_TRK3 = dict(_TRK, **_ARCH, track_task=dict(_TRK_PILOT["burst"], irregular=True))
_SEPARATION = {"s4": 0.25, "s1": 1.0, "s05": 2.0}                     # obs_var = 1 / separation
for _base in _SYN_MODELS + _SBL_MODELS:
    PRESETS[f"{_base}.trk2"] = dict(PRESETS[_base], **dict(_TRK, **_ARCH, track_task=_TRK_PILOT["burst"]))
    PRESETS[f"{_base}.trk3"] = dict(PRESETS[_base], **_TRK3)
    PRESETS[f"{_base}.ovw"] = dict(PRESETS[_base], **dict(_TRK, **_ARCH, track_kind="overwrite", track_task={}))
    for _k in (4, 16):
        for _s, _obs in _SEPARATION.items():
            PRESETS.setdefault(f"{_base}.thr.k{_k}.{_s}", dict(PRESETS[_base], **dict(
                _TRK, track_kind="threads", track_task=dict(n_threads=_k, obs_var=_obs))))
# State tracking with discrete answers (dka/training/state_tasks.py; run with train_lm --dataset state), width 128,
# 8 heads, as the synthetic tasks. <model>.a5.d<k>: the A5 word problem with k blocks, trained at 64 tokens, tested at
# 64 and 256 (the minimum depth that solves a length, as in KLA's Figure 1). <model>.pi: proactive interference (PI-LLM)
# with 16 keys and 64 values, one block, trained at 1-32 updates per key (up to 528 tokens), tested at 1-128 (2064)
_STATE_MODELS = ("K3.ref", "K3.ref.frz", "D3.ref", "B11", "B11.rope", "B2.rope", "B1", "B2")
_STATE = dict(_TRK, **_ARCH, task="state", train_lr=1e-3, state_seeds=(2025, 2026, 2027))
for _base in _STATE_MODELS + _SBL_MODELS:
    for _depth in (1, 2, 3, 4):
        PRESETS.setdefault(f"{_base}.a5.d{_depth}", dict(PRESETS[_base], **dict(
            _STATE, state_kind="a5", num_blocks=_depth, seq_len=64, train_batch_size=64, state_steps=15000,
            state_eval_lengths=(64, 256), state_eval_seqs=(1024, 256), state_eval_batch=64)))
    PRESETS.setdefault(f"{_base}.pi", dict(PRESETS[_base], **dict(
        _STATE, state_kind="pi", train_batch_size=32, state_steps=8000,
        state_eval_updates=(1, 2, 4, 8, 16, 32, 64, 128), state_eval_seqs=256, state_eval_batch=8)))
# The small-scale language models of the paper (Appendix "Small Models"): 17.6M, 6 x 256, 8 heads of 32 channels (no
# lift), RMSNorm and SwiGLU (672), PG-19 (1.76B tokens of a fixed random subset, one pass in 15 parts), 16 x 512, bf16,
# AdamW (0.9, 0.999) with weight decay 0.1 on matrices and embeddings (not biases, norms or per-head scalars), peak
# lr 1e-3 (since 2026-12-20, the user: one recipe at both scales; decay also removes the large key norms that once
# kept far keys out by accident). Every DKA and DKA-C horizon is capped at 1.5 L (_CAP: a decay floor 1 / (1.5 L);
# heads 0 and 1, 3162 and 1000 tokens, become 768; the rotations keep RoPE's base): composite pooling counts every
# key within a horizon, so a head slower than L sees far more keys at test than in training (the uncapped D3.ref.sm
# without decay: 27.6 at 512, 52 at 8192). <model>.sm: B1 RoPE, B2 ALiBi, B3 RoPE + ALiBi (B2.rope), B11
# stick-breaking, D3.ref.sm (reference DKA-C) and K3.ref.sm (reference DKA); <ref>.A<n>: the ablations A1-A22 of
# Table "ablation" (A2, A3, A5, A13, A14, A18 and A22 on the explicit kernel, the rest fused). train_lm --dataset pg19.
_SM = dict(_PGS, seq_len=512, train_batch_size=16, norm_type="rms", ffn_type="swiglu", io_projections=False,
           train_embed_init_std=0.02, no_lift=True, train_weight_decay=0.1, train_betas=(0.9, 0.999))
_CAP = dict(dka_decay_floor=1 / (1.5 * 512))
# Exact DKA caps at 1 L (2026-12-21, the user; K3.ref.sm.h1 flat to 32768 tokens, 26.02, where the 1.5 L cap drifts to
# 28.76; DKA-C at 1 L drifts more, so it keeps 1.5 L). Runs of K3.ref.sm* and K3.ref.sbl<k>.sm dated before this used
# 1.5 L (now K3.ref.sm.h15)
_CAP_DKA = dict(dka_decay_floor=1 / 512)
for _key, _base in (("B1", "B1"), ("B2", "B2"), ("B2.rope", "B2.rope")):
    PRESETS.setdefault(f"{_key}.sm", dict(PRESETS[_base], **_SM, dka_kernel="flex"))
PRESETS.setdefault("B11.sm", dict(PRESETS["B11"], **_SM))    # stick-breaking as published (explicit): the ladder's end
for _key in ("D3.ref", "K3.ref") + _SBL_MODELS:              # the ladder's rungs without decay (5, 6) take no cap
    _cap = {} if PRESETS[_key].get("dka_zero_decay") else _CAP if _key == "D3.ref" else _CAP_DKA
    PRESETS.setdefault(f"{_key}.sm", dict(PRESETS[_key], **_SM, **_cap))
_EXPL = dict(dka_kernel="explicit")
# The paper's numbers for these ablations of the old reference (2026-12-23 numbering, in the order of Table "ablation";
# A9, the gain with tied noise, was cut); the presets keep their A names.
# 2026-12-25: the gain ablations (A7, A8, A10) were cut and the rest renumbered
PAPER_M = {"A1": "M1", "A3": "M2", "A4": "M3", "A6": "M4", "A23": "M5", "A15": "M7", "A17": "M8", "A20": "M9",
           "A18": "M11", "A22": "M12", "A2": "M13", "A5": "M14", "A14": "M15", "A11": "M16", "A12": "M17", "A13": "M18",
           "A16": "M19", "A19": "M20"}
_ABL = {
    "A1": dict(dka_weight="relevance"),                                         # sigmoid relevance
    "A2": dict(dka_weight="robust", **_EXPL),                                   # no background (Welsch)
    "A3": dict(use_robust_weight=True, **_EXPL),                                # Student-t relevance (rare limit)
    "A4": dict(dka_relevance_prior="query"),                                    # prior per query
    "A5": dict(dka_flat_precision=True, **_EXPL),                               # flat variance
    "A6": dict(dka_key_noise="token"),                                          # learned noise
    "A7": dict(dka_obs_gain="free"),                                            # learned gain
    "A8": dict(dka_obs_gain="free", dka_key_noise="token"),                     # learned gain and noise
    "A9": dict(dka_obs_gain="tied"),                                            # learned gain, tied noise
    "A10": dict(dka_weight="relevance", dka_relevance_prior="query", dka_obs_gain="free",
                dka_key_noise="token"),                                         # the full model
    "A11": dict(dka_prior="none"),                                              # no null slot
    "A12": dict(dka_output="estimate"),                                         # estimate output
    "A13": dict(dka_plain_values=True, **_EXPL),                                # values as in softmax
    "A14": dict(dka_residual="dot", **_EXPL),                                   # cross-term score
    "A15": dict(dka_learn_value_rotation=False),                                # full value rotation (rate 1)
    "A16": dict(dka_learn_value_rotation=False, rotate_values=False),           # no value rotation
    "A17": dict(zero_rotations=True),                                           # no rotations
    "A18": dict(dka_weight="robust", dka_zero_decay=True, dka_decay_floor=None, **_EXPL),   # zero decay (Welsch weight)
    "A19": dict(use_SC_RoPE=False, dka_decay_init="alibi"),                     # ALiBi's decays, RoPE's full spectrum
    "A20": dict(dka_learn_decay=True),                                          # learned decay
}
for _name, _change in _ABL.items():
    PRESETS.setdefault(f"D3.ref.sm.{_name}", dict(PRESETS["D3.ref.sm"], **_change))
for _name in ("A2", "A5", "A8", "A10", "A11"):                                # DKA's critical subset (A14: DKA-C only)
    PRESETS.setdefault(f"K3.ref.sm.{_name}", dict(PRESETS["K3.ref.sm"], **_ABL[_name]))
PRESETS.setdefault("K3.ref.sm.A22", dict(PRESETS["K3.ref.sm"], dka_variance="frozen", **_EXPL))   # frozen variance
PRESETS.setdefault("B2.rope.sm.A21", dict(PRESETS["B2.rope.sm"], baseline_output="innovation",
                                          baseline_null=True))                 # RoPE + ALiBi, innovation, null slot
# Horizon sweep (2026-12-20; under the recipe above): the cap is the reference's; .nocap restores RoPE's ladder at b = 1
# (slowest 3162 = 6.2 L), .h3 caps at 3 L (head 0 -> 1536), .b05 lowers the damping b to 1/2 with no cap (every horizon
# doubled, 6325 = 12.4 L; the rotations unchanged). Exact DKA does not overcount correlated keys, so it may extrapolate
# without the cap where DKA-C cannot
for _key in ("D3.ref.sm", "K3.ref.sm"):
    PRESETS.setdefault(f"{_key}.nocap", dict(PRESETS[_key], dka_decay_floor=None))
    PRESETS.setdefault(f"{_key}.h3", dict(PRESETS[_key], dka_decay_floor=1 / (3 * 512)))
    PRESETS.setdefault(f"{_key}.b05", dict(PRESETS[_key], dka_decay_floor=None, damping=0.5))
    PRESETS.setdefault(f"{_key}.h1", dict(PRESETS[_key], dka_decay_floor=1 / 512))         # cap at 1 L (2026-12-20)
    PRESETS.setdefault(f"{_key}.h15", dict(PRESETS[_key], dka_decay_floor=1 / (1.5 * 512)))   # cap at 1.5 L
    # cap at L / 2 (2026-12-23): can the decay alone keep DKA-C's far keys out? At L / 2 a key at lag L has E = e^-2,
    # so training sees most of the decayed regime that a 1.5 L cap (E >= 0.51 within L) never reaches
    PRESETS.setdefault(f"{_key}.h05", dict(PRESETS[_key], dka_decay_floor=1 / (0.5 * 512)))
# Windowed exact DKA (2026-12-21): keys older than 5 horizons unobserved (the fused kernel skips them); K3.ref.sm.win
# against K3.ref.sm decides whether the small runs switch to it (windows 3840, 3840, 1580, 500, 160, 50, 15, 5 tokens)
PRESETS.setdefault("K3.ref.sm.win", dict(PRESETS["K3.ref.sm"], dka_window=True))
# Windows capped at the training length (2026-12-21; to run if the 1 L horizon cap does not stop the drift beyond L):
# W_h = min(5 / mu_h, L) with L the preset's training length ("L"), a sliding window for the slow heads, so no row sees
# more keys at test than in training
for _key in ("D3.ref.sm", "K3.ref.sm"):
    PRESETS.setdefault(f"{_key}.wcap", dict(PRESETS[_key], dka_window=True, dka_window_cap="L"))
# The content-dependent step (2026-12-21): alpha_i = softplus(w_h . z_i + b_h) per query on the update, in place of a
# per-head constant (A23)
for _key in ("D3.ref.sm", "K3.ref.sm"):
    PRESETS.setdefault(f"{_key}.A23", dict(PRESETS[_key], dka_token_step=True, dka_step_gain=False))
# RoPE + ALiBi with DKA's components, one at a time (2026-12-21; as the old WikiText table did for RoPE): .I the
# innovation output with a learned step alpha_h per head, .I.null plus a null slot of learned weight per head (the
# current value V_i), .I.nullq the null slot's weight per query instead, .I.null.gate a content-dependent step alpha_i
# per query in place of alpha_h, .kbias a learned bias per key (the standard output). Explicit kernel for the per-token
# terms (nullq, gate, kbias)
_R = PRESETS["B2.rope.sm"]
PRESETS.setdefault("B2.rope.sm.I", dict(_R, baseline_output="innovation", baseline_step_gain=True))
PRESETS.setdefault("B2.rope.sm.I.null", dict(PRESETS["B2.rope.sm.I"], baseline_null=True))
PRESETS.setdefault("B2.rope.sm.I.nullq", dict(PRESETS["B2.rope.sm.I"], baseline_null_query=True, dka_kernel="explicit"))
PRESETS.setdefault("B2.rope.sm.I.null.gate", dict(PRESETS["B2.rope.sm.I.null"], baseline_step_gain=False,
                                                  baseline_gate=True, dka_kernel="explicit"))
PRESETS.setdefault("B2.rope.sm.kbias", dict(_R, baseline_key_bias=True, dka_kernel="explicit"))
# The standard output with a learned step alpha_h per head (no weight decay, as DKA's): weight decay otherwise prices
# a head's gain through W_v and W_o; the control for DKA's alpha_h (2026-12-21)
PRESETS.setdefault("B2.rope.sm.a", dict(_R, baseline_step_gain=True))
# Length tempering for DKA-C (2026-12-20): the capped reference drifts up beyond 2048 (25.8 -> 27.2 at 8192) while its
# flat-variance ablation (A5) does not; composite pooling still counts about twice as many keys per capped head at
# test. .ta tempers every head, beta_h(i) = beta_h + softplus(s_h) log m_eff,i with m_eff,i = sum_j E_ij (the
# composite-likelihood adjustment of the count; explicit kernel)
PRESETS.setdefault("D3.ref.sm.ta", dict(PRESETS["D3.ref.sm"], dka_length_temper="all", dka_kernel="explicit"))
# K3.ref.sm's loss turned non-finite near step 3200 of 214k (2026-12-19, after a healthy start; then without weight decay
# or cap): replay that setup with the diagnosis on (the state before the first non-finite loss or gradient and its batch
# go to diagnose_dump.pt)
PRESETS.setdefault("K3.ref.sm.diag", dict(PRESETS["K3.ref.sm"], train_weight_decay=0.0, dka_decay_floor=None,
                                          train_diagnose=True, train_stop_after=3700))
# The seeds of Table "extrapolation": <model>.sm.s2026 and .s2027 (the .sm runs are seed 2025)
for _key in ("B1.sm", "B2.sm", "B2.rope.sm", "B11.sm", "D3.ref.sm", "K3.ref.sm"):
    for _seed in (2026, 2027):
        PRESETS.setdefault(f"{_key}.s{_seed}", dict(PRESETS[_key], train_seed=_seed))
# PhysioNet (Table "physionet") for the reference models, DKA's frozen-variance and full variants, and ALiBi
for _base in ("K3.ref", "D3.ref", "K3.ref.frz", "K3.ref.full", "B2"):
    PRESETS.setdefault(f"{_base}.p12", dict(PRESETS[_base], **_P12))
    PRESETS.setdefault(f"{_base}.p12p", dict(PRESETS[_base], **dict(_P12, p12_seeds=(1,))))

# PhysioNet next-measurement prediction (the paper's protocol since 2026-12-19; physionet.py p12_task="next"):
# <model>.pn (five seeds), .pnp (one). Sequences reach 3002 tokens, so the models whose attention is materialized (the
# baselines, which take the times on their explicit kernel, and DKA's frozen variance) accumulate the batch of 32
# stays over micro-batches of 4 (the same gradient)
_PN = dict(_P12, **_ARCH, p12_task="next")
# Does modelling the variance's growth with lag help where the task needs it? <ref>.flat: the test variance eta^2 at
# every lag (A5's change; explicit kernel), on S1-S3 and PhysioNet (2026-12-20)
for _key in ("D3.ref", "K3.ref"):
    PRESETS.setdefault(f"{_key}.flat", dict(PRESETS[_key], dka_flat_precision=True, dka_kernel="explicit"))
    for _t, _task in (("trk2", dict(_TRK, **_ARCH, track_task=_TRK_PILOT["burst"])), ("trk3", _TRK3),
                      ("ovw", dict(_TRK, **_ARCH, track_kind="overwrite", track_task={}))):
        PRESETS.setdefault(f"{_key}.flat.{_t}", dict(PRESETS[f"{_key}.flat"], **_task))
for _base in ("K3.ref", "D3.ref", "K3.ref.frz", "K3.ref.full", "B1", "B2", "B2.rope", "B11", "B11.rope", "D3.ref.flat",
              "K3.ref.flat"):
    _micro = {} if _base in ("K3.ref", "D3.ref", "K3.ref.full") else dict(p12_micro_batch=4)
    PRESETS.setdefault(f"{_base}.pn", dict(PRESETS[_base], **_PN, **_micro))
    PRESETS.setdefault(f"{_base}.pnp", dict(PRESETS[_base], **dict(_PN, p12_seeds=(1,)), **_micro))
# USHCN next measurement (2026-12-21; dka/training/ushcn.py; paper Appendix "USHCN"): the PhysioNet task and models on
# the GRU-ODE-Bayes release, times in days. <model>.us (five seeds), .usp (one)
_US = dict(_PN, p12_dataset="ushcn")
for _base in ("K3.ref", "D3.ref", "B1", "B2", "B2.rope", "B11"):
    PRESETS.setdefault(f"{_base}.us", dict(PRESETS[_base], **_US))
    PRESETS.setdefault(f"{_base}.usp", dict(PRESETS[_base], **dict(_US, p12_seeds=(1,))))

# ===================================================================================================================
# Persistent addressing, the paper's reference since 2026-12-23 (Appendices "Block-Diagonal Dynamics and Separate
# Projections" and "Reference and Full Models"; config.split_dynamics). The weight tests an address block with
# mu_a = sigma_a^2 = 0 (E_a = 1: the RoPE distance |K~_j - Q~_i|^2 at the flat variance eta_a^2) against the background
# N(0, v_inf,a + eta_a^2), v_inf,a and eta_a^2 learned per head; the pooling uses the value block (mu_v = mu_h from the
# spectrum, v_inf,v, eta_v^2, the null slot lambda = c_h / eta_v^2); both blocks parameterized by their stationary
# variances (use_ss_process_noise). Everything else is the old reference's (rare relevance, zeta_h, beta_h, alpha_h,
# learned value-rotation rate r_h, fused kernels; PG-19: horizon caps 1.5 L DKA-C, L DKA). <D3|K3>.pa (the tasks'
# base) and .pa.sm (PG-19); ablations .M<n> by the paper's numbers, which follow Table "ablation" (2026-12-23):
# M1-M3 the weight and prior, M4 the learned noise (one noise map shared by both blocks, eta_b,j^2 = eta_b^2 eta_j^2 /
# eta^2) and M5 the same under the sigmoid score (M1 + M4), M6-M7 the step per query alpha_i (content-dependent
# alpha_h), without and with M4's noise, M8 the value rotation, M9-M12 the decays and address dynamics, M13 DKA's frozen
# variance, M14-M21 the changes toward RoPE + ALiBi. Renumbered again 2026-12-25 (the user: the sigmoid score with
# eta_j after M4; once M1M4): M5-M20 -> M6-M21.
# 2026-12-25 (the user): the learned gain gamma_j (obs_gain; once M5-M7: gain, gain and noise, the full model M1 + M3 +
# M6) was cut -- dividing q, k, v by gamma_j destabilizes training (D3.pa.sm.M5 went non-finite) -- and the rest
# renumbered (old M8 -> M5, old M9-M22 -> M7-M20); the code keeps obs_gain, unused. Earlier, the gain with tied noise
# (obs_gain='tied') was cut
_PA = dict(dka_split_dynamics=True, use_ss_process_noise=True)
_PA_ABL = {
    "M1": dict(dka_weight="relevance"),                                         # sigmoid relevance (DKA-C)
    "M2": dict(use_robust_weight=True, **_EXPL),                                # Student-t relevance
    "M3": dict(dka_relevance_prior="query"),                                    # prior per query
    "M4": dict(dka_key_noise="token"),                                          # learned noise eta_j
    "M5": dict(dka_weight="relevance", dka_key_noise="token"),                  # sigmoid with eta_j (M1 + M4)
    "M6": dict(dka_token_step=True, dka_step_gain=False),                       # step per query alpha_i
    "M7": dict(dka_token_step=True, dka_step_gain=False, dka_key_noise="token"),   # alpha_i and eta_j (M4 + M6)
    "M8": dict(dka_learn_value_rotation=False),                                 # full value rotation (r_h = 1)
    "M9": dict(zero_rotations=True),                                            # no rotations
    "M10": dict(dka_learn_decay=True),                                           # learned value decay
    "M11": dict(dka_address_decay="shared", dka_address_lag_variance=False),    # direct key model (mu_a = mu_h)
    "M12": dict(dka_zero_decay=True, dka_decay_floor=None, **_EXPL),            # no value decay (Brownian)
    "M13": dict(dka_variance="frozen", **_EXPL),                                # frozen variance (DKA)
    "M14": dict(dka_background=False),                                          # no background (Welsch weight)
    "M15": dict(dka_flat_precision=True),                                       # flat value variance (DKA-C)
    "M16": dict(dka_residual="dot", **_EXPL),                                   # cross-term score
    "M17": dict(dka_prior="none"),                                              # no null slot
    "M18": dict(dka_output="estimate"),                                         # estimate output
    "M19": dict(dka_plain_values=True, **_EXPL),                                # values as in softmax
    "M20": dict(dka_learn_value_rotation=False, rotate_values=False),           # no value rotation
    "M21": dict(use_SC_RoPE=False, dka_decay_init="alibi"),                     # ALiBi's decays, full spectrum
}
_PA_DKAC = [m for m in _PA_ABL if m != "M13"]
_PA_DKA = ["M1", "M4", "M5", "M6", "M7", "M11", "M13", "M14", "M17"]   # the table's starred rows (M15: no DKA form)
_PA_TASK_ABL = ("M4", "M6", "M7", "M13", "M14")   # the ablations the task tables report (M4: content-dependent eta_j)
_PA_DKA_EXPL = {"M1": _EXPL, "M5": _EXPL}   # DKA's fused kernel has the rare limit only (M1, M5: the sigmoid score)
for _key, _ref, _cap in (("D3.pa", "D3.ref", _CAP), ("K3.pa", "K3.ref", _CAP_DKA)):
    PRESETS.setdefault(_key, dict(PRESETS[_ref], **_PA))
    PRESETS.setdefault(f"{_key}.sm", dict(PRESETS[_ref], **_SM, **_cap, **_PA))
    for _m in (_PA_DKAC if _key == "D3.pa" else _PA_DKA):
        _change = dict(_PA_ABL[_m], **(_PA_DKA_EXPL.get(_m, {}) if _key == "K3.pa" else {}))
        if _m in _PA_TASK_ABL:                                      # the tasks' models (S1-S5, PhysioNet)
            PRESETS.setdefault(f"{_key}.{_m}", dict(PRESETS[_key], **_change))
        PRESETS.setdefault(f"{_key}.sm.{_m}", dict(PRESETS[f"{_key}.sm"], **_change))
    for _seed in (2026, 2027):                                       # Table "extrapolation": seeds 2025-2027
        PRESETS.setdefault(f"{_key}.sm.s{_seed}", dict(PRESETS[f"{_key}.sm"], train_seed=_seed))
# K3.pa.sm.M17 (no null slot; then M18) went non-finite at step ~6860 of epoch 1 (2026-12-24): replay it with the
# diagnosis on
PRESETS.setdefault("K3.pa.sm.M17.diag", dict(PRESETS["K3.pa.sm.M17"], train_diagnose=True, train_stop_after=8000))
# DKA-C with the learned gain (the cut M5, run as D3.pa.sm.M5) went non-finite at step 10645 of epoch 1 (2026-12-25):
# replay it with the diagnosis on
PRESETS.setdefault("D3.pa.sm.gain.diag", dict(PRESETS["D3.pa.sm"], dka_obs_gain="free", train_diagnose=True,
                                               train_stop_after=11500))
# K3.pa.sm (seed 2025) and .s2026 had a transient loss excursion in epochs 10-11 that s2027 did not (2026-12-24), all
# on the fused kernel before 8842194: rerun both seeds on the fixed kernel, logging every step's gradient norm and
# keeping resumable checkpoints of epochs 9-11 to replay the excursion if it recurs
for _k in ("K3.pa.sm", "K3.pa.sm.s2026"):
    PRESETS.setdefault(f"{_k}.stall", dict(PRESETS[_k], train_log_grad_norm=True, train_keep_epochs=(9, 10, 11)))
# DKA-C capped at 1 L as DKA (2026-12-24, the user: one horizon rule for both; the 1.5 L cap was chosen on the old
# reference, before alpha_h and persistent addressing)
PRESETS.setdefault("D3.pa.sm.h1", dict(PRESETS["D3.pa.sm"], **_CAP_DKA))
# Static heads (2026-12-25, paper App. "Static Heads"): the heads whose coupled horizon exceeds L (the 6.2 L head, and
# the 1.95 L one) become static (mu = sigma^2 = 0, Omega = 0) instead of capped: .st1 / .st2 sharpened (length tempering
# in the static heads), .st2.sha every head sharpened (DKA-C), .st2.tmp tempered instead (the length prior). DKA's
# static heads run through DKA-C's kernel (dka_attention._static_split_update)
for _key in ("D3.pa.sm", "K3.pa.sm"):
    for _n in (1, 2):
        PRESETS.setdefault(f"{_key}.st{_n}", dict(PRESETS[_key], dka_static_heads=_n, dka_length_temper="static"))
    PRESETS.setdefault(f"{_key}.st2.tmp", dict(PRESETS[_key], dka_static_heads=2, dka_length_temper=None,
                                               dka_length_prior=True))
PRESETS.setdefault("D3.pa.sm.st2.sha", dict(PRESETS["D3.pa.sm"], dka_static_heads=2, dka_length_temper="all"))
# ... and the baselines with as many sharpened NoPE heads: ALiBi, RoPE + ALiBi, and coupled RoPE + ALiBi (B5: our
# spectrum split across heads, b = 1 as DKA-C's, linear-bias slopes 2 mu_h from mu_h = b omega_h,max, the decays floored
# at DKA-C's cap 1 / (1.5 L), so that with one static head its 1.95 L head is capped at 1.5 L as DKA-C's)
_B5_SM = dict(PRESETS["B2.rope.sm"], use_rope=False, use_alibi=False, use_sc_linear_bias=True, use_SC_RoPE=True,
              damping=1.0, baseline_decay_floor=_CAP["dka_decay_floor"])
for _n in (1, 2):
    for _name, _base in (("B2.sm", PRESETS["B2.sm"]), ("B2.rope.sm", PRESETS["B2.rope.sm"]), ("B5.sm", _B5_SM)):
        PRESETS.setdefault(f"{_name}.st{_n}", dict(_base, baseline_static_heads=_n, baseline_length_temper=True))
# The scaled references (2026-12-25, Table "lm"): 124M at 1024 tokens (D3.b1.pp1024.nl's architecture and recipe) with
# the small references' attention (persistent addressing, the rare relevance, stationary-variance parameters, learned
# value rotation; RoPE base 1e4, b = 1) and the horizon caps at L = 1024 (1.5 L DKA-C, L DKA)
_PA_ATTN = dict(dka_flat_precision=False, dka_lean_params=False, dka_learn_value_rotation=True,
                dka_split_dynamics=True, dka_weight="rare_relevance", use_ss_process_noise=True, rope_base=1e4)
PRESETS.setdefault("D3.pa.pp1024", dict(PRESETS["D3.b1.pp1024.nl"], **_PA_ATTN, dka_decay_floor=1 / (1.5 * 1024)))
PRESETS.setdefault("K3.pa.pp1024", dict(PRESETS["D3.b1.pp1024.nl"], **_PA_ATTN, dka_decay_floor=1 / 1024,
                                        **{k: v for k, v in PRESETS["K3.pa.sm"].items()
                                           if PRESETS["D3.pa.sm"].get(k) != v and k != "dka_decay_floor"}))
# DKA's efficient variants against per-token DKA (2026-12-25): tiled (tiles of 32 keys, App. "Tiled Filtering"), per-head
# windows of 5 horizons, and both; at 124M the tiled and windowed DKA
for _key in ("K3.pa.sm", "K3.pa.pp1024"):
    PRESETS.setdefault(f"{_key}.tile32.win", dict(PRESETS[_key], dka_tile=32, dka_window=True))
PRESETS.setdefault("K3.pa.sm.tile32", dict(PRESETS["K3.pa.sm"], dka_tile=32))
PRESETS.setdefault("K3.pa.sm.win", dict(PRESETS["K3.pa.sm"], dka_window=True))
PRESETS.setdefault("D3.pa.sm.win", dict(PRESETS["D3.pa.sm"], dka_window=True))   # DKA-C's windows, against D3.pa.sm
# Seeds of M4 (content-dependent eta_j; 2026-12-25: whether it becomes the reference, decided mainly by DKA)
for _key in ("D3.pa.sm.M4", "K3.pa.sm.M4"):
    for _seed in (2026, 2027):
        PRESETS.setdefault(f"{_key}.s{_seed}", dict(PRESETS[_key], train_seed=_seed))
# DKA capped at 1.5 L as DKA-C (2026-12-25: D3.pa.sm.h1 lost to 1.5 L; the L cap for DKA was chosen on the old reference)
PRESETS.setdefault("K3.pa.sm.h15", dict(PRESETS["K3.pa.sm"], **_CAP))
# Seeds of DKA at the cap 1.5 L (2026-12-25: L vs 1.5 L for DKA on the fixed kernel, three seeds each)
for _seed in (2026, 2027):
    PRESETS.setdefault(f"K3.pa.sm.h15.s{_seed}", dict(PRESETS["K3.pa.sm.h15"], train_seed=_seed))
# The stick-breaking ladder from the new reference DKA (K3.pa.sbl<k>, as K3.ref.sbl<k>; the dot logit takes the address
# block, zeta_h + beta_h 2 Re<Q~_i, K~_j> / (d eta_a^2) under persistent addressing)
_step = dict(PRESETS["K3.pa"], dka_kernel="explicit")
for _k, _change in enumerate(_SB_LADDER, 1):
    _step = dict(_step, **_change)
    PRESETS.setdefault(f"K3.pa.sbl{_k}", _step)
    PRESETS.setdefault(f"K3.pa.sbl{_k}.sm", dict(_step, **_SM, **({} if _step.get("dka_zero_decay") else _CAP_DKA)))
_PA_SBL = tuple(f"K3.pa.sbl{_k}" for _k in range(1, len(_SB_LADDER) + 1))
# The tasks for the new reference: S1 .trk2, S2 .ovw, S3 .trk3 (Table "synthetic": DKA, M14, M13; DKA-C, M14),
# S4 .pi and S5 .a5.d<k> (Table "state": DKA, M13, DKA-C), PhysioNet .pn (Table "physionet_full": DKA-C, DKA, M13)
# and USHCN .us (DKA-C, DKA); M4, M6, M7 (eta_j, alpha_i, both) on every task; the ladder's rungs on S1-S5 as before
_PA_OBS = tuple(f"{_k}.{_m}" for _k in ("K3.pa", "D3.pa") for _m in ("M4", "M6", "M7"))
_PA_SYN = ("K3.pa", "K3.pa.M14", "K3.pa.M13", "D3.pa", "D3.pa.M14") + _PA_OBS
for _base in _PA_SYN + _PA_SBL:
    PRESETS.setdefault(f"{_base}.trk2", dict(PRESETS[_base], **dict(_TRK, **_ARCH, track_task=_TRK_PILOT["burst"])))
    PRESETS.setdefault(f"{_base}.trk3", dict(PRESETS[_base], **_TRK3))
    PRESETS.setdefault(f"{_base}.ovw", dict(PRESETS[_base], **dict(_TRK, **_ARCH, track_kind="overwrite",
                                                                   track_task={})))
for _base in ("K3.pa", "K3.pa.M13", "D3.pa") + _PA_OBS + _PA_SBL:
    for _depth in (1, 2, 3, 4):
        PRESETS.setdefault(f"{_base}.a5.d{_depth}", dict(PRESETS[_base], **dict(
            _STATE, state_kind="a5", num_blocks=_depth, seq_len=64, train_batch_size=64, state_steps=15000,
            state_eval_lengths=(64, 256), state_eval_seqs=(1024, 256), state_eval_batch=64)))
    PRESETS.setdefault(f"{_base}.pi", dict(PRESETS[_base], **dict(
        _STATE, state_kind="pi", train_batch_size=32, state_steps=8000,
        state_eval_updates=(1, 2, 4, 8, 16, 32, 64, 128), state_eval_seqs=256, state_eval_batch=8)))
for _base in ("D3.pa", "K3.pa", "K3.pa.M13") + _PA_OBS:
    _micro = dict(p12_micro_batch=4) if PRESETS[_base].get("dka_kernel") == "explicit" else {}
    PRESETS.setdefault(f"{_base}.pn", dict(PRESETS[_base], **_PN, **_micro))
    PRESETS.setdefault(f"{_base}.pnp", dict(PRESETS[_base], **dict(_PN, p12_seeds=(1,)), **_micro))
for _base in ("D3.pa", "K3.pa") + _PA_OBS:
    PRESETS.setdefault(f"{_base}.us", dict(PRESETS[_base], **_US))
    PRESETS.setdefault(f"{_base}.usp", dict(PRESETS[_base], **dict(_US, p12_seeds=(1,))))

# Pilots of S2 and S3 (one seed, 3000 steps, as the .trkp pilots of S1): <base>.trk3p, <base>.thrp.k<K>.<sep>
for _name in [n for n in PRESETS if n.endswith(".trk3") or ".thr.k" in n]:
    PRESETS.setdefault(_name.replace(".trk3", ".trk3p").replace(".thr.", ".thrp."), dict(
        PRESETS[_name], track_steps=3000, track_seeds=(2025,), track_eval_seqs=(256, 64)))


def make_args(preset, **overrides):
    """Namespace of BASE_ARGS, updated with PRESETS[preset], then with `overrides`."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    d = dict(BASE_ARGS)
    d.update(PRESETS[preset])
    d.update(overrides)
    d["preset"] = preset
    return Namespace(**d)


def is_baseline(args):
    return args.preset.startswith("B")


def ffn_width(args, d):
    """Hidden width of the feedforward network: 4 d for ReLU; for SwiGLU (three matrices instead of two) 8 d / 3,
    rounded to a multiple of 32, so the parameter count stays about the same."""
    if getattr(args, "ffn_type", "relu") == "swiglu":
        return int(round(8 * d / 3 / 32)) * 32
    return 4 * d


def backbone_config(args):
    """Typed BackboneConfig of the model described by `args`: the paper's 20M layout is LayerNorm and a ReLU FFN of
    width 4 d (norm_type="layer", ffn_type="relu"); the 152M runs use RMSNorm and SwiGLU ("rms", "swiglu")."""
    from dka.model import BackboneConfig
    from dka.model.compat import attention_config_from_args, rfa_config_from_args, rfa_backbone_config
    norm, ffn = getattr(args, "norm_type", "layer"), getattr(args, "ffn_type", "relu")
    lift = 1 if getattr(args, "no_lift", False) else 2   # no_lift: d -> d projections in every model (heads of standard width)
    if is_baseline(args):
        attention = attention_config_from_args(args, args.d_e, args.n_heads, lift * args.d_e)
        return BackboneConfig(attention=attention, n_blocks=args.num_blocks, ffn_dim=ffn_width(args, args.d_e),
                              norm=norm, io_projections=args.io_projections, ffn=ffn)
    attention = rfa_config_from_args(args, args.n_heads, args.d_e, query_key_dim_total=args.d_k_total * lift // 2,
                                     value_dim_total=args.d_v_total * lift // 2)   # complex coordinates
    Norm = {"layer": nn.LayerNorm, "rms": nn.RMSNorm}[norm]
    return rfa_backbone_config(args, attention, args.num_blocks, ffn_width(args, args.d_v_total), Norm,
                               args.io_projections, ffn=ffn)


def build_backbone(args):
    from dka.model import Backbone
    return Backbone(backbone_config(args), grad_checkpointing=args.grad_checkpointing)


def checkpoint_args(ckpt):
    """The args of a saved checkpoint, completed for options added since it was trained, so that
    build_language_model rebuilds the model it was: length tempering ("default" tempers static heads) did not exist
    before 2026-12-02, so a checkpoint without the option and without tempering slopes was untempered; and the
    composite method was attention_type "dka" before it was renamed DKA-C (2026-12-13)."""
    args = ckpt["args"]
    if getattr(args, "attention_type", None) == "dka" and not hasattr(args, "dka_variance"):   # (DKA runs have it)
        args.attention_type = "dkac"
    if not hasattr(args, "dka_length_temper") and not any("temper_slope" in k for k in ckpt["model_state_dict"]):
        args.dka_length_temper = None
    return args


def build_language_model(args, embed_init_std=None):
    """embed_init_std=None is the published runs' N(0, 1) embedding init; 0.02 is the usual choice."""
    from dka.model import LanguageModel
    return LanguageModel(build_backbone(args), vocab_size=args.vocab_size, embed_dim=args.d_e,
                         embed_init_std=embed_init_std)

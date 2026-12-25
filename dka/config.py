from dataclasses import dataclass, fields, replace
from typing import Literal, Optional


def _rfa_kernel(args):
    """RFA's kernel from args.dka_kernel: 'triton' means the fused kernel for the lean RFA (flat precision, exponential
    weight) and FlexAttention for any other RFA."""
    kernel = getattr(args, "dka_kernel", "explicit")
    if kernel == "triton":
        lean = getattr(args, "rfa_flat_precision", False) and not args.use_robust_weight
        return "triton" if lean else "flex"
    return kernel


@dataclass(frozen=True)
class RFAConfig:
    """
    Configuration of a multi-head Isotropic RFA layer.

    Shapes: d_model is the real input/output width. Each head works in a complex
    space of dimension head_dim (stored as head_dim real/imaginary pairs), i.e. the
    projections map d_model -> 2 * n_heads * head_dim.
    """

    d_model: int
    n_heads: int
    head_dim: int

    # --- Dynamics: eigenvalues lambda_k = -mu + i*omega_k (per head) ---
    frequency_init: Literal["rope", "spectral"] = "rope"  # "spectral" = SC-RFA: spectrum partitioned across heads
    decay_init: Literal["spectral", "log_linear"] = "spectral"  # "spectral": mu_h = damping * omega_h,max
    damping: float = 0.05            # SC-RFA damping coefficient b
    zero_decay_frac: float = 0.25    # Fraction of (lowest-frequency) heads with mu = 0
    decay_scale: float = 1.0         # Multiplies the initial decay rates
    omega_rescale: float = 1.0       # Multiplies all rotation frequencies
    rope_base: float = 10000.0       # base of the RoPE spectrum the frequencies are taken from
    # True: the head's head_dim complex coordinates use head_dim / 2 frequencies, each twice as (+omega, -omega) (the
    # lifted layout, d -> 2d projections); False: one frequency per complex coordinate, head_dim distinct frequencies
    # (no lift: d -> d projections, a head's d channels read as d / 2 complex coordinates, as RoPE stores one of each
    # conjugate pair). From args.no_lift
    paired_frequencies: bool = True
    learn_rotations: bool = False

    # --- Noise model ---
    # "variance":     learn the process noise variance sigma^2 (paper experiments)
    # "steady_state": learn the steady-state variance sigma^2 / (2 mu) (better conditioned)
    process_noise: Literal["variance", "steady_state"] = "variance"
    init_steady_state_var: float = 0.1
    init_measurement_var: float = 1.0
    init_nu_over_d: float = 4.0
    # flat precision: Sigma = eta^2 + gamma^2 + cov_eps (its lag-0 value) at every lag, so the DLE bias is constant and
    # the residual is scaled the same at every lag (the lean RFA with robust_weight=False)
    flat_precision: bool = False

    # --- Attention weights ---
    robust_weight: bool = True       # Student-t (power-law) weight; False = exponential weight
    # "robust": w from robust_weight (scale mixture). "mixture": w = P(relevant | key) in a contamination model whose
    # background is the stationary distribution of a key, N(0, Sigma_inf), Sigma_inf = v_inf + eta^2 (Gaussian
    # components): w = sigmoid(lambda + beta_h), lambda = log(Sigma_inf / Sigma_n) + (|K|^2 / Sigma_inf - R^2 / Sigma_n) / d,
    # beta_h = logit pi_h learned. Far keys (E -> 0) get w -> pi_h whatever their content. temperature=True multiplies
    # the content term (|K|^2 / Sigma_inf - R^2 / Sigma_n) by tau_h.
    weight: Literal["robust", "mixture"] = "robust"
    init_relevance_logit: float = 0.0  # initial beta_h (weight="mixture")

    # --- Ablations ---
    dle_bias: bool = True            # Additive log-precision bias log(P_dt); False = no bias
    dle_gate: bool = True            # Multiplicative precision in the Mahalanobis distance; False = 1/sqrt(d)
    full_residual_norm: bool = True  # False = use only the cross term (dot-product attention)
    rotate_values: bool = True       # False = aggregate values without rotation or counter-rotation (M2.4)

    # --- Output: "innovation" = W_o (V_bar - V), as in the paper's Algorithm 1 (comparable with DKA-C);
    # "estimate" = W_o V_bar, as in the paper's experiments and all checkpoints trained before DKA-C ---
    output: Literal["innovation", "estimate"] = "innovation"
    # --- Prior on the current state: "flat" = maximum likelihood (the paper's RFA); "tokens" = DKA-C's proximal prior,
    # a null slot gamma^-2 worth c_h agreeing lag-0 tokens, giving dV = (M - S V) / (gamma^-2 + S) with S = sum a ---
    prior: Literal["flat", "tokens"] = "flat"
    init_prior_weight: float = 1.0
    zero_rotations: bool = False
    zero_decay: bool = False
    zero_process_noise: bool = False
    zero_key_measurement_noise: bool = False

    # --- Numerics ---
    epsilon: float = 1e-5
    cov_epsilon: float = 1e-2
    min_exponent: float = -10.0
    max_exponent: float = 0.0

    # --- Computation: "explicit" (weights materialized, chunked over queries), "two_pass" (the two softmax passes
    # of dka.flex, the form of the fused kernel; weights still materialized), "flex" (the two passes through
    # FlexAttention, memory linear in the length; mu > 0 in every head) or "blocked" (the fused kernel's reference
    # for the lean RFA, dka/fused_reference.py: flat precision and the exponential weight) or "triton" (the lean RFA
    # through the fused kernel, dka/fused.py) ---
    kernel: Literal["explicit", "two_pass", "flex", "blocked", "triton"] = "explicit"

    def __post_init__(self):
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even (conjugate frequency pairs), got {self.head_dim}")
        if self.kernel not in ("explicit", "two_pass", "flex", "blocked", "triton"):
            raise ValueError(f"kernel must be 'explicit', 'two_pass', 'flex', 'blocked' or 'triton', got {self.kernel!r}")
        if self.kernel in ("two_pass", "flex") and (self.zero_decay or self.zero_decay_frac > 0 or self.flat_precision):
            raise ValueError(f"kernel={self.kernel!r} needs mu > 0 in every head (no zero_decay, zero_decay_frac = 0) "
                             "and the lag-dependent precision")
        if self.kernel in ("blocked", "triton") and (not self.flat_precision or self.robust_weight or not self.dle_bias
                                         or not self.dle_gate or not self.full_residual_norm):
            raise ValueError(f"kernel={self.kernel!r} computes the lean RFA: flat_precision=True, robust_weight=False, "
                             "with the DLE bias and gate and the full residual norm")

    @classmethod
    def from_args(cls, args, d_model, n_heads, head_dim):
        """Build a config from the argparse-style `args` used by the training notebooks."""
        removed = {
            "learn_t_shift": True, "learn_decay": True, "sep_params": True, "use_colored_prior": True,
            "use_inner_residual": True, "add_gaussian_noise": True, "use_complex_conj_constraint": False,
            "compute_pulled_forward_estimates": True,
        }
        for name, bad in removed.items():
            if getattr(args, name, not bad) == bad:
                raise ValueError(f"args.{name}={bad} is no longer supported (feature removed in the refactor).")
        if getattr(args, "use_complex_input_norm", 0) or getattr(args, "use_complex_output_norm", False):
            raise ValueError("args.use_complex_input_norm / use_complex_output_norm are no longer supported (feature removed).")
        if getattr(args, "additive_bias_type", 1) not in (0, 1) or getattr(args, "multiplicative_bias_type", 1) not in (0, 1):
            raise ValueError("Only additive/multiplicative_bias_type 0 (off) or 1 (DLE) are supported.")

        if getattr(args, "scale_decay_by_time_interval", False):
            decay_scale = args.max_fixed_decay / (args.seq_len - 1)
        else:
            decay_scale = 1.0

        use_sc = args.use_SC_RoPE
        return cls(
            d_model=d_model, n_heads=n_heads, head_dim=head_dim,
            frequency_init="spectral" if use_sc else "rope",
            decay_init="log_linear" if (args.use_log_linear_decay and not use_sc) else "spectral",
            damping=args.damping,
            zero_decay_frac=args.zero_frac,
            decay_scale=decay_scale,
            omega_rescale=args.omega_rescale,
            rope_base=getattr(args, "rope_base", 10000.0),
            paired_frequencies=not getattr(args, "no_lift", False),
            learn_rotations=args.learn_rotations,
            process_noise="steady_state" if args.use_ss_process_noise else "variance",
            init_steady_state_var=args.target_ss_process_var,
            init_measurement_var=args.target_measurement_var,
            robust_weight=args.use_robust_weight,
            weight=getattr(args, "dka_weight", "robust"),
            init_relevance_logit=getattr(args, "dka_init_relevance_logit", 0.0),
            dle_bias=args.additive_bias_type == 1,
            dle_gate=args.multiplicative_bias_type == 1,
            full_residual_norm=bool(args.use_full_residual_norm),
            rotate_values=args.rotate_values,
            output=getattr(args, "rfa_output", "estimate"),
            prior=getattr(args, "rfa_prior", "flat"),
            init_prior_weight=getattr(args, "rfa_init_prior_weight", 1.0),
            zero_rotations=args.zero_rotations,
            zero_decay=args.lambda_real_zero,
            zero_process_noise=args.zero_process_noise,
            zero_key_measurement_noise=args.zero_key_measurement_noise,
            epsilon=args.epsilon,
            min_exponent=args.min_exponent,
            max_exponent=args.max_exponent,
            flat_precision=getattr(args, "rfa_flat_precision", False),
            kernel=_rfa_kernel(args),
        )


@dataclass(frozen=True)
class DKACConfig:
    """
    Configuration of a multi-head Isotropic DKA-C layer (Dynamical_Kernel_Attention.tex, Algorithm 1).

    Shapes as in RFAConfig: each head works in a complex space of dimension head_dim, so the projections
    map d_model -> 2 * n_heads * head_dim.
    """

    d_model: int
    n_heads: int
    head_dim: int

    # --- Dynamics: eigenvalues lambda_k = -mu + i*omega_k (per head); as in RFAConfig ---
    frequency_init: Literal["rope", "spectral"] = "spectral"  # "spectral" = SC-DKA-C
    decay_init: Literal["spectral", "log_linear", "alibi"] = "spectral"  # "spectral": mu_h = damping * omega_h,max
    # "alibi": mu_h = m_h / 2 with ALiBi's slopes m_h (head 0 the steepest), so that log h = -2 mu_h dt is ALiBi's bias
    damping: float = 0.05
    zero_decay_frac: float = 0.0     # DKA-C uses slow heads rather than mu = 0 (the mu = 0 path is supported)
    decay_scale: float = 1.0
    omega_rescale: float = 1.0
    rope_base: float = 10000.0
    # True: head_dim / 2 frequencies, each on two coordinates (+omega, -omega) (the lifted layout); False: one per
    # complex coordinate (no lift, args.no_lift; see RFAConfig.paired_frequencies)
    paired_frequencies: bool = True
    learn_rotations: bool = False

    # --- Noise model ---
    # "variance":     learn the forcing per unit time sigma^2 (v_inf = sigma^2 / (2 mu))
    # "steady_state": learn the stationary variance v_inf (sigma^2 for mu = 0 heads), as in Algorithm 1
    process_noise: Literal["variance", "steady_state"] = "variance"
    init_steady_state_var: float = 0.1   # initial v_inf (in "variance" mode sigma^2 = 2 mu v_inf, equal rho across heads)
    init_measurement_var: float = 1.0
    init_nu_over_d: float = 4.0

    # --- Attention weights ---
    robust_weight: bool = True       # Student-t (power-law) weight; False = exponential weight
    # "robust": w from robust_weight (scale mixture). "mixture": w = P(relevant | key) in a contamination model whose
    # background is the stationary distribution of a key, N(0, Sigma_inf), Sigma_inf = v_inf + eta^2 (Gaussian
    # components): w = sigmoid(lambda + beta_h), lambda = log(Sigma_inf / Sigma_n) + (|K|^2 / Sigma_inf - R^2 / Sigma_n) / d,
    # beta_h = logit pi_h learned. Far keys (E -> 0) get w -> pi_h whatever their content. temperature=True multiplies
    # the content term (|K|^2 / Sigma_inf - R^2 / Sigma_n) by tau_h.
    # "relevance": the thread model's relevance (paper Eq. relevance, ablation C1), w = sigmoid(zeta + l),
    # l = beta (f(D_0^2) - f(D^2)) + beta log(Sigma_inf,j / Sigma_n), D^2 = R^2 / Sigma_n, D_0^2 = |K_j|^2 / Sigma_inf,j,
    # Sigma_inf,j = v_inf + eta_j^2, f(x) = x / d (robust_weight=False) or the Student-t form ((nu + d) / d) log(1 + x / nu)
    # (robust_weight=True), beta = tau_h (temperature=True; else 1). Unlike "mixture", beta also tempers the log term.
    # "rare_relevance": its rare-relevance limit, log w = zeta + l (C2)
    # "dot" (DKA only; the stick-breaking ladder): log w = zeta + beta 2 E Re<Q~_i, K~_j> / (d eta^2), the decayed dot
    # product with no background, no norm terms and no lag-dependent test
    weight: Literal["robust", "mixture", "relevance", "rare_relevance", "dot"] = "robust"
    init_relevance_logit: float = 0.0  # initial beta_h (weight="mixture"), or zeta_h / the bias of zeta_i (relevance)
    # The relevance's prior log-odds: "head" a learned zeta_h per head (threads of equal size); "query" zeta_i =
    # u_h . z_i + b_h read from the query's token, u_h = 0 at initialization (C5)
    relevance_prior: Literal["head", "query"] = "head"
    # Learned observation model (paper, Appendix "Gains, noise, and prior relevance"): each token's gain gamma_j =
    # gain_max sigmoid(u_h . z_j + b_h) (1 at initialization) divides its query, key and value, and the query's gain
    # multiplies the update before W_o. "free": the gain alone (with key_noise="token" as well: C3); "tied": the
    # gain with the noise tied to it, eta_j^2 = eta^2 / gamma_j^2 (one content-dependent scalar per token; C4, M7;
    # "kla" is its old name, still accepted). None: gamma_j = 1
    obs_gain: Optional[Literal["free", "tied", "kla"]] = None
    gain_max: float = 2.0

    # --- Proximal prior on the current estimate (the null slot) ---
    # "tokens": gamma^-2 = c_h I(0) = c_h / eta^2, the prior is worth c_h agreeing tokens at lag 0, so a single
    #           agreeing token takes the step 1 / (1 + c_h) in every head, whatever its noise and decay
    # "window": gamma^-2 = c_h S_bar_h, S_bar_h the information of a whole context of agreeing tokens (Appendix G);
    #           slow heads then need many agreeing tokens to update (kept for comparison)
    # "direct": learn gamma^2
    # "none":   no null slot (gamma^-2 = 0): every step is a full step to the context's estimate. Ablation that keeps the
    #           stationary measurement model (h = E^2); with inflation zeta -> 1 as well it is RFA (innovation output)
    prior: Literal["tokens", "window", "direct", "none"] = "tokens"
    init_prior_weight: float = 1.0   # initial c_h ("tokens", "window"); c_h = 1 with "tokens" is softmax-plus-one-like
    calibration_length: int = 512    # prior="window": context length over which S_bar is summed (the training length)
    init_prior_var: float = 1.0      # initial gamma^2 for prior="direct"

    # --- Variance inflation (Appendix F): None = DKA-C's stationary prior; zeta in [0, 1) = initial inflation ---
    inflation: Optional[float] = None
    learn_inflation: bool = True

    # --- Evidence saturation (R12): None = tokens are independent measurements, S_i = sum_j a_ij h_ij ---
    # A float n_sat > 0 models a measurement error shared by all tokens (equicorrelation rho ~ 1 / n_sat), so the
    # information saturates, S_eff = S / (1 + S / S_max) with S_max = n_sat / eta^2 (n_sat agreeing tokens at lag 0).
    # The estimate M / S is unchanged; the step tends to n_sat / (c_h + n_sat) instead of 1 as evidence piles up.
    saturation: Optional[float] = None
    learn_saturation: bool = True
    # --- Far-field evidence bound (notes/far_evidence_notes.tex): keys within one horizon share the forcing, so their
    # pooled precision is at most S_eff = S / (1 + v_inf T), T = sum_j a_j (1 - E_j^2). v_inf is tied to the data: the
    # per-component mean square of the head's values, a running average over training batches (no gradient). The
    # estimate M / S is unchanged; only the step is discounted, as with saturation. Explicit kernel only ---
    far_evidence: bool = False

    # --- Inverse temperature: False = none; True = a learned tau_h > 0 per head (initialized at 1) multiplies the
    # content term of the logits, -kappa log(1 + R^2 / (nu Sigma)), i.e. frees the exponent kappa from nu (a Pearson
    # type VII likelihood). -log Sigma and the null slot are not tempered, so S stays the information, a <= 1/Sigma,
    # and one agreeing token still takes the step 1 / (1 + c_h).
    temperature: bool = False
    # --- Static heads (paper, Appendix "Static Heads"): the static_heads slowest heads get mu = 0, omega = 0 and no
    # forcing (sigma^2 = 0: NoPE, E = 1 and Sigma_n = eta^2 at every lag) ---
    static_heads: int = 0
    # Brownian static heads (KERPLE-like, the (0, 0, +) regime): the static heads keep the forcing of their coupled
    # decay, sigma^2 = 2 mu v_inf, so Sigma_n = eta^2 + sigma^2 dt grows linearly with lag even under flat precision
    # (a recency bias -log Sigma_n and a looser test at long lags). Needs static_heads >= 1 and kernel='explicit'
    brownian_static: bool = False
    # --- Length tempering (eq:tempering): tau_h(i) = delta_h + s_h log m_eff,i, m_eff,i = sum_{j <= i} E_ij^2 (i + 1 in
    # a static head, saturating at the memory length in a decaying one), delta_h = the learned tau_h, s_h = softplus(raw)
    # from 0.01 (softplus, not weight-decayed). "static": s_h in the static heads only; "all": in every head; None: off.
    # "default" (DKA-C-S): "static" when there are static heads and temperature=True, else None; tempering every head
    # costs ~10% in the fused kernel and is not expected to help the decaying heads. Needs temperature=True and kernel
    # 'explicit' or 'triton' (per-row kappa in dka/fused.py) ---
    length_temper: Optional[Literal["static", "all", "default"]] = "default"
    # --- Length prior: the static heads' null logit log gamma^-2 + log m_eff,i, m_eff,i = i + 1 keys at query i (N if
    # not causal), i.e. a prior 1 / m_eff that any one key is the match. The clutter's evidence grows with the number of
    # keys; against a null slot scaled by it, its share stays constant with length (as in a softmax). Needs static_heads
    # >= 1; not with kernel 'flex' (no static heads there) ---
    length_prior: bool = False

    # --- Output: "innovation" = W_o dV (the paper); "estimate" = W_o (V + dV), the new estimate itself, as in RFA's
    # published runs (an abstaining head then passes its own value through); "filter_mean" (DKA only; the
    # stick-breaking ladder) = W_o m_i, the row filter's mean from a zero prior mean, with no proximal step ---
    output: Literal["innovation", "estimate", "filter_mean"] = "innovation"
    # --- Step gain: True = a learned unconstrained scalar alpha_h per head (initialized at 1, not weight-decayed)
    # multiplies dV before W_o, so the step is not tied to the scale of W_o (which weight decay shrinks) ---
    step_gain: bool = False
    # --- Lean parameters: with flat precision and the exponential weight, sigma^2 is unused and eta^2, nu enter only
    # through kappa = tau / (nu eta^2) (the -log eta^2 on every key and on the null slot cancels in the step), so
    # True keeps sigma_raw, eta_raw, nu_raw as fixed buffers at their initial values (same state_dict keys) and tau_h
    # carries kappa alone. The live per-head scalars are then c_h, tau_h (and alpha_h with step_gain). Brownian
    # static heads keep sigma_raw learned ---
    lean_params: bool = False
    # --- Linear transition (Polar paper, coupled estimation and prediction): advance the post-attention estimate
    # V + dV by the rotation e^{i omega dt} (decay not applied), so the output is Phi(dt)(V + dV) - V. dt is a learned
    # scalar per layer (not weight-decayed) initialized at transition_dt (1 / n_blocks); None = off ---
    transition_dt: Optional[float] = None
    # True: the paper's form (Polar paper, Eq. polar_linear_transition): dt = softplus(raw) > 0, and the block scales its
    # FFN by the same dt, z_out = z_lin + dt FFN(norm(z_lin)). False (the 2026-12-09 run D3.b1.r1e4.trans): dt free in
    # sign and the FFN unscaled ---
    transition_paper: bool = False
    # --- Content-driven clock (paper, Appendix "Content-Driven Clock"; dka/clock.py): each decaying head advances by
    # s_l = softplus(w_h . z_l + b_h) per token (1 at initialization) and every lag becomes the clock lag T_i - T_j,
    # T_i = sum_{l <= i} s_l. "shared": one clock drives the decay and the rotation (DKA-Clock). None = the token clock.
    # clock_weight (lambda) > 0 adds the window rule lambda sum_h E[relu(min(L, clock_k / mu_h) - T_L)] in training
    # (0 = off, the default). Explicit kernel only ---
    clock: Optional[Literal["shared"]] = None
    clock_k: float = 3.0
    clock_weight: float = 0.0

    # --- Ablations (as RFA's M2.4 / M2.5) and QK normalization ---
    rotate_values: bool = True       # False: aggregate the values in their own frames (no Phi^- / Phi^+ on V)
    # Value rotation decoupled from the QK rotation: the values turn by gamma omega t (into the frame and back), so a
    # value carried from key j to query i turns by gamma omega (t_i - t_j); Q and K keep omega. 1 = the full rotation
    # (the default), 0 = none (as rotate_values=False)
    value_rotation: float = 1.0
    # True: the value rotation's rate is a learned scalar per head (unconstrained, initialized at value_rotation, a 1-D
    # parameter and so never weight-decayed): the values and the counter-rotation of the estimate turn by
    # rate_h omega t, so a head can learn to turn its value rotation off (0) or keep it (1)
    learn_value_rotation: bool = False
    zero_rotations: bool = False     # True: omega = 0 (decay only; mu keeps its spectral initialization)
    qk_norm: bool = False            # True: Q and K normalized per head to a learned length s_h (shared by Q and K)
    # p-RoPE (Barbero et al.): in heads whose horizon 1/mu exceeds this length (the training length), zero the
    # frequencies too low to complete a cycle within it (period 2 pi / omega > length): position-free channels
    prope_length: Optional[float] = None
    # Decay ceiling: mu_h = min(mu_h, decay_cap). With decay_cap = c / L the fast SC heads keep their high frequencies
    # alive over the training length L (E(L) = e^-c) instead of dying within a few tokens; slower heads are unchanged
    decay_cap: Optional[float] = None
    # Decay floor: mu_h = max(mu_h, decay_floor), a ceiling 1 / decay_floor on every head's horizon that keeps the RoPE
    # base (the rotations): with decay_floor = 1 / (1.5 L) only the heads slower than 1.5 L are damped further
    decay_floor: Optional[float] = None
    init_qk_scale_sq: float = 4.0    # initial s_h^2 / head_dim
    # Content residual: "euclidean" = ||K~ - E Q~||^2 (the paper); "polar" = the polar model's directional residual
    # E^2 |K|^2 2 (1 - cos(Q~, K~)): the key against the query direction, lag-invariant match (with qk_norm, |K| = s_h
    # and the weight stays <= 1 / Sigma_n, so the eviction bound holds); "dot" = the cross term -2 E Re<Q~, K~> alone
    # (the |K|^2 and E^2 |Q|^2 terms dropped: dot-product content, needs the exponential weight); "dot_noE" = the
    # same without the attenuation, -2 Re<Q~, K~>: the content term keeps its strength at every lag
    # "polar_obs" = the polar appendix with the test and the information separated: d^2 = 2 kappa^obs (1 - cos), with
    # kappa^obs = m_j^2 / Sigma_{n,t} in the key's own units (no E), information E^2 kappa^obs, null c_h kappa_ii
    residual: Literal["euclidean", "polar", "dot", "dot_noE", "polar_obs"] = "euclidean"
    # polar_obs forcing in Sigma_{n,t}: "constant" v_inf (1 - E^2) as in DKA-C, or "magnitude" m_j^2 (1 - E^2) / 2d
    polar_forcing: Literal["constant", "magnitude"] = "constant"
    init_rho_sq: float = 1e-3        # polar_obs: initial rho^2 (measurement noise rho^2 m^2 next to eta^2)
    # polar_obs magnitude: "token" m_j^2 = |K_j|^2 (magnitude as confidence), or "constant" a learned m_h^2 per head
    # (initialized at head_dim, |K|^2 at initialization) in place of every m_j^2: the keys' magnitudes then enter
    # only through their directions (the ablation of the magnitude-dependent precision); or "information": m_j^2 in
    # the information E^2 m_j^2 / Sigma_{n,t} and the null slot, the learned m_h^2 in the test, a common test scale
    # per head (an M-estimator with case weights and a common scale, notes/mm_derivation.tex)
    polar_magnitude: Literal["token", "constant", "information"] = "token"
    # polar_obs test scale: "total" Sigma_{n,t} (the appendix), or "measurement" sigma_t^2 = eta^2 + rho^2 m_j^2 alone,
    # so the test does not relax with lag and the forcing enters only the information E^2 m_j^2 / Sigma_{n,t}
    # (candidate A of notes/polar_notes.tex: each key's weight is then non-increasing in the lag for every key)
    polar_test: Literal["total", "measurement"] = "total"
    # Flat precision (as RFA's flat-prior ablation): Sigma_n = eta^2 at every lag, no accumulated forcing, so the
    # -log Sigma_n bias is constant and the residual is scaled the same at every lag; decay still enters through E
    flat_precision: bool = False
    # Zero decay: mu = 0 in every head (rotation only, E = h = 1), keeping the forcing sigma^2 = 2 mu_h v_inf of each
    # head's coupled decay, so Sigma_n = eta^2 + sigma^2 dt grows linearly with lag (a random walk, not stationary)
    zero_decay: bool = False
    # Pure rotation (with zero_decay): no forcing in the rotating (non-static) heads either, so their Sigma_n = eta^2
    # at every lag (rotation alone, no damping by lag); static heads keep theirs
    pure_rotation: bool = False
    # Plain values: each key's estimate is U v_j itself instead of the unbiased U v_j / E (weight A E^2 on U v_j
    # instead of A E), so the weights on the values sum to at most one, as in softmax attention (the polar value path)
    plain_values: bool = False
    # Key evidence: each key's measurement noise takes the previous layer's evidence share s_j = S_j / (gamma^-2 +
    # S_j) of the head with the same index (same horizon), eta_j^2 = eta^2 / (1 + a_h s_j), a_h = e^{alpha_h} - 1
    # learned from alpha_h = 0 (exactly DKA-C at the start; a_h > -1 keeps the noise positive). First layer: s = 0
    key_evidence: bool = False
    # Key gain: each key's information is multiplied by g_j, log g_j = key_gain_cap * sigmoid(u_h . K_j + b_h) (nats),
    # computed from the unrotated key when it is written; the robust test and the null slot are unchanged. A capped
    # case weight of the M-estimator (notes/mm_derivation.tex): a strong key can raise its own evidence above the null
    # slot (far recall), and the eviction bound still holds with a <= g_max / Sigma_n per key. None: no gain
    key_gain_cap: Optional[float] = None
    # Token-dependent scalars per head, each floor + softplus(...) and starting at the parent's value (zero weights):
    # key_noise: each key's measurement noise eta_j^2 = e^-5 eta_0^2 + softplus(u_j) in Sigma_n (the -log Sigma_n bias
    # and the test; the null slot keeps gamma^-2 = c_h / eta^2 with the head's eta), u_j = w_h . z_j + b_h from the
    # key's token ("token") or a_h + b_h m_j from its magnitude m_j = |K_j| / sqrt(2 head_dim) ("magnitude"); None:
    # the head's eta^2
    key_noise: Optional[Literal["token", "magnitude"]] = None
    # query_prior: each query's prior strength c_i = 1e-3 + softplus(w_h . z_i + b_h), gamma_i^-2 = c_i / eta^2, in
    # place of c_h (prior="tokens")
    query_prior: bool = False
    # token_step: each query's step alpha_i = softplus(w_h . z_i + b_h) on dV (from 1), in place of a per-head gain
    token_step: bool = False
    # Test scale: "sigma_n" tests the residual against its full variance Sigma_n (the paper); "measurement" tests it
    # against the measurement noise eta^2 alone, w(R^2 / (nu eta^2)), while the influence keeps 1/Sigma_n; "split"
    # tests it against Sigma_test = v_inf,test (1 - E^2) + eta^2 with its own forcing, initialized equal to the
    # influence's (exactly DKA-C at the start; v_inf,test = 0 is "measurement"). A selective (redescending) weight with a
    # test scale that grows with lag favors distant keys with large residuals
    test_scale: Literal["sigma_n", "measurement", "split"] = "sigma_n"
    # Learned decay: mu_h = omega_max,h (b_floor,h + softplus(beta_h / 10)), starting at the coupled mu. Heads whose
    # slowest period fits in calibration_length (every phase seen in training) may only keep horizon <= that length;
    # the others may only decay faster than the coupling (b >= its initial value), since slower decay helps in the
    # window at a cost beyond it that training cannot see. The /10 slows beta's steps under Adam
    learn_decay: bool = False
    # learn_decay with a horizon cap for the heads whose phases the window does not cover: they may also slow down,
    # until their horizon reaches learn_decay_cap * calibration_length (their weight at lag L then still decays to
    # E(L) <= e^(-1/cap)); heads already slower than the cap keep b >= its initial value. None: no slowing (above)
    learn_decay_cap: Optional[float] = None
    # learn_decay's parameterization of b above its floor: "softplus" softplus(beta / 10) (.lmu), or "log" exp(beta),
    # so each Adam step changes it by about the same ratio at any level (softplus responds ~8x less at b = 0.1 than
    # at 1, and barely at all on its flat tail, where .lmu's uncovered heads started)
    learn_decay_param: Literal["softplus", "log"] = "softplus"
    # learn_decay: the covered heads' starting b (default: the coupled value), e.g. 0.1 to start them weak and see
    # whether they strengthen
    learn_decay_init: Optional[float] = None
    # How the update is computed: "explicit" materializes every pair's weight (the reference, with diagnostics);
    # "two_pass" writes it as two softmax passes (dka/flex.py), the form a fused kernel computes; "flex" computes
    # those passes with FlexAttention (GPU; memory linear in the length; no per-pair diagnostics); "blocked" is the
    # fused kernel's reference (dka/fused_reference.py: one pass, tile by tile, hand-written backward; slow);
    # "triton" is the fused kernel (dka/fused.py; so far the lean variant: flat precision and the exponential weight);
    # "triton_window" is its per-head windowed copy (dka/fused_window.py): head h keeps the lags below its window
    kernel: Literal["explicit", "two_pass", "flex", "blocked", "triton", "triton_window"] = "explicit"
    # kernel="triton_window": each head keeps the lags below ceil(window_horizons / mu_h), window_horizons of its
    # horizons (a dropped key weighs at most e^{-window_horizons} times an agreeing key at lag 0, for any input),
    # capped at window_cap keys (e.g. the training length; None: no cap)
    window_horizons: float = 5.0
    # Per-head windows (2026-12-21; DKA and DKA-C): a row does not observe keys older than W_h = window_horizons /
    # mu_h (time units); a key k horizons back weighs at most e^-k, whatever its content, so the window costs at most
    # e^-window_horizons of a head's weight, and the fused kernels skip the key tiles before it (O(N W) work).
    # Kernels 'explicit' and 'triton' (DKA-C: the relevance kernel), causal. window_cap (time units, e.g. the training
    # length) also caps every window: W_h = min(window_horizons / mu_h, window_cap), a sliding window for the slow
    # heads, so no row sees more keys at test than in training (DKACConfig.windows)
    window: bool = False
    window_cap: Optional[int] = None
    # Separate address and value dynamics (paper, Appendix "Block-Diagonal Dynamics and Separate Projections"): the
    # relevance weight tests an address block, the pooling uses a value block (the layer's mu_h, sigma_raw, eta_raw:
    # its decay, v_inf,v and eta_v^2, the null slot's units); the rotations stay shared (values at r_h omega). The
    # address block learns its stationary spread v_inf,a and noise eta_a^2 (initialized as the value block's), with
    # background N(0, v_inf,a + eta_a^2), residual |K~_j - E_a Q~_i|^2 and test variance s_a = v_inf,a (1 - E_a^2) +
    # eta_a^2, E_a = e^{-mu_a dt}. address_decay: "none" mu_a = 0, persistent addressing (the reference: E_a = 1,
    # s_a = eta_a^2, the RoPE distance); "shared" mu_a = mu_h. address_lag_variance=False drops v_inf,a (1 - E_a^2)
    # from s_a (with "shared": the direct key model, M23). With "shared", v_inf,a = v_inf and eta_a = eta it is the
    # isotropic model. background=False (M15): the Welsch weight log w = -beta |K~ - E_a Q~|^2 / (d s_a), no background
    # and no prior zeta. flat_precision (M16, DKA-C): the value block's s_v = eta_v^2 at every lag
    split_dynamics: bool = False
    address_decay: Literal["none", "shared"] = "none"
    address_lag_variance: bool = True
    background: bool = True

    # --- Numerics ---
    epsilon: float = 1e-5

    def __post_init__(self):
        if self.length_temper == "default":
            object.__setattr__(self, "length_temper", "static" if self.static_heads and self.temperature else None)
        if self.saturation is not None and not self.saturation > 0:
            raise ValueError(f"saturation must be positive, got {self.saturation}")
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even (conjugate frequency pairs), got {self.head_dim}")
        if self.weight == "mixture" and (self.inflation is not None or self.zero_decay_frac > 0):
            raise ValueError("weight='mixture' needs the stationary prior (no inflation) and mu > 0 in every head")
        if self.window and (self.zero_decay or self.zero_decay_frac > 0 or self.static_heads or self.clock is not None
                            or self.kernel not in ("explicit", "triton") or not self.window_horizons > 0
                            or (type(self) is DKACConfig and self.kernel == "triton"
                                and self.weight not in ("relevance", "rare_relevance"))):
            raise ValueError("window needs mu > 0 in every head (no static or zero-decay heads, no clock), "
                             "window_horizons > 0 and kernel 'explicit' or 'triton' (DKA-C: the relevance kernel)")
        if self.window and self.window_cap is not None and not self.window_cap > 0:
            raise ValueError(f"window_cap must be positive, got {self.window_cap}")
        if type(self) is DKACConfig and (self.weight == "dot" or self.output == "filter_mean"):
            raise ValueError("weight='dot' and output='filter_mean' are DKA's (the stick-breaking ladder), not DKA-C's")
        relevance = self.weight in ("relevance", "rare_relevance")
        if relevance and (self.inflation is not None or self.zero_decay_frac > 0
                          or ((self.static_heads or self.zero_decay) and not self.split_dynamics)   # (split: the
                          # background is the address block's, which needs no decay in the value block)
                          or self.residual not in ("euclidean", "dot") or self.key_evidence):
            raise ValueError(f"weight={self.weight!r} needs the stationary background (no inflation, mu > 0 in every "
                             "head) and the Euclidean or cross-term residual, without key_evidence")
        if self.relevance_prior not in ("head", "query") or (self.relevance_prior == "query" and not relevance):
            raise ValueError("relevance_prior='query' needs weight 'relevance' or 'rare_relevance'")
        if self.obs_gain is not None:
            if self.obs_gain == "kla":           # the old name of "tied" (saved configs)
                object.__setattr__(self, "obs_gain", "tied")
            if self.obs_gain not in ("free", "tied") or not self.gain_max > 1:
                raise ValueError(f"obs_gain must be 'free' or 'tied' with gain_max > 1, got {self.obs_gain!r}, "
                                 f"{self.gain_max}")
            if self.qk_norm:
                raise ValueError("obs_gain divides Q and K by the gain, which qk_norm would undo")
            if self.obs_gain == "tied" and (self.key_noise or self.key_evidence or self.lean_params
                                           or self.kernel not in ("explicit", "triton")
                                           or self.inflation is not None or self.test_scale != "sigma_n"
                                           or self.residual == "polar_obs"):
                raise ValueError("obs_gain='tied' sets each key's noise eta^2 / gamma_j^2: not with key_noise, "
                                 "key_evidence, lean_params, inflation, test_scale or polar_obs, and kernel 'explicit' "
                                 "or 'triton'")
        if self.inflation is not None and not 0.0 <= self.inflation < 1.0:
            raise ValueError(f"inflation must be in [0, 1), got {self.inflation}")
        if self.residual == "polar" and (self.inflation is not None or self.weight != "robust"):
            raise ValueError("residual='polar' needs h = E^2 (no inflation) and weight='robust'")
        # the fused kernels: the lean variant (flat precision, exponential weight), or for kernel 'triton' the
        # relevance or its rare limit with the exponential f and the lag-dependent variance (dka/fused_rel.py and
        # the REL mode of dka/fused_dka.py)
        rare_fused = (self.kernel == "triton" and self.weight in ("relevance", "rare_relevance")
                      and (not self.flat_precision or self.split_dynamics) and not self.robust_weight)
        sb_fused = (self.kernel == "triton" and getattr(self, "variance", None) == "constant"   # the SB mode of
                    and self.weight == "dot" and self.output == "filter_mean")                  # dka/fused_dka.py
        if self.kernel in ("triton", "triton_window") and not rare_fused and not sb_fused and (
                not self.flat_precision or self.robust_weight or self.weight != "robust"):
            raise ValueError(f"kernel={self.kernel!r} supports the lean variant (flat_precision=True, "
                             "robust_weight=False) and, for 'triton', weight 'relevance' or 'rare_relevance' with "
                             "robust_weight=False and the lag-dependent variance")
        if self.kernel == "triton_window" and (not self.window_horizons > 0 or (self.window_cap is not None
                                                                              and self.window_cap < 1)):
            raise ValueError(f"window_horizons must be positive and window_cap >= 1, got {self.window_horizons}, "
                             f"{self.window_cap}")
        if (self.kernel in ("flex", "blocked") and not self.flat_precision
                and (self.zero_decay or self.zero_decay_frac > 0)):
            raise ValueError(f"kernel={self.kernel!r} needs mu > 0 in every head (it uses Sigma_n = v_inf (1 - E^2) "
                             "+ eta^2)")
        if self.kernel != "explicit" and not sb_fused and (self.weight not in ("robust",) + ((self.weight,) if rare_fused else ())
                                          or self.residual != "euclidean"
                                          or self.inflation is not None or self.saturation is not None
                                          or (self.flat_precision
                                              and self.kernel not in ("blocked", "triton", "triton_window"))
                                          or self.test_scale != "sigma_n"
                                          or self.key_evidence or self.plain_values):
            raise ValueError(f"kernel={self.kernel!r} supports the Student-t or exponential weight with the Euclidean "
                             "residual, without inflation, saturation, test_scale, key_evidence or plain values, and "
                             "flat precision only with 'blocked' and 'triton' (so far)")
        if not 0.0 <= self.value_rotation <= 1.0:
            raise ValueError(f"value_rotation must be in [0, 1], got {self.value_rotation}")
        if self.learn_value_rotation and not self.rotate_values:
            raise ValueError("learn_value_rotation learns the rate of the value rotation: it needs rotate_values=True")
        if self.value_rotation != 1.0 and not self.rotate_values:
            raise ValueError("value_rotation < 1 scales the value rotation: it needs rotate_values=True "
                             "(value_rotation=0 is the same model as rotate_values=False)")
        if self.learn_decay and (self.zero_decay or self.zero_rotations or self.decay_init != "spectral"):
            raise ValueError("learn_decay needs the coupled decay (no zero_decay, zero_rotations or log-linear init)")
        if self.length_temper is not None and (not self.temperature or self.kernel not in ("explicit", "triton")):
            raise ValueError("length_temper needs temperature=True and kernel 'explicit' or 'triton' (tau varies by "
                             "query)")
        if self.length_prior and (self.static_heads < 1 or self.kernel == "flex"):
            raise ValueError("length_prior needs static_heads >= 1 and a kernel other than 'flex'")
        if self.length_temper == "static" and self.static_heads < 1:
            raise ValueError("length_temper='static' needs static_heads >= 1")
        if self.clock is not None and self.kernel != "explicit":
            raise ValueError("clock needs kernel='explicit' (the fused kernels take one time per position, with no "
                             "gradient)")
        if self.clock_weight < 0:
            raise ValueError(f"clock_weight must be >= 0, got {self.clock_weight}")
        if self.pure_rotation and not self.zero_decay:
            raise ValueError("pure_rotation removes the forcing of rotating heads under zero_decay; set zero_decay")
        if self.brownian_static and (self.static_heads < 1 or self.kernel != "explicit"):
            raise ValueError("brownian_static needs static_heads >= 1 and kernel='explicit'")
        if self.lean_params and (not self.flat_precision or self.robust_weight or not self.temperature
                                 or self.key_evidence or self.residual != "euclidean"):
            raise ValueError("lean_params needs flat_precision, the exponential weight, temperature=True, the "
                             "Euclidean residual and no key_evidence (else eta^2 or nu matter beyond kappa)")
        if self.far_evidence and self.kernel != "explicit":
            raise ValueError("far_evidence needs kernel='explicit' (the fused kernels have no T accumulator)")
        if self.key_gain_cap is not None and (self.key_gain_cap <= 0 or self.kernel != "explicit"):
            raise ValueError("key_gain_cap needs a positive cap and kernel='explicit' (the fused kernels have no gain)")
        if self.key_noise and self.kernel not in ("explicit", "triton"):
            raise ValueError("key_noise needs kernel='explicit' or 'triton' (the other fused kernels have no per-key "
                             "noise)")
        if self.query_prior and self.kernel != "explicit":
            raise ValueError("query_prior needs kernel='explicit' (the fused kernels have no per-token prior)")
        if self.key_noise and (self.key_evidence or self.inflation is not None or self.residual == "polar_obs"
                               or self.test_scale != "sigma_n" or self.lean_params):
            raise ValueError("key_noise needs Sigma_n = forcing + eta^2 tested at Sigma_n (no key_evidence, inflation, "
                             "polar_obs, test_scale or lean_params)")
        if self.query_prior and (self.prior != "tokens" or self.residual == "polar_obs"):
            raise ValueError("query_prior needs prior='tokens' (and not polar_obs)")
        if self.token_step and self.step_gain:
            raise ValueError("token_step replaces step_gain; set one")
        if self.learn_decay_cap is not None and (not self.learn_decay or self.learn_decay_cap <= 0):
            raise ValueError("learn_decay_cap needs learn_decay and a positive cap")
        if (self.learn_decay_param != "softplus" or self.learn_decay_init is not None) and not self.learn_decay:
            raise ValueError("learn_decay_param and learn_decay_init need learn_decay")
        if self.test_scale != "sigma_n" and (self.weight != "robust" or self.residual in ("polar", "polar_obs")
                                             or self.inflation is not None or self.flat_precision):
            raise ValueError(f"test_scale={self.test_scale!r} needs weight='robust', a Euclidean or dot-product "
                             "residual, no inflation and no flat precision")
        if self.key_evidence and (self.residual == "polar_obs" or self.inflation is not None):
            raise ValueError("key_evidence needs Sigma_n = forcing + eta^2 (no polar_obs, no inflation)")
        if self.residual == "polar_obs" and (self.inflation is not None or self.weight != "robust"
                                             or self.prior not in ("tokens", "none")):
            raise ValueError("residual='polar_obs' needs no inflation, weight='robust' and prior 'tokens' or 'none'")
        if (self.polar_magnitude != "token" or self.polar_test != "total") and self.residual != "polar_obs":
            raise ValueError("polar_magnitude and polar_test apply to residual='polar_obs' only")
        # the relevance also takes the cross-term residual (ablation A14) and flat precision (A5), explicit kernel
        if self.residual in ("dot", "dot_noE") and (self.inflation is not None or self.robust_weight
                                                    or self.weight not in ("robust", "relevance", "rare_relevance")):
            raise ValueError(f"residual={self.residual!r} needs no inflation and the exponential weight (robust_weight=False)")
        if self.flat_precision and (self.inflation is not None
                                    or self.weight not in ("robust", "relevance", "rare_relevance")):
            raise ValueError("flat_precision needs no inflation and weight 'robust', 'relevance' or 'rare_relevance'")

        default_address = (self.address_decay, self.address_lag_variance, self.background) == ("none", True, True)
        if self.address_decay not in ("none", "shared") or (not default_address and not self.split_dynamics):
            raise ValueError("address_decay, address_lag_variance and background apply to split_dynamics")
        # the address test is flat (s_a = eta_a^2) under persistent addressing or without the address lag variance
        flat_address = self.address_decay == "none" or not self.address_lag_variance
        # split_dynamics: the relevance (DKA's stick-breaking ladder: the dot weight), the Euclidean or cross-term
        # (M17) residual; on kernel 'triton' the Gaussian f with the Euclidean residual, the rare limit (DKA-C also
        # the sigmoid, M1), a value decay mu_h > 0 except on the ladder, and without the background (M15) a flat
        # address test; a learned value decay (M13) only with persistent addressing (the address decay is fixed)
        dkac = type(self) is DKACConfig
        if self.split_dynamics and (
                self.weight not in ("relevance", "rare_relevance", "dot") or (self.weight == "dot" and dkac)
                or self.key_noise == "magnitude" or self.residual not in ("euclidean", "dot") or self.qk_norm
                or (self.static_heads and self.address_decay != "none")   # (static heads: persistent addressing,
                # whose address block sets the background without any value decay)
                or self.kernel not in ("explicit", "triton")
                or (not self.background and (self.weight != "rare_relevance" or self.relevance_prior != "head"))
                or (self.learn_decay and self.address_decay != "none")
                or (self.kernel == "triton" and (self.robust_weight or self.residual != "euclidean"
                                                 or (self.weight == "relevance" and not dkac)
                                                 or (self.zero_decay and self.weight != "dot")
                                                 or (not self.background and not flat_address)))):
            raise ValueError("split_dynamics needs the relevance (DKA's ladder: the dot weight) with the Euclidean or "
                             "cross-term residual, no magnitude key noise or qk_norm, static heads only with address_decay='none', background=False "
                             "only in the rare limit with zeta per head, learn_decay only with address_decay='none'; on "
                             "kernel 'triton' the Gaussian f, the Euclidean residual, the rare limit (DKA-C: also the "
                             "sigmoid), mu_h > 0 off the ladder and, without the background, a flat address test")

    def windows(self, mu):
        """The per-head windows of config.window (time units): W_h = window_horizons / mu_h, capped at window_cap."""
        w = self.window_horizons / mu
        return w if self.window_cap is None else w.clamp(max=float(self.window_cap))

    @classmethod
    def from_args(cls, args, d_model, n_heads, head_dim, **extra):
        """
        Build a config from the argparse-style `args` of the presets and notebooks. The dynamics and noise
        flags are shared with RFAConfig.from_args; DKA-C's own are dka_prior, dka_init_prior_weight,
        dka_init_prior_var, dka_inflation, dka_learn_inflation, dka_saturation and dka_learn_saturation. The S_bar calibration ("window") uses
        the training length args.seq_len.
        """
        for name, default in _RFA_ONLY_ARGS.items():
            if getattr(args, name, default) != default:
                raise ValueError(f"args.{name}={getattr(args, name)!r} is an RFA ablation with no DKA-C counterpart.")
        if getattr(args, "scale_decay_by_time_interval", False):
            decay_scale = args.max_fixed_decay / (args.seq_len - 1)
        else:
            decay_scale = getattr(args, "dka_decay_scale", 1.0)   # < 1: every horizon longer, rotations unchanged
        use_sc = args.use_SC_RoPE
        return cls(
            d_model=d_model, n_heads=n_heads, head_dim=head_dim,
            frequency_init="spectral" if use_sc else "rope",
            decay_init=getattr(args, "dka_decay_init", None)
                       or ("log_linear" if (args.use_log_linear_decay and not use_sc) else "spectral"),
            damping=args.damping,
            zero_decay_frac=args.zero_frac,
            decay_scale=decay_scale,
            omega_rescale=args.omega_rescale,
            rope_base=getattr(args, "rope_base", 10000.0),
            paired_frequencies=not getattr(args, "no_lift", False),
            learn_rotations=args.learn_rotations,
            process_noise="steady_state" if args.use_ss_process_noise else "variance",
            init_steady_state_var=args.target_ss_process_var,
            init_measurement_var=args.target_measurement_var,
            robust_weight=args.use_robust_weight,
            weight=getattr(args, "dka_weight", "robust"),
            init_relevance_logit=getattr(args, "dka_init_relevance_logit", 0.0),
            relevance_prior=getattr(args, "dka_relevance_prior", "head"),
            obs_gain=getattr(args, "dka_obs_gain", None),
            gain_max=getattr(args, "dka_gain_max", 2.0),
            prior=getattr(args, "dka_prior", "tokens"),
            init_prior_weight=getattr(args, "dka_init_prior_weight", 1.0),
            calibration_length=args.seq_len,
            init_prior_var=getattr(args, "dka_init_prior_var", 1.0),
            inflation=getattr(args, "dka_inflation", None),
            learn_inflation=getattr(args, "dka_learn_inflation", True),
            saturation=getattr(args, "dka_saturation", None),
            learn_saturation=getattr(args, "dka_learn_saturation", True),
            far_evidence=getattr(args, "dka_far_evidence", False),
            static_heads=getattr(args, "dka_static_heads", 0),
            brownian_static=getattr(args, "dka_brownian_static", False),
            length_temper=getattr(args, "dka_length_temper", "default"),
            length_prior=getattr(args, "dka_length_prior", False),
            temperature=getattr(args, "dka_temperature", False),
            output=getattr(args, "dka_output", "innovation"),
            step_gain=getattr(args, "dka_step_gain", False),
            lean_params=getattr(args, "dka_lean_params", False),
            transition_dt=1.0 / args.num_blocks if getattr(args, "dka_transition", False) else None,
            transition_paper=getattr(args, "dka_transition_paper", False),
            clock=getattr(args, "dka_clock", None),
            clock_k=getattr(args, "dka_clock_k", 3.0),
            clock_weight=getattr(args, "dka_clock_weight", 0.0),
            rotate_values=getattr(args, "rotate_values", True),
            value_rotation=getattr(args, "dka_value_rotation", 1.0),
            learn_value_rotation=getattr(args, "dka_learn_value_rotation", False),
            zero_rotations=getattr(args, "zero_rotations", False),
            qk_norm=getattr(args, "dka_qk_norm", False),
            prope_length=getattr(args, "prope_length", None),
            decay_cap=getattr(args, "dka_decay_cap", None),
            decay_floor=getattr(args, "dka_decay_floor", None),
            window=getattr(args, "dka_window", False),
            residual=getattr(args, "dka_residual", "euclidean"),
            polar_forcing=getattr(args, "dka_polar_forcing", "constant"),
            polar_magnitude=getattr(args, "dka_polar_magnitude", "token"),
            polar_test=getattr(args, "dka_polar_test", "total"),
            flat_precision=getattr(args, "dka_flat_precision", False),
            zero_decay=getattr(args, "dka_zero_decay", False),
            pure_rotation=getattr(args, "dka_pure_rotation", False),
            plain_values=getattr(args, "dka_plain_values", False),
            key_evidence=getattr(args, "dka_key_evidence", False),
            key_gain_cap=getattr(args, "dka_key_gain_cap", None),
            key_noise=getattr(args, "dka_key_noise", None),
            query_prior=getattr(args, "dka_query_prior", False),
            token_step=getattr(args, "dka_token_step", False),
            test_scale=getattr(args, "dka_test_scale", "sigma_n"),
            learn_decay=getattr(args, "dka_learn_decay", False),
            learn_decay_cap=getattr(args, "dka_learn_decay_cap", None),
            learn_decay_param=getattr(args, "dka_learn_decay_param", "softplus"),
            learn_decay_init=getattr(args, "dka_learn_decay_init", None),
            kernel=getattr(args, "dka_kernel", "explicit"),
            window_horizons=getattr(args, "dka_window_horizons", 5.0),
            window_cap=(args.seq_len if getattr(args, "dka_window_cap", None) == "L"       # "L": the training length
                        else getattr(args, "dka_window_cap", None)),
            split_dynamics=getattr(args, "dka_split_dynamics", False),
            address_decay=getattr(args, "dka_address_decay", "none"),
            address_lag_variance=getattr(args, "dka_address_lag_variance", True),
            background=getattr(args, "dka_background", True),
            epsilon=args.epsilon,
            **extra,                                 # a subclass's own fields (DKAConfig), validated together
        )


# DKA-C options that the exact estimator does not implement: each must keep its DKACConfig default
_DKA_UNSUPPORTED = ("inflation", "saturation", "far_evidence", "brownian_static", "transition_dt", "clock", "residual", "polar_forcing", "polar_magnitude",
                    "polar_test", "test_scale", "pure_rotation", "plain_values", "key_evidence",
                    "key_gain_cap", "query_prior", "lean_params", "zero_decay_frac")


@dataclass(frozen=True)
class DKAConfig(DKACConfig):
    """
    Configuration of a multi-head Isotropic DKA layer, the exact estimator (Dynamical_Kernel_Attention.tex, Section
    "Exact Estimator (DKA)" and Algorithm "DKA"; derivations in Kalman Kernel Attention.tex, where it was called KKA).
    DKA shares DKA-C's dynamics, noise model, residual, robust weights, proximal prior, temperature and step gain, so
    every DKACConfig field it supports keeps its meaning; DKA differs in how retained evidence is pooled (a Kalman
    filter along each query's row). Decaying heads only. kernel: "explicit" (the weights materialized) or "triton" (the
    fused kernel, dka/fused_dka.py; the lean variant, proximal anchor, no per-pair diagnostics). The lean variant
    (flat_precision with the exponential weight, robust_weight=False) tests each residual against eta^2 at every lag
    with the weight exp(-tau R^2 / (nu eta^2)), as DKA-C's; unlike DKA-C's, the forcing (v_inf) still matters, in the
    filter, so lean_params does not apply.

        variance: the row recursion. "chunked" = exact, as a chunked Moebius scan (default); "loop" = exact, one key
                  at a time (reference); "adjoint" = "chunked" with a hand-written backward (the adjoint
                  recursion), the same values and gradients with much less memory; "frozen" = the
                  unit-reliability filter's variance shared by all rows, so each gain depends only on its pair
                  (stick-breaking with DKA's logits; the paper's frozen-variance variant)
        chunk:    chunk size of the "chunked" and "adjoint" scans
        anchor:   "proximal" = the current estimate is a proximal prior and the update is the proximal step with
                  the exact information (the paper); "observation" = the current estimate is the row's last
                  observation with noise gamma^2, and the output is the filter's mean (an ablation, not in the paper)
    """

    damping: float = 1.0             # the default spectrum: RoPE's base with b = 1 (DKACConfig keeps 0.05)
    # "constant" (the stick-breaking ladder): Sigma^- = eta^2 before every key, so K = w / (1 + w) = sigmoid(log w)
    # depends only on its pair (no recursion, no retained evidence)
    variance: Literal["chunked", "loop", "adjoint", "frozen", "constant"] = "chunked"
    chunk: int = 16
    anchor: Literal["proximal", "observation"] = "proximal"
    # The stick-breaking ladder's last step: the query's own key is not scored (K_ii = 0, keys j < i only)
    exclude_current: bool = False
    # Tiled DKA (Appendix "Tiled Filtering", 2026-12-24): keys in tiles of this width on the absolute key grid; each
    # row runs the exact recursion over its own tile and the one before and pools every earlier tile into one Kalman
    # update (Eq. block_update). None: per-token DKA. Tile 1, or a tile >= N, is per-token DKA exactly
    tile: Optional[int] = None
    # How a pooled key's precision about the tile's last state is read (2026-12-24, the user: "exact"): "exact" = the
    # single key's conditional, a_ij = 1 / (R_ij + v_inf (1 - E_ej^2)) (its noise plus the drift from t_j to t_e, as
    # per-token DKA's own measurement model); "weighted" = DKA-C's tempered likelihood, a_ij = w_ij / s_ej (the
    # comparison of Phase 2). Both are 1 / R_ij at lag 0, so tile 1 is per-token DKA either way
    tile_pool: Literal["exact", "weighted"] = "exact"

    def __post_init__(self):
        super().__post_init__()
        if self.tile_pool not in ("exact", "weighted"):
            raise ValueError(f"unknown tile_pool {self.tile_pool!r}")
        if self.tile is not None and (self.tile < 1 or self.anchor != "proximal"
                                      or self.variance not in ("chunked", "loop", "adjoint")
                                      or self.output == "filter_mean" or self.exclude_current):
            raise ValueError("tile needs tile >= 1, anchor='proximal', an exact variance ('chunked', 'loop', "
                             "'adjoint') and the proximal output")
        if self.tile is not None and self.kernel == "triton" and (
                self.tile not in (16, 32, 64) or self.weight != "rare_relevance" or not self.split_dynamics
                or self.tile_pool != "exact" or self.learn_decay):
            raise ValueError("the fused tiled kernel (dka/fused_tiled_dka.py) needs tile 16, 32 or 64, the rare "
                             "relevance with split_dynamics, tile_pool='exact' and fixed decays")
        defaults = {f.name: f.default for f in fields(DKACConfig)}
        changed = [n for n in _DKA_UNSUPPORTED if getattr(self, n) != defaults[n]]
        if changed:
            raise ValueError(f"DKA (exact pooling) does not implement the DKA-C options {changed}")
        if self.length_temper not in (None, "static"):   # (static heads: E = 1 and no forcing, so DKA's recursion
            # is DKA-C's pooling and they run through DKA-C's kernel, which takes one beta per row)
            raise ValueError("DKA sharpens its static heads only (length_temper='static')")
        if self.weight == "mixture":
            raise ValueError("DKA's weights are 'robust', 'relevance' or 'rare_relevance' (not the DKA-C 'mixture')")
        if self.weight != "robust" and self.anchor != "proximal":
            raise ValueError("the relevance needs anchor='proximal' (its background is the key's stationary law)")
        if self.prior == "window":
            raise ValueError("prior='window' calibrates DKA-C's composite evidence; use 'tokens' or 'direct'")
        if self.anchor == "observation" and (self.prior == "none" or self.output != "innovation"
                                             or self.flat_precision):
            raise ValueError("the observation variant needs gamma^2 (the anchor's noise; prior='none' has none), "
                             "outputs the innovation m_i - V_i, and scores against Sigma_n (no flat precision)")
        if self.variance not in ("chunked", "loop", "adjoint", "frozen", "constant") \
                or self.anchor not in ("proximal", "observation"):
            raise ValueError(f"unknown variance {self.variance!r} or anchor {self.anchor!r}")
        ladder = (self.variance == "constant" or self.weight == "dot" or self.output == "filter_mean"
                  or self.exclude_current or self.zero_decay)
        sb_fused = self.variance == "constant" and self.weight == "dot" and self.output == "filter_mean"
        if ladder and (self.kernel not in ("explicit",) + (("triton",) if sb_fused else ()) or self.anchor != "proximal"):
            raise ValueError("the stick-breaking ladder's options run on kernel='explicit' with anchor='proximal' "
                             "(kernel='triton' from the filter-mean rung on: constant variance, dot logit, filter mean)")
        if self.window and (self.zero_decay or self.anchor != "proximal" or not self.window_horizons > 0):
            raise ValueError("window needs mu > 0 in every head, anchor='proximal' and window_horizons > 0")
        if self.zero_decay and not (self.variance == "constant" and self.weight == "dot"):
            raise ValueError("zero_decay (mu = 0: no stationary law) needs variance='constant' and weight='dot'")
        if self.chunk < 1:
            raise ValueError(f"chunk must be positive, got {self.chunk}")
        if self.split_dynamics and self.flat_precision:
            raise ValueError("flat_precision flattens DKA's test, which split_dynamics already takes from the address "
                             "block; the value block's lag variance is the filter's (v_inf,v), so M16 is DKA-C's only")
        if self.kernel not in ("explicit", "triton"):
            raise ValueError(f"DKA's kernel is 'explicit' or 'triton', got {self.kernel!r}")
        if self.kernel == "triton" and self.anchor != "proximal":
            raise ValueError("kernel='triton' computes the proximal update (anchor='proximal')")

    @classmethod
    def from_args(cls, args, d_model, n_heads, head_dim):
        """DKACConfig.from_args (the dynamics, noise, prior, temperature and step-gain flags are shared), plus
        dka_variance, dka_chunk, dka_anchor, dka_exclude_current and dka_tile."""
        return super().from_args(args, d_model, n_heads, head_dim, variance=getattr(args, "dka_variance", "chunked"),
                                 chunk=getattr(args, "dka_chunk", 16), anchor=getattr(args, "dka_anchor", "proximal"),
                                 exclude_current=getattr(args, "dka_exclude_current", False),
                                 tile=getattr(args, "dka_tile", None),
                                 tile_pool=getattr(args, "dka_tile_pool", "exact"))


# RFA ablation flags (args name -> RFA default) that have no DKA-C counterpart
_RFA_ONLY_ARGS = {"additive_bias_type": 1, "multiplicative_bias_type": 1, "use_full_residual_norm": 1,
                  "lambda_real_zero": False,
                  "zero_process_noise": False, "zero_key_measurement_noise": False}

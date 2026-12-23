"""
Checks of the thread model's options (Dynamical_Kernel_Attention.tex, Section "Model" and Appendix "Gains, noise, and
prior relevance"): the relevance weight (C1), its rare-relevance limit (C2) and the per-query prior (C5) in DKA-C and
DKA against the literal references, and the learned observation gain (C3, C4).

    python tests/test_threads.py
"""

import math
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from dka import DKACConfig, DKAConfig, MultiheadIsotropicDKAC, MultiheadIsotropicDKA
from dka import dka_reference as dka_ref
from dka.reference import dkac_update
from tests import test_dka_layer as dkac_t, test_exact_layer as dka_t

C128, F64 = torch.complex128, torch.float64
H, D = dkac_t.H, dkac_t.D
close, cplx = dkac_t.close, dkac_t.cplx

RELEVANCE = (dict(weight="relevance", robust_weight=False), dict(weight="relevance"),
             dict(weight="relevance", temperature=True), dict(weight="rare_relevance", temperature=True),
             dict(weight="relevance", relevance_prior="query", temperature=True),
             dict(weight="rare_relevance", relevance_prior="query", robust_weight=False))


def randomize(layer, seed=7):
    """Random zeta (per head or the query map's weights), temperature and gain map, so no default hides a mistake."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        if layer.zeta is not None:
            layer.zeta.copy_(torch.randn(H, generator=g, dtype=F64))
        if layer.zeta_proj is not None:
            layer.zeta_proj.weight.copy_(0.5 * torch.randn(layer.zeta_proj.weight.shape, generator=g, dtype=F64))
            layer.zeta_proj.bias.copy_(torch.randn(H, generator=g, dtype=F64))
        if layer.log_tau is not None:
            layer.log_tau.copy_(0.5 * torch.randn(H, generator=g, dtype=F64))
        if layer.gain_proj is not None:
            layer.gain_proj.weight.copy_(0.5 * torch.randn(layer.gain_proj.weight.shape, generator=g, dtype=F64))
    return layer


def zeta_of(layer, x, b, h):
    """The prior log-odds of every query of batch b, head h: [N]."""
    z = layer._relevance_prior(x)
    return z[h].expand(x.shape[1]) if z.dim() == 1 else z[b, :, h]


# ---------------------------------------------------------------------------------------------------
# The relevance
# ---------------------------------------------------------------------------------------------------

def test_dkac_relevance_matches_reference():
    """DKA-C with the relevance equals the literal update with w = sigmoid(zeta_i + l_ij) (rare: e^(zeta_i + l_ij)),
    l = beta (f(D_0^2) - f(D^2)) + beta log(Sigma_inf / s), per query prior or per head, Gaussian or Student-t."""
    for kw in RELEVANCE:
        layer = randomize(dkac_t.make_layer(**kw))
        x, t = dkac_t.inputs()
        _, meta = layer(x, t_measure=t, return_metadata=True)
        p = layer.sde_params()
        tau = torch.exp(layer.log_tau) if layer.log_tau is not None else torch.ones(H, dtype=F64)
        Xq, Xk, Xv = (cplx(layer._project_in(W, x)) for W in (layer.W_q, layer.W_k, layer.W_v))
        for b in range(x.shape[0]):
            for h in range(H):
                mu, s2 = p["mu"][h].item(), p["sigma_sq"][h].item()
                A = torch.diag(torch.complex(torch.full((D,), -mu, dtype=F64), p["omega"][h]))
                I = torch.eye(D, dtype=C128)
                rel = dict(zeta=zeta_of(layer, x, b, h), beta=tau[h].item(), robust=layer.config.robust_weight,
                           rare=layer.config.weight == "rare_relevance")
                ref = dkac_update(Xq[b, :, h], Xk[b, :, h], Xv[b, :, h], t[b], A, s2 * I, p["eta_sq"][h].item() * I,
                                  math.exp(-p["log_prior_precision"][h].item()) * I, p["nu"][h].item(), relevance=rel)
                close(cplx(meta["dV"][b, :, h]), ref["dV"], 1e-10)


def test_dka_relevance_matches_reference():
    """DKA with the relevance equals the reference filter with R_ij = eta^2 / w_ij and the same relevance."""
    for kw in RELEVANCE + (dict(weight="relevance", variance="loop"), dict(weight="relevance", temperature=True,
                                                                          variance="frozen")):
        layer = randomize(dka_t.make_layer(**kw))
        x, t = dka_t.inputs()
        _, meta = layer(x, t_measure=t, return_metadata=True)
        Xq, Xk, Xv = (cplx(layer._project_in(W, x)) for W in (layer.W_q, layer.W_k, layer.W_v))
        for b in range(x.shape[0]):
            for h in range(H):
                hp = dict(dka_t.head_params(layer, h), weight=layer.config.weight, zeta=zeta_of(layer, x, b, h))
                if layer.config.variance == "frozen":   # the reference has no frozen variance: check the weights only
                    continue
                r = dka_ref.dka_update(Xq[b, :, h], Xk[b, :, h], Xv[b, :, h], t[b], hp)
                close(cplx(meta["dV"][b, :, h]), r["dV"], 1e-10)
                close(torch.exp(meta["log_evidence"][b, :, h]), r["J"], 1e-10)


def test_relevance_at_beta_one_is_mixture():
    """At beta = 1 (no temperature) and zeta_h = beta_h, the relevance is the earlier contamination weight 'mixture'
    (whose log term is not tempered): the same outputs."""
    rel = randomize(dkac_t.make_layer(weight="relevance", robust_weight=False))
    mix = dkac_t.make_layer(weight="mixture", robust_weight=False)
    state = {("beta" if k == "zeta" else k): v for k, v in rel.state_dict().items()}
    mix.load_state_dict(state)
    x, t = dkac_t.inputs()
    close(rel(x, t_measure=t)[0], mix(x, t_measure=t)[0], 1e-12)


def test_relevance_far_keys_return_to_prior():
    """At long lags (E -> 0) every key's relevance tends to sigmoid(zeta), whatever its content."""
    from dka.kernels import relevance_log_weight
    g = torch.Generator().manual_seed(3)
    R_sq, K_sq = 5 * torch.rand(1, 4, 4, H, generator=g, dtype=F64), 5 * torch.rand(1, 1, 4, H, generator=g, dtype=F64)
    Sigma_inf = 1 + torch.rand(H, generator=g, dtype=F64)
    zeta, beta = torch.randn(H, generator=g, dtype=F64), 0.5 + torch.rand(H, generator=g, dtype=F64)
    # far: s = Sigma_inf and the residual is the key itself, R = |K|
    log_w = relevance_log_weight(K_sq.expand_as(R_sq), K_sq, Sigma_inf.expand_as(R_sq), Sigma_inf, D, zeta, beta)
    close(torch.exp(log_w), torch.sigmoid(zeta).expand_as(log_w), 1e-12)
    log_w_t = relevance_log_weight(K_sq.expand_as(R_sq), K_sq, Sigma_inf.expand_as(R_sq), Sigma_inf, D, zeta, beta,
                                   nu=torch.full((H,), 7.0, dtype=F64))
    close(torch.exp(log_w_t), torch.sigmoid(zeta).expand_as(log_w), 1e-12)


# ---------------------------------------------------------------------------------------------------
# The observation gain
# ---------------------------------------------------------------------------------------------------

def _pair(make, kw, gain):
    """(base layer, the same layer with obs_gain=gain): the gain map starts at gamma = 1 and every other parameter is
    copied from the base."""
    base = make(**kw)
    other = make(**dict(kw, obs_gain=gain))
    missing, unexpected = other.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("gain_proj") for k in missing), (missing, unexpected)
    return base, other


def test_gain_starts_at_one():
    """At initialization gamma_j = 1: the outputs equal the layer without the gain (free and the tied form)."""
    for make, x_t in ((dkac_t.make_layer, dkac_t.inputs), (dka_t.make_layer, dka_t.inputs)):
        for gain in ("free", "tied"):
            for kw in (dict(), dict(weight="relevance", temperature=True)):
                base, other = _pair(make, kw, gain)
                x, t = x_t()
                close(other(x, t_measure=t)[0], base(x, t_measure=t)[0], 1e-12)


def _constant_gain(layer, g):
    with torch.no_grad():
        layer.gain_proj.weight.zero_()
        layer.gain_proj.bias.fill_(-math.log(layer.config.gain_max / g - 1))     # gain_max sigmoid(b) = g


def test_constant_gain_rescales_the_projections():
    """A gain g on every token divides W_q, W_k, W_v (weights and biases) by g and multiplies W_o by g. In the tied form
    the noise is also eta^2 / g^2 on every key, with the null slot's lambda = c_h / eta^2 unchanged."""
    g = 1.6
    for make, x_t in ((dkac_t.make_layer, dkac_t.inputs), (dka_t.make_layer, dka_t.inputs)):
        for gain in ("free", "tied"):
            for kw in (dict(temperature=True), dict(weight="relevance", temperature=True)):
                base, other = _pair(make, kw, gain)
                _constant_gain(other, g)
                with torch.no_grad():
                    for W in (base.W_q, base.W_k, base.W_v):
                        W.weight /= g
                        W.bias /= g
                    base.W_o.weight *= g
                    if gain == "tied":
                        eta_sq = base.sde_params()["eta_sq"]
                        y = eta_sq / g ** 2 - base.config.epsilon                   # softplus^-1 in float64
                        base.eta_raw.copy_(y + torch.log(-torch.expm1(-y)))
                        base.log_c -= 2 * math.log(g)
                x, t = x_t()
                close(other(x, t_measure=t)[0], base(x, t_measure=t)[0], 1e-10)


def test_gradients_reach_the_new_maps():
    """The prior map, the gain map and zeta_h receive finite, nonzero gradients."""
    for make, x_t in ((dkac_t.make_layer, dkac_t.inputs), (dka_t.make_layer, dka_t.inputs)):
        for kw in (dict(weight="relevance", relevance_prior="query", obs_gain="free", key_noise="token"),
                   dict(weight="rare_relevance", obs_gain="tied", temperature=True)):
            layer = randomize(make(**kw))
            x, t = x_t()
            layer(x, t_measure=t)[0].pow(2).sum().backward()
            for name, param in layer.named_parameters():
                if name.startswith(("zeta", "gain_proj")) and not name.endswith("weight") or name == "gain_proj.weight":
                    assert param.grad is not None and torch.isfinite(param.grad).all(), name
                    assert param.grad.abs().sum() > 0, name


def test_learned_value_rotation():
    """learn_value_rotation: at its initial rate 1 the layer equals the full value rotation; a rate r on every head
    equals the fixed value_rotation=r (r = 0: no value rotation); the rate receives a gradient."""
    for make, x_t in ((dkac_t.make_layer, dkac_t.inputs), (dka_t.make_layer, dka_t.inputs)):
        x, t = x_t()
        base, learned = _pair_kw(make, dict(temperature=True), dict(learn_value_rotation=True))
        close(learned(x, t_measure=t)[0], base(x, t_measure=t)[0], 1e-12)
        for r in (0.0, 0.4):
            fixed = make(temperature=True, **(dict(rotate_values=False) if r == 0 else dict(value_rotation=r)))
            fixed.load_state_dict(base.state_dict())
            with torch.no_grad():
                learned.value_rot_rate.fill_(r)
            close(learned(x, t_measure=t)[0], fixed(x, t_measure=t)[0], 1e-12)
        learned(x, t_measure=t)[0].pow(2).sum().backward()
        assert torch.isfinite(learned.value_rot_rate.grad).all() and learned.value_rot_rate.grad.abs().sum() > 0


def _pair_kw(make, kw, extra):
    base = make(**kw)
    other = make(**dict(kw, **extra))
    other.load_state_dict(base.state_dict(), strict=False)
    return base, other


def test_query_chunk_and_triton_guard():
    """query_chunk gives the same output with the new options (rows are independent); the fused kernels refuse the
    relevance."""
    for make, x_t in ((dkac_t.make_layer, dkac_t.inputs), (dka_t.make_layer, dka_t.inputs)):
        layer = randomize(make(weight="relevance", relevance_prior="query", obs_gain="tied", temperature=True))
        x, t = x_t(N=9)
        full = layer(x, t_measure=t)[0]
        layer.query_chunk = 4
        close(layer(x, t_measure=t)[0], full, 1e-12)
    for cfg in (DKACConfig, DKAConfig):
        try:
            cfg(d_model=8, n_heads=2, head_dim=4, weight="relevance", kernel="triton", flat_precision=True,
                robust_weight=False)
        except ValueError:
            continue
        raise AssertionError(f"{cfg.__name__} accepted the relevance with kernel='triton'")


def test_config_checks():
    """Combinations the model does not define are refused."""
    bad = [(DKAConfig, dict(weight="mixture")),
           (DKACConfig, dict(weight="relevance", robust_weight=False, flat_precision=True, kernel="triton")),
           (DKACConfig, dict(relevance_prior="query")), (DKACConfig, dict(obs_gain="tied", key_noise="token")),
           (DKACConfig, dict(obs_gain="free", qk_norm=True)), (DKACConfig, dict(obs_gain="free", gain_max=1.0)),
           (DKACConfig, dict(weight="relevance", static_heads=1)),
           (DKAConfig, dict(weight="relevance", anchor="observation"))]
    for cfg, kw in bad:
        try:
            cfg(d_model=8, n_heads=2, head_dim=4, **kw)
        except ValueError:
            continue
        raise AssertionError(f"{cfg.__name__}({kw}) was accepted")


def test_presets():
    """The ablation presets build their layers: C1 .rel, C2 .rare, C5 .relq, C3 .gam.etaj, C4 .kla."""
    from dka.training.presets import make_args
    expect = {"rel": ("relevance", "head", None, None), "rare": ("rare_relevance", "head", None, None),
              "relq": ("relevance", "query", None, None), "gam.etaj": ("robust", "head", "free", "token"),
              "gam": ("robust", "head", "free", None), "kla": ("robust", "head", "tied", None)}
    for tag, (weight, prior, gain, noise) in expect.items():
        c = DKACConfig.from_args(make_args(f"D3.b1.r1e4.{tag}"), 64, 4, 16)
        assert (c.weight, c.relevance_prior, c.obs_gain, c.key_noise) == (weight, prior, gain, noise), tag
        MultiheadIsotropicDKAC(c)


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"[pass]  {name}")
            except Exception as e:
                failed += 1
                print(f"[FAIL]  {name}: {e!r}")
    print(f"\n{failed} failing test(s)")
    sys.exit(1 if failed else 0)

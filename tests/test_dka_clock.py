"""
Checks of the content-driven clock (dka/clock.py; paper, Appendix "Content-Driven Clock"), explicit kernel:
at initialization (s = 1) the clocked layer is the token-clock layer; the clock lag T_i - T_j sums the steps of
tokens j+1..i (FoX's convention); each head computes exactly the irregular-time update at its own clock times;
length tempering counts m_eff = sum_{j <= i} h_ij in clock time; the window penalty; configuration guards.

    python tests/test_dka_clock.py
"""

import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from dka import DKACConfig
from dka.clock import window_penalty
from dka.dkac_attention import MultiheadIsotropicDKAC

F64 = torch.float64
D_MODEL, H, D = 12, 3, 4

# The variants the clock runs under: the full DKA-C (Student-t weight, Sigma_n growing with lag), and the lean DKA-C of
# the clock experiments (flat precision, exponential weight) with a static head, tempered in it or in every head
CONFIGS = {
    "full": dict(temperature=True),
    "lean.static.ts": dict(flat_precision=True, robust_weight=False, temperature=True, static_heads=1,
                           length_temper="static"),
    "lean.static.ta": dict(flat_precision=True, robust_weight=False, temperature=True, static_heads=1,
                           length_temper="all"),
}


def close(a, b, tol):
    err = (a - b).abs().max().item()
    assert err <= tol, f"max abs error {err:.3e} > {tol:.1e}"


def make_pair(kw, seed=0, random_clock=False):
    """(clocked, token-clock) float64 layers with the same weights; per-head scalars randomized, the static heads'
    mu = 0 kept. random_clock: clock weights drawn so that the steps vary from token to token (about 0.1 to 5)."""
    torch.manual_seed(seed)
    clocked = MultiheadIsotropicDKAC(DKACConfig(d_model=D_MODEL, n_heads=H, head_dim=D, clock="shared", **kw)).double()
    g = torch.Generator().manual_seed(seed + 100)
    with torch.no_grad():
        for name in ("sigma_raw", "eta_raw", "nu_raw", "log_c", "log_tau"):
            par = getattr(clocked, name, None)
            if isinstance(par, torch.nn.Parameter):
                par.add_(0.5 * torch.randn(par.shape, generator=g, dtype=F64))
        if clocked.temper_slope is not None:
            clocked.temper_slope.copy_(torch.randn(H, generator=g, dtype=F64))
        mu = clocked.mu
        mu.copy_(torch.where(mu > 0, 0.05 + torch.rand(H, generator=g, dtype=F64), mu))
        if random_clock:
            clocked.clock.proj.weight.copy_(0.4 * torch.randn(H, D_MODEL, generator=g, dtype=F64))
            clocked.clock.proj.bias.copy_(0.3 * torch.randn(H, generator=g, dtype=F64))
    ref = MultiheadIsotropicDKAC(DKACConfig(d_model=D_MODEL, n_heads=H, head_dim=D, **kw)).double()
    missing, unexpected = ref.load_state_dict(clocked.state_dict(), strict=False)
    assert not missing and all(k.startswith("clock.") for k in unexpected), (missing, unexpected)
    return clocked, ref


def inputs(B=2, N=9, seed=1):
    return torch.randn(B, N, D_MODEL, generator=torch.Generator().manual_seed(seed), dtype=F64)


def head_only(layer, h):
    """Keep only head h's columns of W_o, so the layer's output is head h's contribution."""
    with torch.no_grad():
        w = layer.W_o.weight.view(D_MODEL, 2, H, D)
        keep = torch.zeros(1, 1, H, 1, dtype=F64)
        keep[0, 0, h] = 1
        w.mul_(keep)
        layer.W_o.bias.zero_()


# ---------------------------------------------------------------------------------------------------

def test_clock_parameters():
    """The clock adds one projection per layer: H (d_model + 1) parameters, s = 1 at initialization."""
    for kw in CONFIGS.values():
        clocked, ref = make_pair(kw)
        extra = sum(p.numel() for p in clocked.parameters()) - sum(p.numel() for p in ref.parameters())
        assert extra == H * (D_MODEL + 1), extra
        T, s = clocked.clock(inputs(), clocked.mu)
        close(s, torch.ones_like(s), 1e-9)          # the bias softplus^-1(1) is stored in float32 before .double()


def test_clock_at_init_is_the_token_clock():
    """With s = 1 the clock lags are the token lags, so the clocked layer computes the parent's output."""
    for name, kw in CONFIGS.items():
        clocked, ref = make_pair(kw)
        x = inputs()
        for causal in (True, False):
            a, _ = clocked(x, causal=causal)
            b, _ = ref(x, causal=causal)
            close(a, b, 1e-8)                       # s = 1 - O(1e-10) (float32 bias), so lags differ by O(1e-9)


def test_clock_lag_convention():
    """T_i - T_j = sum_{l = j+1}^{i} s_l: the query token's step counts, the key's does not (FoX)."""
    clocked, _ = make_pair(CONFIGS["full"], random_clock=True)
    T, s = clocked.clock(inputs(), clocked.mu)
    N = T.shape[1]
    for i in range(N):
        for j in range(i + 1):
            close(T[:, i] - T[:, j], s[:, j + 1:i + 1].sum(dim=1), 1e-12)
    assert s.std() > 0.3, "the clock steps should vary for this test"


def test_clock_static_heads_keep_token_clock():
    """Static heads (mu = 0) have no clock: s = 1 whatever the token."""
    clocked, _ = make_pair(CONFIGS["lean.static.ts"], random_clock=True)
    T, s = clocked.clock(inputs(), clocked.mu)
    static = clocked.mu == 0
    assert static.sum() == 1
    close(s[..., static], torch.ones_like(s[..., static]), 0)


def test_clock_is_irregular_time_per_head():
    """Each head computes the update with irregular times t = its own clock times T[:, :, h] (the established
    t_measure path): E, Sigma_n and the rotation all use the clock lag. (Length tempering is checked separately.)"""
    for name in ("full", "lean.static.ts"):
        kw = dict(CONFIGS[name], length_temper=None)
        x = inputs()
        for h in range(H):
            clocked, ref = make_pair(kw, random_clock=True)
            head_only(clocked, h), head_only(ref, h)
            T, _ = clocked.clock(x, clocked.mu)
            for causal in (True, False):
                a, _ = clocked(x, causal=causal)
                b, _ = ref(x, t_measure=T[:, :, h], causal=causal)
                close(a, b, 1e-10)


def test_clock_tempering_counts_clock_time():
    """Under a clock, m_eff,i = sum_{j <= i} h_ij = sum_{j <= i} exp(-2 mu_h (T_i - T_j)) (i + 1 in a static head)."""
    clocked, _ = make_pair(CONFIGS["lean.static.ta"], random_clock=True)
    seen = []
    orig = clocked._tau
    clocked._tau = lambda p, t, i0, i1, m_eff=None: (seen.append(m_eff), orig(p, t, i0, i1, m_eff))[1]
    x = inputs()
    clocked(x, causal=True)
    T, _ = clocked.clock(x, clocked.mu)
    lag = (T[:, :, None, :] - T[:, None, :, :]).clamp_min(0)                    # [B, N, N, H], i >= j
    causal = torch.tril(torch.ones(T.shape[1], T.shape[1], dtype=torch.bool))
    want = (torch.exp(-2 * clocked.mu * lag) * causal[None, :, :, None]).sum(dim=2)
    close(seen[0], want, 1e-10)
    static = clocked.mu == 0
    close(seen[0][..., static].squeeze(-1), torch.arange(1, T.shape[1] + 1, dtype=F64).expand(2, -1), 1e-12)


def test_clock_window_penalty():
    """0 at initialization (T_L = L), positive for a slowed clock with a gradient that speeds it up; training only,
    and only with clock_weight > 0."""
    kw = dict(CONFIGS["lean.static.ts"], clock_weight=1e-3)
    clocked, _ = make_pair(kw)
    x = inputs(N=16)
    clocked.train()
    _, info = clocked(x)
    assert 0 <= info["clock_penalty"].item() < 1e-9  # T_L = L up to the float32 bias, deficit O(1e-8) x 1e-3
    with torch.no_grad():
        clocked.clock.proj.bias.sub_(3.0)                                      # s = softplus(0.54 - 3) ~ 0.08
    _, info = clocked(x)
    pen = info["clock_penalty"]
    decaying = clocked.mu > 0
    T, _ = clocked.clock(x, clocked.mu)
    T_star = torch.clamp(3.0 / clocked.mu[decaying], max=16)
    close(pen, 1e-3 * (T_star - T[:, -1, decaying]).clamp_min(0).mean(0).sum(), 1e-12)
    assert pen.item() > 0
    pen.backward()
    grad = clocked.clock.proj.bias.grad
    assert (grad[decaying] < 0).all() and grad[~decaying].abs().max() == 0, grad
    clocked.eval()
    assert "clock_penalty" not in clocked(x)[1]
    off, _ = make_pair(CONFIGS["lean.static.ts"])
    off.train()
    assert "clock_penalty" not in off(x)[1]
    close(window_penalty(torch.arange(1, 17, dtype=F64)[None, :, None].expand(2, 16, H), clocked.mu, 3.0),
          torch.zeros((), dtype=F64), 0)


def test_clock_guards():
    for bad in (dict(kernel="triton", flat_precision=True, robust_weight=False), dict(kernel="flex"),
                dict(clock_weight=-1.0)):
        try:
            DKACConfig(d_model=D_MODEL, n_heads=H, head_dim=D, clock="shared", **bad)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    clocked, _ = make_pair(CONFIGS["full"])
    try:
        clocked(inputs(), t_measure=torch.arange(9, dtype=F64)[None].expand(2, -1))
        raise AssertionError("t_measure accepted with a clock")
    except ValueError:
        pass


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"[pass]  {name}")
            except Exception as e:
                failed += 1
                print(f"[FAIL]  {name}: {type(e).__name__}: {e}")
    print(f"\n{failed} failing test(s)")
    sys.exit(1 if failed else 0)

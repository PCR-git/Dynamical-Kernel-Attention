"""
Checks of the DKA model (Kalman Kernel Attention.tex) with the literal reference in dka/dka_reference.py.

Two kinds of check:
  * the reference against independent computations (Gaussian conditioning of each query's joint model,
    Monte Carlo simulation, DKA-C's own reference), so that it can be trusted;
  * the paper's lemmas, propositions and limits against the reference.

    python tests/test_exact_theory.py
"""

import math
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from dka.reference import dkac_update
from dka.dka_reference import (transport, step_noise, backward_variance, reliabilities, row_filter,
                               row_filter_info, row_likelihood_brute, dka_update, dka_observation_update,
                               dkac_static_update)

F64, C128 = torch.float64, torch.complex128


def close(a, b, tol=1e-9):
    a, b = (x if torch.is_tensor(x) else torch.tensor(x, dtype=C128 if isinstance(x, complex) else F64)
            for x in (a, b))
    err = (a - b).abs().max().item()
    assert err <= tol, f"max abs error {err:.3e} > {tol:.1e}"


def head(mu=0.3, d=3, seed=0, **kw):
    """Randomized head parameters (so that no default value hides a mistake)."""
    g = torch.Generator().manual_seed(seed)
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(1, generator=g, dtype=F64).item()
    p = dict(mu=mu, omega=torch.rand(d, generator=g, dtype=F64) * 1.5, var=u(0.3, 2.0), eta_sq=u(0.2, 1.0),
             gamma_sq=u(0.3, 3.0), nu=u(2.0, 8.0), tau=1.0)
    p.update(kw)
    return p


def tokens(N, d=3, seed=1, irregular=True):
    g = torch.Generator().manual_seed(seed)
    cplx = lambda: torch.complex(torch.randn(N, d, generator=g, dtype=F64), torch.randn(N, d, generator=g, dtype=F64))
    steps = 0.5 + torch.rand(N, generator=g, dtype=F64) if irregular else torch.ones(N, dtype=F64)
    return cplx(), cplx(), cplx(), torch.cumsum(steps, 0) - steps[0]


def random_w(N, seed=2, zero_frac=0.2):
    """Lower-triangular reliabilities in (0, 1] with some exact zeros (rejected) and ones."""
    g = torch.Generator().manual_seed(seed)
    w = torch.rand(N, N, generator=g, dtype=F64) ** 2
    w[torch.rand(N, N, generator=g) < zero_frac] = 0.0
    w[torch.rand(N, N, generator=g) < 0.1] = 1.0
    return w.tril()


def row_R(w, i, eta_sq):
    return [math.inf if w[i, j] == 0 else eta_sq / w[i, j].item() for j in range(i + 1)]


# ---------------------------------------------------------------------------------------------------
# The reference against independent computations
# ---------------------------------------------------------------------------------------------------

def test_backward_variance_closed_form():
    """B = Var(x_j | x_i) by conditioning equals v_inf (1 - E^2), and sigma^2 dt for zero-decay heads (Eq. split)."""
    p = head(mu=0.3)
    for dt in (0.0, 0.7, 3.0, 20.0):
        close(backward_variance(p, dt), p["var"] * (1 - math.exp(-2 * p["mu"] * dt)), 1e-12)
        close(backward_variance(head(mu=0.0), dt), head(mu=0.0)["var"] * dt, 1e-12)


def test_filter_matches_gaussian_conditioning():
    """The row filter (covariance and information forms) gives the same (J, g) as conditioning query i's joint
    Gaussian model directly, for irregular times and reliabilities including exact zeros and ones."""
    for seed in range(3):
        p = head(mu=0.15 + 0.2 * seed, seed=seed)
        Xq, Xk, Xv, t = tokens(7, seed=seed + 10)
        w = random_w(7, seed=seed + 20)
        out = {m: dka_update(Xq, Xk, Xv, t, p, w=w, method=m) for m in ("filter", "info", "brute")}
        for m in ("info", "brute"):
            close(out[m]["J"], out["filter"]["J"], 1e-9)
            close(out[m]["g"], out["filter"]["g"], 1e-9)
            close(out[m]["dV"], out["filter"]["dV"], 1e-9)
        for i in range(7):                                   # the information is the same in every mode
            Jk, _ = row_likelihood_brute(Xv[:i + 1], row_R(w, i, p["eta_sq"]), t[:i + 1], p)
            close(Jk, Jk[0].expand_as(Jk), 1e-10)


def test_diffuse_filter_matches_gaussian_conditioning():
    """Zero-decay heads: the information-form filter under the diffuse prior matches the backward random walk."""
    for seed in range(3):
        p = head(mu=0.0, seed=seed)
        Xq, Xk, Xv, t = tokens(7, seed=seed + 30)
        w = random_w(7, seed=seed + 40)
        a, b = dka_update(Xq, Xk, Xv, t, p, w=w, method="info"), dka_update(Xq, Xk, Xv, t, p, w=w, method="brute")
        close(a["J"], b["J"], 1e-9)
        close(a["g"], b["g"], 1e-9)


def test_likelihood_monte_carlo():
    """Simulating the stationary process and the noisy tokens of one row, g / J is unbiased for x_i with
    E|g / J - x_i|^2 = 1 / J (J is the Fisher information). Paths are run as modes with a shared frequency."""
    n_paths, n = 40000, 6
    p = head(mu=0.25, d=1, seed=5)
    p["omega"] = torch.full((n_paths,), 0.8, dtype=F64)
    g = torch.Generator().manual_seed(6)
    cn = lambda v, *s: torch.complex(torch.randn(*s, generator=g, dtype=F64),
                                     torch.randn(*s, generator=g, dtype=F64)) * math.sqrt(v / 2)
    t = torch.tensor([0.0, 0.6, 1.9, 2.5, 3.2, 4.0], dtype=F64)
    R = [0.5, math.inf, 2.0, 0.3, 1.0, 0.8]
    x = torch.zeros(n, n_paths, dtype=C128)
    x[0] = cn(p["var"], n_paths)
    for k in range(1, n):
        dt = (t[k] - t[k - 1]).item()
        x[k] = transport(p, dt) * x[k - 1] + cn(step_noise(p, dt)[1], n_paths)
    xhat = torch.stack([x[k] + (cn(R[k], n_paths) if not math.isinf(R[k]) else 0) for k in range(n)])
    out = row_filter(xhat, R, t, p)
    J = 1 / out["Sigma"] - 1 / p["var"]
    err = out["m"] / out["Sigma"] / J - x[-1]
    assert abs(err.mean()) < 4 * math.sqrt(1 / J / n_paths), err.mean()
    assert abs((err.abs() ** 2).mean().item() * J - 1) < 0.03, (err.abs() ** 2).mean().item() * J


def dkac_composite_update(Xv, t, p, w):
    """DKA-C's update for given weights (its Eq. 17): token j is a measurement h x_i with precision w / Sigma_ij,
    Sigma_ij = E^2 Sigma_n, Sigma_n = v_inf (1 - E^2) + eta^2, so the weight scales the whole comparison."""
    N, d = Xv.shape
    dV = torch.zeros(N, d, dtype=C128)
    for i in range(N):
        num, S = torch.zeros(d, dtype=C128), 0.0
        for j in range(i + 1):
            dt = (t[i] - t[j]).item()
            E2 = math.exp(-2 * p["mu"] * dt)
            a = w[i, j].item() / (p["var"] * (1 - E2) + p["eta_sq"])
            num = num + a * transport(p, dt) * Xv[j]
            S += a * E2
        dV[i] = (num - S * Xv[i]) / (1 / p["gamma_sq"] + S)
    return dV


def test_relation_to_dkac():
    """DKA and DKA-C share their scores, and DKA-C's reference (dka/reference.py) agrees with DKA-C's update for given
    weights. With two tokens (the query's own and one older) the measurements are conditionally independent given
    x_i, so pooling is exact in both; the layers then agree when the older token is fully reliable, since a
    reliability scales only the measurement noise in DKA (Var = E^2 (B + eta^2 / w)) but the whole comparison in
    DKA-C (E^2 (B + eta^2) / w). With three tokens they differ even with unit reliabilities."""
    p = head(mu=0.3, seed=7)
    d = len(p["omega"])
    A = torch.diag(torch.complex(torch.full((d,), -p["mu"], dtype=F64), p["omega"]))
    I = torch.eye(d, dtype=C128)
    Q, R, U = 2 * p["mu"] * p["var"] * I, p["eta_sq"] * I, p["gamma_sq"] * I
    Xq, Xk, Xv, t = tokens(3, seed=8)
    ref_c = dkac_update(Xq, Xk, Xv, t, A, Q, R, U, p["nu"])
    close(reliabilities(Xq, Xk, t, p), ref_c["w"], 1e-10)
    close(dkac_composite_update(Xv, t, p, ref_c["w"]), ref_c["dV"], 1e-10)
    w2 = torch.tensor([[0.7, 0.0], [1.0, 0.4]], dtype=F64)
    close(dka_update(Xq[:2], Xk[:2], Xv[:2], t[:2], p, w=w2)["dV"], dkac_composite_update(Xv[:2], t[:2], p, w2), 1e-12)
    w2[1, 0] = 0.5
    assert (dka_update(Xq[:2], Xk[:2], Xv[:2], t[:2], p, w=w2)["dV"]
            - dkac_composite_update(Xv[:2], t[:2], p, w2)).abs().max() > 1e-6
    w3 = torch.ones(3, 3, dtype=F64).tril()
    assert (dka_update(Xq, Xk, Xv, t, p, w=w3)["dV"] - dkac_composite_update(Xv, t, p, w3)).abs().max() > 1e-6


# ---------------------------------------------------------------------------------------------------
# Lemmas
# ---------------------------------------------------------------------------------------------------

def test_lemma_variance_bounds_and_contraction():
    """Lemma 1: v_1 <= Sigma^- <= v_inf, and a perturbation of the variance shrinks by at least mu_bar per step."""
    p = head(mu=0.2, seed=9)
    N = 40
    Xq, Xk, Xv, t = tokens(N, seed=10, irregular=False)
    w = random_w(N, seed=11)
    mu_bar, v1 = step_noise(p, 1.0)
    R = row_R(w, N - 1, p["eta_sq"])
    a = row_filter(Xv, R, t, p)
    assert (a["Sigma_minus"] >= v1 - 1e-12).all() and (a["Sigma_minus"] <= p["var"] + 1e-12).all()
    delta = 0.3 * p["var"]
    b = row_filter(Xv, R, t, p, prior_var=p["var"] - delta)
    gap = (a["Sigma_minus"] - b["Sigma_minus"]).abs()
    steps = torch.arange(N, dtype=F64)
    assert (gap <= delta * mu_bar ** steps * (1 + 1e-9) + 1e-15).all()


def test_lemma_information_as_weighted_sum():
    """Lemma 2: J_i = sum_j alpha_ij h_ij / Sigma_i with h = E^2, g_i = sum_j (alpha_ij / Sigma_i) x_hat_ij, and
    the weights telescope, sum_j alpha_ij = 1 - prod_tau (1 - K_tau) (Eq. telescope)."""
    p = head(mu=0.25, seed=12)
    N = 8
    Xq, Xk, Xv, t = tokens(N, seed=13)
    out = dka_update(Xq, Xk, Xv, t, p, w=random_w(N, seed=14))
    for i, row in enumerate(out["rows"]):
        lags = t[i] - t[:i + 1]
        h = torch.exp(-2 * p["mu"] * lags)
        close(out["J"][i], (row["alpha"] * h).sum() / row["Sigma"], 1e-10)
        x_ij = torch.stack([transport(p, lags[j].item()) * Xv[j] for j in range(i + 1)])
        close(out["g"][i], (row["alpha"][:, None] * x_ij).sum(0) / row["Sigma"], 1e-10)
        close(row["alpha"].sum(), 1 - torch.prod(1 - row["K"]), 1e-12)


# ---------------------------------------------------------------------------------------------------
# Propositions and properties
# ---------------------------------------------------------------------------------------------------

def test_abstention():
    """Section 3.3: no update if every token is rejected, or if only the query's own token is retained. The
    observation variant (Section 3.6) instead shrinks: dV_i = -gamma^2 / (v_inf + gamma^2) V_i."""
    p = head(mu=0.3, seed=15)
    N = 6
    Xq, Xk, Xv, t = tokens(N, seed=16)
    close(dka_update(Xq, Xk, Xv, t, p, w=torch.zeros(N, N, dtype=F64))["dV"], 0.0, 1e-14)
    w_self = torch.diag(0.1 + torch.rand(N, dtype=F64))
    close(dka_update(Xq, Xk, Xv, t, p, w=w_self)["dV"], 0.0, 1e-12)
    obs = dka_observation_update(Xq, Xk, Xv, t, p, w=torch.zeros(N, N, dtype=F64))
    close(obs["dV"], -p["gamma_sq"] / (p["var"] + p["gamma_sq"]) * Xv, 1e-12)


def test_proposition_bounded_evidence():
    """Proposition 3: J_i <= w_ii / eta^2 + mu_bar / v_1 for any reliabilities and context length; with unit
    reliabilities J saturates, while DKA-C's composite information keeps growing toward L / eta^2."""
    p = head(mu=0.05, d=1, seed=17)
    N = 400
    Xq, Xk, Xv, t = tokens(N, d=1, seed=18, irregular=False)
    mu_bar, v1 = step_noise(p, 1.0)
    w = random_w(N, seed=19, zero_frac=0.1)
    for i in (5, 50, 399):
        P, _ = row_filter_info(Xv[:i + 1], row_R(w, i, p["eta_sq"]), t[:i + 1], p)
        J = P - 1 / p["var"]
        assert J <= w[i, i] / p["eta_sq"] + mu_bar / v1 + 1e-12, (i, J)
    J_unit = []
    for n in (100, 200, 400):
        P, _ = row_filter_info(Xv[:n], [p["eta_sq"]] * n, t[:n], p)
        J_unit.append(P - 1 / p["var"])
    assert J_unit[-1] <= 1 / p["eta_sq"] + mu_bar / v1
    assert abs(J_unit[2] - J_unit[1]) < 1e-6 * J_unit[2]
    lags = torch.arange(N, dtype=F64)
    S_dka = (torch.exp(-2 * p["mu"] * lags) / (p["var"] * (1 - torch.exp(-2 * p["mu"] * lags)) + p["eta_sq"])).sum()
    assert S_dka > 1.5 * J_unit[-1], (S_dka.item(), J_unit[-1])


def test_proposition_fading_influence():
    """Proposition 4: the coefficient of each value in the update is at most
    gamma^2 (1/v_inf + 1/eta^2 + mu_bar/v_1) v_inf / (v_inf + R_ij) E_ij."""
    p = head(mu=0.2, seed=20)
    N = 30
    Xq, Xk, Xv, t = tokens(N, seed=21, irregular=False)
    w = random_w(N, seed=22)
    out = dka_update(Xq, Xk, Xv, t, p, w=w)
    mu_bar, v1 = step_noise(p, 1.0)
    const = p["gamma_sq"] * (1 / p["var"] + 1 / p["eta_sq"] + mu_bar / v1)
    for i in (5, 29):
        row = out["rows"][i]
        E = torch.exp(-p["mu"] * (t[i] - t[:i + 1]))
        coef = row["alpha"] * E / row["Sigma"] / (1 / p["gamma_sq"] + out["J"][i])
        R = torch.tensor(row_R(w, i, p["eta_sq"]), dtype=F64)
        assert (coef <= const * p["var"] / (p["var"] + R) * E + 1e-14).all()


def test_memory_window():
    """Section 5 (memory window): dropping tokens older than lag T, and restarting the row's filter from the
    stationary prior, changes the update by O(e^{-mu T}) for any reliabilities."""
    p = head(mu=0.15, seed=23)
    N = 90
    Xq, Xk, Xv, t = tokens(N, seed=24, irregular=False)
    w = random_w(N, seed=25)
    i = N - 1
    R = row_R(w, i, p["eta_sq"])

    def update(lo):
        out = row_filter(Xv[lo:i + 1], R[lo:], t[lo:i + 1], p)
        J = 1 / out["Sigma"] - 1 / p["var"]
        return (out["m"] / out["Sigma"] - J * Xv[i]) / (1 / p["gamma_sq"] + J)

    full = update(0)
    T = torch.arange(0, 70)
    err = torch.tensor([(update(i - k) - full).abs().max().item() for k in T.tolist()], dtype=F64)
    scaled = err * torch.exp(p["mu"] * T.to(F64))
    assert scaled[10:].max() <= 3 * scaled[:10].max(), (scaled[:10].max().item(), scaled[10:].max().item())
    assert err[-1] < 1e-3 * full.abs().max()


def test_unit_reliabilities_linear_bias():
    """Section 5: with unit reliabilities, at steady state the weight on each transported token falls by a
    constant factor (1 - K_inf) e^{-mu} per step of lag, a linear bias in log space, as in ALiBi."""
    p = head(mu=0.1, seed=26)
    N = 150
    Xq, Xk, Xv, t = tokens(N, seed=27, irregular=False)
    out = dka_update(Xq, Xk, Xv, t, p, w=torch.ones(N, N, dtype=F64).tril())
    row = out["rows"][-1]
    E = torch.exp(-p["mu"] * (t[-1] - t))
    weight = (row["alpha"] * E).flip(0)                     # by lag 0, 1, 2, ...
    ratio = weight[2:40] / weight[1:39]
    close(ratio, (1 - row["K"][-1]) * math.exp(-p["mu"]), 1e-9)


def test_query_independent_reliabilities():
    """Section 5: if w_ij = u_j for j < i, row i is one measurement update (the query's own token) of a single
    shared filter's prediction, followed by the proximal step."""
    p = head(mu=0.3, seed=28)
    N = 8
    Xq, Xk, Xv, t = tokens(N, seed=29)
    g = torch.Generator().manual_seed(30)
    u = torch.rand(N, generator=g, dtype=F64)
    w = u[None, :].expand(N, N).clone().tril(-1) + torch.diag(torch.rand(N, generator=g, dtype=F64))
    out = dka_update(Xq, Xk, Xv, t, p, w=w)
    R_shared = [p["eta_sq"] / u[j].item() for j in range(N)]
    for i in range(1, N):
        shared = row_filter(Xv[:i], R_shared[:i], t[:i], p)             # one filter, shared by every row
        dt = (t[i] - t[i - 1]).item()
        mu_bar, v1 = step_noise(p, dt)
        Sm, mm = mu_bar * shared["Sigma"] + v1, transport(p, dt) * shared["m"]
        K = Sm / (Sm + p["eta_sq"] / w[i, i].item())
        Sigma, m = (1 - K) * Sm, mm + K * (Xv[i] - mm)
        close(out["J"][i], 1 / Sigma - 1 / p["var"], 1e-10)
        close(out["g"][i], m / Sigma, 1e-10)


def test_static_limit_equals_dka():
    """Section 5: with mu = 0 and sigma^2 = 0, the update is DKA-C's for a zero-decay head with sigma^2 = 0,
    scores included (B = 0, so d^2 = |r|^2 / eta^2)."""
    p = head(mu=0.0, seed=31, var=0.0)
    N = 7
    Xq, Xk, Xv, t = tokens(N, seed=32)
    w = reliabilities(Xq, Xk, t, p)
    for i in range(N):
        for j in range(i + 1):
            r = Xk[j] - transport(p, (t[i] - t[j]).item()).conj() * Xq[i]
            d = Xq.shape[1]
            close(w[i, j], (1 + (r.abs() ** 2).sum() / p["eta_sq"] / p["nu"]) ** (-(p["nu"] + d) / d), 1e-12)
    out = dka_update(Xq, Xk, Xv, t, p, w=w, method="info")
    close(out["dV"], dkac_static_update(Xq, Xk, Xv, t, p, w), 1e-10)
    close(dka_update(Xq, Xk, Xv, t, p, w=w, method="brute")["dV"], out["dV"], 1e-10)


def test_reliability_temperature():
    """The inverse temperature multiplies the log-reliability: w(tau) = w(1)^tau."""
    p = head(mu=0.3, seed=33)
    Xq, Xk, Xv, t = tokens(6, seed=34)
    close(reliabilities(Xq, Xk, t, dict(p, tau=2.5)), reliabilities(Xq, Xk, t, p) ** 2.5, 1e-12)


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

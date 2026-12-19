"""
Slow, literal reference implementation of DKA, the exact estimator (Dynamical_Kernel_Attention.tex, Section "Exact
Estimator (DKA)"; section numbers below refer to its derivation, Kalman Kernel Attention.tex, where it was called
KKA), for a single isotropic head.

Each query i poses its own estimation problem for x_i: tokens j <= i are measurements x_hat_j = x_j + eps_j with
noise eta^2 / w_ij (the query-indexed reliabilities), the past states follow the stationary process (or, for
zero-decay heads, a backward random walk under a diffuse prior), and the current estimate enters as a proximal
prior N(x_hat_i, gamma^2). The layer's update is

    dV_i = (g_i - J_i V_i) / (gamma^-2 + J_i),

with J_i the information the tokens carry about x_i and g_i their information-weighted sum (the stationary
prior divided out). Here J_i and g_i are computed three ways, so that they can be checked against each other:

    "filter"  the scalar Kalman filter of the paper (covariance form, Eqs. riccati / mean), with its gains
              and attention weights alpha_ij (decaying heads only);
    "info"    the same filter in information form, which also covers the diffuse prior of zero-decay heads;
    "brute"   Gaussian conditioning on the joint distribution of all of query i's tokens, without any recursion.

The modes of a head are independent, with a shared scalar variance; everything here loops over them explicitly.
Variances are E|.|^2 of a circular complex Gaussian, as in dka/reference.py. Use complex128 / float64 and small
sizes.

Head parameters (dict `p`):
    mu       decay rate (>= 0)
    omega    frequencies [d]
    var      v_inf for mu > 0, the forcing per unit time sigma^2 for mu = 0
    eta_sq   measurement noise of a fully reliable token
    gamma_sq proximal prior variance
    nu, tau  Student-t degrees of freedom and inverse temperature of the reliability
"""

import math

import torch

from .reference import student_t_weight, relevance_weight

F64, C128 = torch.float64, torch.complex128


# ---------------------------------------------------------------------------------------------------
# Dynamics
# ---------------------------------------------------------------------------------------------------

def transport(p, dt):
    """phi^dt = e^{(-mu + i omega) dt} per mode: [d] complex."""
    omega = torch.as_tensor(p["omega"], dtype=F64)
    return torch.exp(torch.complex(torch.full_like(omega, -p["mu"] * dt), omega * dt))


def step_noise(p, dt):
    """(mu_bar, v_1): the decay of the variance and the forcing variance over an interval dt."""
    if p["mu"] > 0:
        mu_bar = math.exp(-2 * p["mu"] * dt)
        return mu_bar, p["var"] * (1 - mu_bar)
    return 1.0, p["var"] * dt


def prior_precision(p):
    """Precision of the prior on any single state: 1 / v_inf (stationary) or 0 (diffuse, zero-decay heads)."""
    return 1.0 / p["var"] if p["mu"] > 0 else 0.0


def backward_variance(p, dt):
    """B = Var(x_j | x_i) at lag dt: v_inf (1 - E^2) under the stationary prior, sigma^2 dt under the diffuse one,
    obtained here by Gaussian conditioning of the pair (x_j, x_i) rather than from the closed form."""
    if p["mu"] > 0:
        v = p["var"]
        cov = v * math.exp(-p["mu"] * dt)                   # |Cov(x_j, x_i)|; the rotation has unit modulus
        return v - cov * cov / v
    return p["var"] * dt                                   # x_j = phi^-dt (x_i - F), Var F = sigma^2 dt


# ---------------------------------------------------------------------------------------------------
# Reliabilities (Section 3.1)
# ---------------------------------------------------------------------------------------------------

def reliabilities(Xq, Xk, t, p, anchor_noise=False):
    """
    w[i, j] for j <= i (0 above the diagonal). The key x_hat_j is compared with the query carried back to its
    time, r_ij = x_hat_j - conj(phi^dt) x_hat_i, and

        d^2 = |r|^2 / (eta^2 + B),   w = (1 + d^2 / nu)^(-tau kappa),   kappa = (nu + d) / d,

    with d the complex dimension of the head. p["flat"] = True tests against eta^2 alone (B dropped from d^2, flat
    precision); p["robust"] = False uses the exponential weight w = e^(-tau d^2 / nu) (as DKA-C's). anchor_noise=True adds the anchor's noise carried back, E^2 gamma^2,
    to B and leaves the diagonal at 0: the observation variant (Section 3.6), in which the query's own token is
    not scored.
    """
    N, d = Xq.shape
    w = torch.zeros(N, N, dtype=F64)
    for i in range(N):
        for j in range(i + 1):
            if anchor_noise and j == i:
                continue
            dt = (t[i] - t[j]).item()
            r = Xk[j] - transport(p, dt).conj() * Xq[i]
            B = backward_variance(p, dt)
            if anchor_noise:
                B = B + math.exp(-2 * p["mu"] * dt) * p["gamma_sq"]
            d2 = (r.abs() ** 2).sum().item() / (p["eta_sq"] + (0.0 if p.get("flat", False) else B))
            if p.get("weight", "robust") != "robust":   # the relevance, against the background N(0, v_inf + eta^2)
                s_inf = p["var"] + p["eta_sq"]
                D02 = (Xk[j].abs() ** 2).sum().item() / s_inf
                w[i, j] = relevance_weight(d2, D02, p["eta_sq"] + B, s_inf, d, float(p["zeta"][i]), p.get("tau", 1.0),
                                           p["nu"] if p.get("robust", True) else None, p["weight"] == "rare_relevance")
            elif p.get("robust", True):
                w[i, j] = student_t_weight(d2, p["nu"], d) ** p.get("tau", 1.0)
            else:
                w[i, j] = math.exp(-p.get("tau", 1.0) * d2 / p["nu"])
    return w


# ---------------------------------------------------------------------------------------------------
# One row's filter, three ways
# ---------------------------------------------------------------------------------------------------

def _inv(x):
    return math.inf if x == 0 else 1.0 / x


def row_filter(xhat, R, t, p, prior_var=None):
    """
    The scalar Kalman filter of row i in covariance form, over tokens 0..n-1 (the last is the query's own),
    started from the prior N(0, prior_var) at t[0] (default v_inf). R: measurement variances [n] (inf = rejected).

    Returns dict with the gains K [n], predicted variances Sigma_minus [n], the posterior variance Sigma and
    mean m [d] at t[n-1], and the attention weights alpha [n] on the transported tokens phi^{t_i - t_j} x_hat_j,
    obtained by unrolling the recursion literally: alpha_j = K_j prod_{tau > j} (1 - K_tau).
    """
    assert p["mu"] > 0 or prior_var is not None, "covariance form needs a finite prior"
    n, d = xhat.shape
    Sigma = p["var"] if prior_var is None else prior_var
    m = torch.zeros(d, dtype=C128)
    K = torch.zeros(n, dtype=F64)
    Sigma_minus = torch.zeros(n, dtype=F64)
    for tau in range(n):
        if tau > 0:
            dt = (t[tau] - t[tau - 1]).item()
            mu_bar, v1 = step_noise(p, dt)
            Sigma = mu_bar * Sigma + v1
            m = transport(p, dt) * m
        Sigma_minus[tau] = Sigma
        k = 0.0 if math.isinf(R[tau]) else Sigma / (Sigma + R[tau])
        K[tau] = k
        m = m + k * (xhat[tau] - m)
        Sigma = (1 - k) * Sigma
    alpha = torch.stack([K[j] * torch.prod(1 - K[j + 1:]) for j in range(n)])
    return dict(K=K, Sigma_minus=Sigma_minus, Sigma=Sigma, m=m, alpha=alpha)


def row_filter_info(xhat, R, t, p):
    """
    The same filter in information form (precision P, information vector z = P m), started from the prior
    precision at t[0]: 1 / v_inf, or 0 for the diffuse prior of zero-decay heads. Prediction over dt:
    P^- = P / (mu_bar + v_1 P), z^- = phi z / (mu_bar + v_1 P); update: P += 1/R, z += x_hat / R.

    Returns (P, z) at t[n-1]: the posterior precision and information vector of x_i under the prior.
    """
    n, d = xhat.shape
    P = prior_precision(p)
    z = torch.zeros(d, dtype=C128)
    for tau in range(n):
        if tau > 0:
            dt = (t[tau] - t[tau - 1]).item()
            mu_bar, v1 = step_noise(p, dt)
            s = mu_bar + v1 * P
            P, z = P / s, transport(p, dt) * z / s
        P = P + _inv(R[tau])
        z = z + _inv(R[tau]) * xhat[tau] if not math.isinf(R[tau]) else z
    return P, z


def row_likelihood_brute(xhat, R, t, p):
    """
    (J, g) for row i by Gaussian conditioning, with no recursion. Rejected tokens (R = inf) are dropped. Per mode:

      stationary: joint of (x_hat_S, x_i) with Cov(x_a, x_b) = v_inf phi^{t_a - t_b} (a >= b); given x_i,
                  x_hat_S has mean H x_i, H_a = Cov(x_a, x_i) / v_inf, and covariance
                  C_SS - C_Si C_iS / v_inf + diag(R_S); then J = H^dagger S^-1 H, g = H^dagger S^-1 x_hat_S.
      diffuse:    the transported tokens y_a = phi^{t_i - t_a} x_hat_a = x_i - F_ia + noise, with
                  Cov(F_ia, F_ib) = sigma^2 min(t_i - t_a, t_i - t_b); then J = 1^T S^-1 1, g = 1^T S^-1 y.

    Returns J [d] (equal across modes) and g [d].
    """
    n, d = xhat.shape
    keep = [a for a in range(n) if not math.isinf(R[a])]
    J = torch.zeros(d, dtype=F64)
    g = torch.zeros(d, dtype=C128)
    if not keep:
        return J, g
    tS = t[keep]
    RS = torch.tensor([R[a] for a in keep], dtype=F64)
    ti = t[n - 1].item()
    omega = torch.as_tensor(p["omega"], dtype=F64)
    for k in range(d):
        if p["mu"] > 0:
            v = p["var"]
            lam = complex(-p["mu"], omega[k].item())
            def cov(ta, tb):
                return v * torch.exp(lam * (ta - tb)) if ta >= tb else v * torch.exp(lam * (tb - ta)).conj()
            C_SS = torch.stack([torch.stack([cov(a, b) for b in tS]) for a in tS]).to(C128)
            C_Si = torch.stack([cov(a, torch.tensor(ti, dtype=F64)) for a in tS]).to(C128)
            H = C_Si / v
            S = C_SS - torch.outer(C_Si, C_Si.conj()) / v + torch.diag(RS).to(C128)
            Sinv_H = torch.linalg.solve(S, H)
            J[k] = (H.conj() @ Sinv_H).real
            g[k] = Sinv_H.conj() @ xhat[keep, k]
        else:
            lags = ti - tS
            S = (p["var"] * torch.minimum(lags[:, None], lags[None, :]) + torch.diag(RS)).to(C128)
            y = torch.exp(torch.complex(torch.zeros_like(lags), omega[k] * lags)) * xhat[keep, k]
            ones = torch.ones(len(keep), dtype=C128)
            Sinv_1 = torch.linalg.solve(S, ones)
            J[k] = Sinv_1.sum().real
            g[k] = Sinv_1.conj() @ y
    return J, g


# ---------------------------------------------------------------------------------------------------
# The layer
# ---------------------------------------------------------------------------------------------------

def dka_update(Xq, Xk, Xv, t, p, w=None, method="filter"):
    """
    One DKA layer for a single head (Section 3.3): for every query i, the row likelihood (J_i, g_i) of the values
    x_hat_j = Xv_j, j <= i, with noise R_ij = eta^2 / w_ij, and the proximal step from V_i.

    Xq, Xk, Xv: complex [N, d]; t: [N] increasing. w: reliabilities [N, N] (default: reliabilities(Xq, Xk, t, p)).
    method: "filter", "info" or "brute" (see the module docstring). "filter" also returns, per row, the gains,
    predicted variances, posterior variance and attention weights.

    Returns dict with dV [N, d], w, J [N], g [N, d] and, for "filter", rows (a list of row_filter outputs).
    """
    N, d = Xq.shape
    if w is None:
        w = reliabilities(Xq, Xk, t, p)
    dV = torch.zeros(N, d, dtype=C128)
    J = torch.zeros(N, dtype=F64)
    g = torch.zeros(N, d, dtype=C128)
    rows = []
    for i in range(N):
        R = [math.inf if w[i, j] == 0 else p["eta_sq"] / w[i, j].item() for j in range(i + 1)]
        xs, ts = Xv[:i + 1], t[:i + 1]
        if method == "filter":
            out = row_filter(xs, R, ts, p)
            rows.append(out)
            J[i] = 1 / out["Sigma"] - prior_precision(p)
            g[i] = out["m"] / out["Sigma"]
        elif method == "info":
            P, z = row_filter_info(xs, R, ts, p)
            J[i] = P - prior_precision(p)
            g[i] = z
        elif method == "brute":
            Jk, g[i] = row_likelihood_brute(xs, R, ts, p)
            J[i] = Jk[0]
        else:
            raise ValueError(method)
        dV[i] = (g[i] - J[i] * Xv[i]) / (1 / p["gamma_sq"] + J[i])
    return dict(dV=dV, w=w, J=J, g=g, rows=rows)


def dka_observation_update(Xq, Xk, Xv, t, p, w=None):
    """
    The observation variant (Section 3.6), for decaying heads: earlier tokens have noise eta^2 / w_ij with the
    anchor's noise included in their scores, the query's own token is the last observation with noise gamma^2,
    and the output is the filter's posterior mean, dV_i = m_i - V_i.
    """
    assert p["mu"] > 0
    N, d = Xq.shape
    if w is None:
        w = reliabilities(Xq, Xk, t, p, anchor_noise=True)
    dV = torch.zeros(N, d, dtype=C128)
    for i in range(N):
        R = [math.inf if w[i, j] == 0 else p["eta_sq"] / w[i, j].item() for j in range(i)] + [p["gamma_sq"]]
        out = row_filter(Xv[:i + 1], R, t[:i + 1], p)
        dV[i] = out["m"] - Xv[i]
    return dict(dV=dV, w=w)


def dkac_static_update(Xq, Xk, Xv, t, p, w):
    """The closed form of the static limit (mu = 0, sigma^2 = 0): DKA-C's update for a zero-decay head with
    sigma^2 = 0, dV_i = sum_j w_ij (phi^{t_i-t_j} x_hat_j - x_hat_i) / eta^2 / (gamma^-2 + sum_j w_ij / eta^2)."""
    N, d = Xq.shape
    dV = torch.zeros(N, d, dtype=C128)
    for i in range(N):
        num = sum(w[i, j] * (transport(p, (t[i] - t[j]).item()) * Xv[j] - Xv[i]) for j in range(i + 1))
        dV[i] = num / p["eta_sq"] / (1 / p["gamma_sq"] + w[i, :i + 1].sum() / p["eta_sq"])
    return dV

"""Learned per-head scalars of trained DKA / DKA-C runs, per layer: horizon 1 / mu_h (tokens), prior log-odds zeta_h,
temperature beta_h, v_inf / eta^2, the null slot's weight lambda = gamma^-2 (as a count of agreeing tokens,
lambda eta^2), the step alpha_h and, with split_dynamics, the address block's v_inf,a / eta_a^2 and v_f,a / eta_a^2; for the background question (why the reference DKA-C drifts beyond the training
length): a far key's weight tends to e^{zeta_h} whatever its content, so heads with large zeta_h and slow horizons
carry content-free mass at lags unseen in training.

usage: python evals/head_params.py <run_dir> [...]
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT, _os.path.join(_ROOT, "evals")]
import os
import sys

import torch

from eval_long import load


@torch.no_grad()
def main():
    for run in sys.argv[1:]:
        model, _, args = load(run, torch.device("cpu"), fused=False, query_chunk=1024)
        layers = [m for m in model.modules() if hasattr(m, "_rows") and hasattr(m, "sde_params")]
        print(f"{os.path.basename(run)}  (training length {args.seq_len})")
        print(f"{'layer':>5} {'head':>4} {'1/mu':>8} {'zeta':>7} {'beta':>7} {'vinf/eta2':>9} {'lam*eta2':>9} {'alpha':>7}"
              f" {'vinfa/eta2a':>11} {'vfa/eta2a':>9}")
        for li, l in enumerate(layers):
            p = l.sde_params()
            mu, eta = p["mu"], p["eta_sq"]
            v_inf = p["sigma_sq"] / (2 * mu)
            zeta = getattr(l, "zeta", None)
            zeta = zeta if isinstance(zeta, torch.Tensor) and zeta.dim() == 1 else torch.full_like(mu, float("nan"))
            beta = torch.exp(l.log_tau) if getattr(l, "log_tau", None) is not None else torch.ones_like(mu)
            lam = torch.exp(p["log_prior_precision"]) * eta
            alpha = l.step_gain if getattr(l, "step_gain", None) is not None else torch.ones_like(mu)
            nan = torch.full_like(mu, float("nan"))
            ra = p["v_inf_a"] / p["eta_sq_a"] if "v_inf_a" in p else nan          # split_dynamics: the address block
            rf = p["v_f_a"] / p["eta_sq_a"] if "v_inf_a" in p else nan
            for h in range(mu.shape[0]):
                print(f"{li:>5} {h:>4} {1 / mu[h].item():8.1f} {zeta[h].item():7.3f} {beta[h].item():7.3f} "
                      f"{(v_inf[h] / eta[h]).item():9.3f} {lam[h].item():9.3f} {float(alpha[h]):7.3f} "
                      f"{ra[h].item():11.3f} {rf[h].item():9.3f}")
        print()


if __name__ == "__main__":
    main()

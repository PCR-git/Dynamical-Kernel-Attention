"""
Content-driven clock (paper: Section "Content-Driven Clock" and Appendix "Content-Driven Clock").

Each decaying head advances its clock by s_l = softplus(w_h . z_l + b_h) >= 0 at token l (s_l = 1 at initialization:
w_h = 0, b_h = softplus^-1(1)), and every lag Delta t_ij in E, Sigma_n and the rotation becomes the clock lag
T_i - T_j, with T_i = sum_{l <= i} s_l. So T_i - T_j = sum_{j < l <= i} s_l counts the query token's step and not the
key's, as FoX's D_ij = sum_{l = j+1}^{i} log f_l. Static heads (mu = 0) keep no clock: s_l = 1.

So far one clock per head drives both the decay and the rotation (DKA-Clock, clock="shared"), on the explicit kernel.

Window rule (optional, clock_weight > 0; training only): lambda sum_h E_batch[relu(T*_h - T_L)] over decaying heads,
T_L = sum of all L steps of a training window (T_L = L at initialization), T*_h = min(L, k / mu_h).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Clock(nn.Module):
    """Per-head clock steps s_l = softplus(w_h . z_l + b_h) and times T_i = sum_{l <= i} s_l, in float32."""

    def __init__(self, d_model, n_heads):
        super().__init__()
        self.proj = nn.Linear(d_model, n_heads)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, math.log(math.expm1(1.0)))     # s = 1 at initialization

    @torch.compiler.disable     # Inductor fails to generate code for these few pointwise ops (torch 2.x); eager is cheap
    def forward(self, Z, mu):
        """Z [B, N, d_model], mu [H] -> (T, s), each [B, N, H] in float32 (float64 for float64 inputs); s = 1 in
        static heads (mu = 0)."""
        dtype = torch.float64 if Z.dtype == torch.float64 else torch.float32
        with torch.autocast(Z.device.type, enabled=False):              # cumulative sums of bf16 steps drift
            s = F.softplus(F.linear(Z.to(dtype), self.proj.weight.to(dtype), self.proj.bias.to(dtype)))
        s = torch.where(mu > 0, s, torch.ones_like(s))
        return torch.cumsum(s, dim=1), s


def window_penalty(T, mu, k):
    """sum_h E_batch[relu(T*_h - T_L)] over decaying heads: T [B, L, H] clock times of a training window, mu [H].
    T_L = T[:, -1] (all L steps), T*_h = min(L, k / mu_h)."""
    L = T.shape[1]
    decaying = mu > 0
    T_star = torch.clamp(k / torch.where(decaying, mu, torch.ones_like(mu)), max=L)
    deficit = F.relu(T_star - T[:, -1]) * decaying
    return deficit.mean(0).sum()

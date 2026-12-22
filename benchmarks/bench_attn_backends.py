"""
The attention call alone (forward and backward) of the 124M baselines, to explain the Cost table's RoPE against
RoPE + ALiBi: PyTorch's scaled_dot_product_attention under the RoPE layer's backend priority (dka/model/baselines/
attention.py: flash first, then cuDNN, efficient, math) and with each backend forced, against FlexAttention with ALiBi's
slopes and with zero slopes (dka/flex.py's biased_attention, the RoPE + ALiBi layer's call). 12 heads of 64 channels,
bf16, 8192 tokens per call, causal; median of 30 timed calls after 5 warm-ups. Pause any training on the GPU first.

    python benchmarks/bench_attn_backends.py
"""
import os
import sys

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from dka.flex import biased_attention  # noqa: E402
from dka.model.baselines.attention import _SDPA_PRIORITY  # noqa: E402
from dka.model.baselines.pos_encoding import get_alibi_slopes  # noqa: E402

H, D, TOKENS = 12, 64, 8192


def timed(fn, q, k, v):
    for _ in range(5):
        fn(q, k, v).sum().backward()
    torch.cuda.synchronize()
    ts = []
    for _ in range(30):
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        st.record()
        fn(q, k, v).float().sum().backward()
        en.record()
        torch.cuda.synchronize()
        ts.append(st.elapsed_time(en))
    return sorted(ts)[15]


def main():
    dev = torch.device("cuda")
    print(torch.cuda.get_device_name(0), torch.__version__)
    scale = D ** -0.5
    slopes = get_alibi_slopes(H).view(-1).to(dev, torch.float32).contiguous()
    zero = torch.zeros(H, device=dev)

    def sdpa(backends):
        def fn(q, k, v):
            with sdpa_kernel(backends, set_priority=True):
                return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
        return fn

    calls = {"sdpa, the RoPE layer's priority": sdpa(_SDPA_PRIORITY),
             "sdpa, flash only": sdpa([SDPBackend.FLASH_ATTENTION]),
             "sdpa, cuDNN only": sdpa([SDPBackend.CUDNN_ATTENTION]),
             "sdpa, efficient only": sdpa([SDPBackend.EFFICIENT_ATTENTION]),
             "flex, ALiBi slopes": lambda q, k, v: biased_attention(q, k, v, slopes, scale, True)[0],
             "flex, zero slopes": lambda q, k, v: biased_attention(q, k, v, zero, scale, True)[0]}
    for N in (1024, 8192):
        B = TOKENS // N
        g = torch.Generator(device=dev).manual_seed(0)
        q, k, v = (torch.randn(B, H, N, D, device=dev, dtype=torch.bfloat16, generator=g).requires_grad_()
                   for _ in range(3))
        print(f"N={N} (batch {B}):")
        for name, fn in calls.items():
            try:
                print(f"  {name:34s} {timed(fn, q, k, v):7.3f} ms", flush=True)
            except Exception as e:                       # a backend that does not support this GPU or shape
                print(f"  {name:34s} unavailable ({type(e).__name__}: {str(e).splitlines()[0][:80]})", flush=True)


if __name__ == "__main__":
    main()

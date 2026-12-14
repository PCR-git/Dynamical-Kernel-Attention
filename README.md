# Dynamical Kernel Attention (DKA)

Code for [*Dynamical Kernel Attention: Estimating the Present from a Record of the Past*](https://arxiv.org/abs/2610.24026)
(Peter Racioppo, 2026).

Attention weighs past tokens by content and position, but nothing in it says how much an old token still tells us
about the present. DKA derives attention as estimation of a latent state with stationary stochastic dynamics, in
which each query judges each past token's reliability on its own terms. The paper gives two estimators:

- **DKA (exact pooling).** Each layer runs a robust Kalman filter along every query's row, which unrolls into
  attention that pools the retained evidence exactly: a retained newer token supersedes older consistent evidence,
  while a rejected token neither contributes nor interferes.
- **DKA-C (composite pooling).** Treating the tokens as independent measurements of the present gives a composite
  approximation that runs as standard (fused) attention. Its evidence never undercounts the exact amount and stays
  bounded, and its decaying heads have certified memory windows.

Both take a proximal step from the current estimate, whose prior acts as a null slot, so a head with no supporting
evidence abstains. RoPE's rotation, ALiBi's bias, KERPLE, the Kalman filter, linear state-space models and
stick-breaking attention arise as limits of the model.

DKA builds on [Robust Filter Attention (RFA)](https://github.com/PCR-git/Robust-Filter-Attention) (ICML 2026), and
this repository contains RFA as well. Every layer is tested against a literal implementation of the paper's
equations. Language-model experiments are in progress.

---

## The model

Each head treats the token embeddings as noisy observations of a latent state that evolves under a linear
stochastic differential equation, $dx = Ax\,dt + G\,dW$, with isotropic heads: eigenvalues $-\mu + i\omega_k$,
forcing $\sigma^2$ and measurement noise $\eta^2$. The rotations $e^{i\omega_k \Delta t}$ are RoPE's, and the decay
rate $\mu$ sets how fast a past state is forgotten. Past states are drawn from the stationary distribution, with
variance $v_\infty = \sigma^2/2\mu$, so a distant token's prediction decays to the equilibrium and says nothing about
the present. Over a lag $\Delta t_{ij}$ the transport has modulus $E_{ij} = e^{-\mu \Delta t_{ij}}$.

**Robust weights (shared).** Each key is compared with the query's prediction carried back to the key's time, in the
rotated frame, and the comparison is normalized by its variance under that prediction:

$$
d_{ij}^2 = \frac{\|\tilde K_j - E_{ij}\tilde Q_i\|^2}{s_{ij}}, \qquad s_{ij} = v_\infty(1 - E_{ij}^2) + \eta^2,
\qquad w_{ij} = \Big(1 + \frac{d_{ij}^2}{\nu}\Big)^{-\kappa}, \quad \kappa = \frac{\nu + d}{d},
$$

the Student-$t$ weight of one step of iteratively reweighted least squares (a learned inverse temperature $\tau_h$
raises it to the power $\tau_h$). Because each query evaluates the weights at its own estimate, one query may retain
a token that another rejects.

**DKA: exact pooling.** Given the weights, query $i$'s problem is solved exactly by a scalar Kalman filter over its
keys with measurement variances $R_{ij} = \eta^2/w_{ij}$, started from $v_\infty$. Its unrolled gains weight the
transported values,

$$
\alpha_{ij} = K_{ij}\prod_{j < \tau \le i}(1 - K_{i\tau}),
$$

and the layer steps from the current estimate $V_i$ with the exact information $J_i = 1/\Sigma_i - 1/v_\infty$
(the stationary prior divided out):

$$
\Delta V_i = \frac{m_i/\Sigma_i - J_i V_i}{\gamma^{-2} + J_i},
\qquad m_i = \sum_{j \le i} \alpha_{ij}\,\Phi_{ij} V_j .
$$

**DKA-C: composite pooling.** Each token is weighted independently, $a_{ij} = w_{ij}/s_{ij}$, and its information
about the present is $a_{ij}E_{ij}^2$:

$$
\Delta V_i = \frac{\sum_{j \le i} a_{ij}\,\Phi_{ij} V_j - S_i V_i}{\gamma^{-2} + S_i},
\qquad S_i = \sum_{j \le i} a_{ij} E_{ij}^2 ,
$$

a step of size $S_i/(\gamma^{-2} + S_i)$ toward the estimate the context supports. In both, the output is added to
the residual stream, $Z^+ = Z + W_o\,\Delta V$.

Compared with softmax attention:

- **Information, not total weight.** The normalizer counts information about the present; a distant token's
  information vanishes, so the evidence stays bounded at any context length (Proposition 1: $J_i \le S_i \le
  \ell/\eta^2$, with $\ell$ the head's memory length).
- **A null slot.** The prior adds $\gamma^{-2}$ to the denominator. With little evidence the step is small and the
  head abstains.
- **A memory window.** In DKA-C, dropping every key older than $T$ changes a decaying head's output by at most
  $C_h e^{-\mu T}$, for any content and context length; in DKA, each token's weight in the filter's estimate is at
  most $E_{ij}$ (Proposition 2).
- **Supersession (DKA).** Each retained newer token discounts older evidence by $1 - K$, so the latest consistent
  value wins; this is what separates exact from composite pooling.

---

## Installation

Python 3.11 and PyTorch 2.11 (CUDA 12.8); `requirements.txt` pins the exact versions.

```
git clone https://github.com/PCR-git/Dynamical-Kernel-Attention.git
cd Dynamical-Kernel-Attention
pip install -r requirements.txt
pip install -e .                  # makes `dka` importable from other projects
```

`pip install -e ".[compile]"` adds Triton for `--compile` and the fused kernels on Windows (Linux PyTorch wheels
include it); `".[notebooks]"` adds Jupyter and SciPy.

## Data

```
python scripts/download_data.py          # WikiText-103 -> datasets/wikitext-103/
python scripts/download_data.py --pg19   # also PG-19 (the scaled runs)
```

WikiText-103 comes from Hugging Face (`Salesforce/wikitext`, `wikitext-103-v1`, about 300 MB). PG-19 comes from the
`emozilla/pg19` parquet mirror (about 11 GB) and is tokenized on first use into `datasets/pg19/tokens/` (3.07B
training tokens, about 6 GB). The GPT-2 tokenizer is included in `gpt2_tokenizer/`. If Hugging Face is not
reachable, download the four files of `wikitext-103-v1` by other means and put them in `datasets/wikitext-103/`.

---

## Using the layers

```python
import torch
from dka import DKAConfig, DKACConfig, MultiheadIsotropicDKA, MultiheadIsotropicDKAC

kw = dict(d_model=256, n_heads=8, head_dim=32,           # head_dim is the complex dimension per head
          frequency_init="spectral", damping=1.0,        # spectral coupling: mu_h = b * omega_h,max, b = 1
          temperature=True)
dka_c = MultiheadIsotropicDKAC(DKACConfig(**kw))         # composite pooling
dka = MultiheadIsotropicDKA(DKAConfig(**kw))             # exact pooling; the same parameters
x = torch.randn(4, 512, 256)
out, info = dka(x)                                       # add `out` to the residual stream
out, info = dka(x, return_metadata=True)                 # + per-token step, evidence, weights
```

A DKA-C state dict loads into a DKA layer with the same configuration. Main options (see `dka/config.py`):

| Option | Meaning |
| --- | --- |
| `frequency_init`, `decay_init`, `damping`, `rope_base` | RoPE or spectrally coupled frequencies (each head a band of RoPE's ladder); decays $\mu_h = b\,\omega_{h,\max}$, or ALiBi's slopes (`decay_init="alibi"`, $\mu_h = m_h/2$) |
| `prior` | the null slot: `"tokens"` (default, $\gamma^{-2} = c_h/\eta^2$, worth $c_h$ agreeing tokens), `"direct"`, `"none"` |
| `temperature` | a learned inverse temperature $\tau_h$ on the content term |
| `robust_weight`, `flat_precision` | Student-$t$ or exponential weight; $s_{ij}$ or $\eta^2$ at every lag. Both off/on together is the **lean** variant the fused kernels compute |
| `step_gain` | a learned step size $\alpha_h$ per head on $\Delta V$ |
| `kernel` | `"explicit"` (default: the weights are materialized, all diagnostics) or `"triton"` (the fused kernel, lean variant); DKA-C also has `"flex"` (FlexAttention) and the references `"two_pass"` / `"blocked"` |
| `variance` (DKA) | the row recursion: `"chunked"` (exact, a chunked Möbius scan; default), `"adjoint"` (the same with a hand-written backward, much less memory), `"loop"` (reference), `"frozen"` (the unit-weight filter's variance in every row: stick-breaking with DKA's scores) |

DKA supports decaying heads only and DKA-C's core options; `DKAConfig` rejects the others. DKA-C also carries the
ablations of the paper's appendix and several experimental options (static heads, variance inflation, a
content-driven clock, ...), each documented in `DKACConfig`.

## Fused kernels

The explicit layers materialize every pair's weight, so their memory grows with the square of the length. The
fused kernels compute the same update with memory linear in the length, one pass over the keys as in
FlashAttention, and are tested against the explicit layers (forward, gradients, and training curves):

- **DKA-C** (`dka/fused.py`, Triton, lean variant): a running maximum and the sums $\sum p\tilde V$ and $\sum pE$, and
  a backward pass without atomic additions; about 1.1 times softmax attention in the same kernels. `dka/flex.py`
  computes DKA-C (Student-$t$ weight, lag-dependent precision) as two FlexAttention passes.
- **DKA** (`dka/fused_dka.py`, Triton, lean variant): each row's filter variance is carried across key tiles; inside
  a tile, the variances come from an associative scan of the keys' Möbius maps (2x2 matrices), and the row's mean is
  updated tile by tile with weights at most 1 (no running maximum). The backward pass visits the tiles in reverse,
  recomputing each from the variance saved at its start and running the adjoint of the variance recursion as a reverse
  affine scan. At the 124M head shape (bf16) the forward costs about 2.2-2.6 times the lean DKA-C kernel; a full 20M
  training step takes 85 ms against 139 ms through the explicit layer.
- `dka/fused_reference.py` and `dka/fused_dka_reference.py`: the kernels' specifications, and blocked PyTorch
  references that compute them tile by tile with hand-written backward passes, checked against the explicit layers
  and by `gradcheck`.

The kernels need a CUDA GPU and `2 * head_dim` a power of two, at least 16. The baselines' fused path
(`AttentionConfig.kernel="fused"`) uses `scaled_dot_product_attention` for RoPE and FlexAttention for ALiBi.

## Building models

A `Backbone` is a stack of pre-norm residual blocks; the attention is DKA, DKA-C, RFA or a baseline depending on the
type of `config.attention`:

```python
from dka import DKAConfig
from dka.model import BackboneConfig, Backbone, LanguageModel

attn = DKAConfig(d_model=256, n_heads=8, head_dim=32, frequency_init="spectral", damping=1.0, temperature=True)
backbone = Backbone(BackboneConfig(attention=attn, n_blocks=6, ffn_dim=1024, io_projections=False))
lm = LanguageModel(backbone, vocab_size=50257, embed_dim=256)
```

`dka/training/presets.py` defines the named models (`build_language_model(make_args("K3.lean"))`).

## Training and evaluation

```
python train_lm.py --dataset wikitext103 --preset D3.b1.r1e4 --compile        # DKA-C, 19.4M
python train_lm.py --dataset wikitext103 --preset K3.lean --compile           # DKA (lean), 19.4M
python train_lm.py --dataset wikitext103 --preset K3.lean --set damping=0.5   # override any args field
python train_lm.py --dataset pg19 --preset D3.b1.pp1024.nl --compile          # DKA-C at 124M (Triton kernel)
python eval_extrapolation.py --dataset wikitext103 --lengths 512 1024 2048 4096 8192 runs/wikitext103/K3.lean__<date>
python evals/eval_long.py runs/pg19/D3.b1.pp1024.nl__<date>                   # PG-19 within books, up to 32k
python evals/eval_eviction.py eviction.txt K3=runs/wikitext103/K3.lean__<date>           # perplexity vs KV-cache size
python evals/eval_diagnostics.py diag.txt K3=runs/... D3=runs/...             # per-head step, evidence, lag, supersession
```

Each run writes to `<out-dir>/<dataset>/<name>__<date>/` (`--out-dir` defaults to `$DKA_RUNS_DIR`, else `./runs`):
the weights of the last two epochs, `resume.pt` while unfinished (`--resume`), progress plots and `metrics.txt`.
`--compile` applies `torch.compile` to the backbone, `--kernel flex|triton` selects the fused kernels, `--bf16` bf16
autocast, and `--grad-accum N` accumulates micro-batches. `scripts/run_queue.ps1` runs several trainings in sequence,
and `benchmarks/` measures kernels and estimates training time on a given GPU.

The paper's experiments:

- **Mechanistic study (19.4M).** 6 layers, width 256, 8 heads, WikiText-103 at 512 tokens for 15 epochs; test
  perplexity at 512 to 8192 tokens. DKA-C's horizons are 1 to 3162 tokens (RoPE's frequencies, base $10^4$, with the
  coupled decay at $b = 1$).
- **Exact against composite pooling (19.4M).** DKA, its frozen-variance variant and DKA-C on the same spectrum, with
  RoPE + ALiBi.
- **Language modeling (124M).** 12 layers, width 768, 12 heads, SwiGLU, PG-19 at 1024 tokens for one pass (3.07B
  tokens), AdamW with $\beta = (0.9, 0.95)$, weight decay 0.1, peak learning rate $6\cdot10^{-4}$ for every model;
  evaluation to 32,768 tokens with no fine-tuning. DKA-C runs in its lean form on the Triton kernel, with its spectrum
  compressed so that its slowest horizon is 1.5 times the training length.

| Presets | Models |
| --- | --- |
| D3.b1.r1e4 | DKA-C, 19.4M: spectrally coupled, $b = 1$, RoPE base $10^4$, learned temperature. Its ablations (D1-D16 of the paper) are suffixes: `.est`, `.noVR`, `.exp`, `.dot`, `.dot.noE`, `.flat`, `.lean`, `.N`, `.nonSC`, `.nonSC.prope`, `.noR`, `.mu0`, `.lmu`, `.qkn`, `.plain`, ...; `.nonSC.alibi` is DKA-C at ALiBi's decays with RoPE's full spectrum in every head |
| K3.lean, K3.lean.tr | DKA (exact pooling), lean, on D3.b1.r1e4's spectrum: through the explicit layer (adjoint backward) or the fused kernel. K3, K3.A, K3.F, K3.O, K3.noT, K3.exp, K3.flat: the Student-$t$ form and its variants (frozen variance, observation anchor, no temperature, one lean change each) |
| B1, B2, B2.rope, B2.rope.sc | baselines at 19.4M: RoPE, ALiBi, RoPE + ALiBi, and RoPE + ALiBi with DKA-C's frequency bands (ALiBi's slopes ordered with the bands) |
| B5.b1.r1e4, B10.b1.r1e4 | coupled frequency bands with the bias $-2\mu_h\Delta t$ implied by DKA-C's decays (D18), and the same with softmax plus one |
| B11, B11.rope | stick-breaking attention (Tan et al., 2025), without and with RoPE |
| M3.b1.r1e4 | RFA on DKA-C's spectrum (B3); M1-M3 and M2.1-M2.8 are the RFA paper's models |
| \<B1, B2, B2.rope, D3.b1\>.pp1024.nl | the 124M models on PG-19 at 1024 tokens: RoPE, ALiBi, RoPE + ALiBi, DKA-C; `.short`: the 300M-token recipe checks |
| \<B1, B2, D3.b1.r1e4\>.s2 / .s3 | the 19.4M headline models with two more seeds |

## Dynamics experiment

`dynamics/dynamics_compare.py` trains single DKA, DKA-C, RFA and stick-breaking layers on a noisy two-dimensional
linear system (embedded in 256 dimensions) with fresh simulated data at every step, and compares them with the optimal
Kalman filter and with untrained estimators that use the true dynamics. `--data stationary --test-length 400` tests
length extrapolation.

## Tests

```
python tests/test_dka_theory.py         # DKA-C: the paper's derivations, checked numerically
python tests/test_dka_kernels.py        # DKA-C kernels against dka/reference.py
python tests/test_dka_layer.py          # the DKA-C layer against the literal reference, its limits, the memory window,
                                        # and its fused kernels (FlexAttention, Triton; GPU tests skip without a GPU)
python tests/test_dka_integration.py    # DKA-C inside the models, presets, training logs, torch.compile, bf16
python tests/test_exact_theory.py       # DKA: the filter against Gaussian conditioning, its lemmas and limits
python tests/test_exact_kernels.py      # DKA's row recursions and weights against dka/dka_reference.py
python tests/test_exact_layer.py        # the DKA layer against the reference, its variants, query blocks, guards
python tests/test_exact_integration.py  # DKA and stick-breaking (B11) in the models, eviction; compile, bf16 (GPU)
python tests/test_exact_fused.py        # the fused DKA kernel: blocked reference, Triton forward and backward, layer
                                        # and training equivalence (GPU parts skip without a GPU)
python tests/check_regression.py        # RFA and baseline models against stored reference outputs
python tests/test_smoke.py              # RFA and baseline behaviors
```

`dka/reference.py` (DKA-C) and `dka/dka_reference.py` (DKA) implement the model literally, with per-pair loops and,
for DKA, per-query filters and direct Gaussian conditioning, as the ground truth for the layers. To run the tests on
the CPU on a machine with a GPU, set `CUDA_VISIBLE_DEVICES=-1`.

## Repository structure

```
dka/
├── dka_attention.py         # MultiheadIsotropicDKA (exact pooling)
├── dka_kernels.py           # DKA's row recursions, Kalman weights and update
├── dka_reference.py         # literal implementation of DKA (ground truth for its tests)
├── fused_dka.py             # the fused DKA kernel (Triton, lean): forward, backward, autograd
├── fused_dka_reference.py   # its specification and blocked reference
├── dkac_attention.py        # MultiheadIsotropicDKAC (composite pooling)
├── reference.py             # literal implementation of DKA-C (ground truth for its tests)
├── fused.py                 # Triton kernels of the lean DKA-C and RFA (forward and backward)
├── fused_reference.py       # their specification and blocked reference
├── flex.py                  # DKA-C and RFA through FlexAttention (two passes)
├── attention.py             # MultiheadIsotropicRFA
├── config.py                # DKAConfig, DKACConfig, RFAConfig
├── kernels.py               # rotations, decay, covariances, residual norms, logits
├── init.py                  # frequency, decay and complex-projection initialization
├── legacy.py                # loading checkpoints from earlier versions of the RFA code
├── model/                   # Backbone, LanguageModel; baselines/ holds the baseline attention (presets B1-B11)
├── training/                # training loops, datasets, presets
└── utils/
train_lm.py, eval_extrapolation.py   # training, perplexity against length
scripts/                     # data download (download_data.py) and a sequential training queue (run_queue.ps1)
evals/                       # evaluations of trained models: long-context PG-19, eviction, positions, sliding window,
                             # paired comparisons, per-head diagnostics and probes, retrieval and MQAR fine-tunes
figures/                     # the paper figures
benchmarks/                  # kernel benchmarks (bench_dka_fused.py, bench_gpu.py) and a training-time calculator
dynamics/, visualization/    # simulators (and dynamics_compare.py) and plots from the RFA paper
tests/
```

The RFA paper's notebooks (training and analysis) are in the
[RFA repository](https://github.com/PCR-git/Robust-Filter-Attention).

## License

MIT (see `LICENSE`).

## Citation

```bibtex
@misc{racioppo2026dka,
  title         = {Dynamical Kernel Attention: Estimating the Present from a Record of the Past},
  author        = {Racioppo, Peter},
  year          = {2026},
  eprint        = {2610.24026},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2610.24026}
}

@inproceedings{racioppo2026rfa,
  title     = {Robust Filter Attention: Self-Attention as Precision-Weighted State Estimation},
  author    = {Racioppo, Peter},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year      = {2026}
}
```

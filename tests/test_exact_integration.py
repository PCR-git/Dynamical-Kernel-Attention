"""
Integration checks of DKA in the model code (presets, configs, language models) and of the stick-breaking
baseline B11. Runs on the CPU.

    python tests/test_exact_integration.py
"""

import re
import copy
import os
import sys
import time

import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "evals")]   # eval_eviction

from dka import DKAConfig, MultiheadIsotropicDKAC, MultiheadIsotropicDKA
from dka.dka_kernels import kalman_log_weights
from dka.model.baselines.attention import stick_breaking
from dka.model.blocks import build_attention
from dka.training.presets import PRESETS, make_args, build_backbone, build_language_model

F64 = torch.float64
K_PRESETS = [name for name in PRESETS if name.startswith("K")]


def small(preset, **kw):
    return make_args(preset, d_e=32, d_k_total=32, d_v_total=32, n_heads=4, num_blocks=2, **kw)


def close(a, b, tol):
    err = (a - b).abs().max().item()
    assert err <= tol, f"max abs error {err:.3e} > {tol:.1e}"


def test_presets_build_dka_layers():
    """Every K preset builds a language model whose attention layers are DKA, with the preset's options."""
    expect = {"K3.F": dict(variance="frozen"), "K3.O": dict(anchor="observation"),
              "K3.noT": dict(temperature=False), "K3.A": dict(variance="adjoint"),
              "K3.lean": dict(variance="adjoint", flat_precision=True, robust_weight=False),
              "K3.lean.tr": dict(flat_precision=True, robust_weight=False, kernel="triton"),
              "K3.lean.F": dict(variance="frozen", flat_precision=True, robust_weight=False),
              "K3.lean.etaj": dict(variance="adjoint", flat_precision=True, robust_weight=False, key_noise="token"),
              "K3.lean.tr.etaj": dict(flat_precision=True, robust_weight=False, kernel="triton", key_noise="token"),
              "K3.exp": dict(variance="adjoint", robust_weight=False),
              "K3.flat": dict(variance="adjoint", flat_precision=True)}
    for preset in K_PRESETS:
        model = build_language_model(small(preset))
        layers = [m for m in model.modules() if isinstance(m, MultiheadIsotropicDKAC)]
        assert len(layers) == 2 and all(isinstance(m, MultiheadIsotropicDKA) for m in layers), preset
        cfg = layers[0].config
        want = dict(variance="chunked", anchor="proximal", temperature=True, chunk=16, flat_precision=False,
                    robust_weight=True)
        base = re.sub(r"\.(trk2?|trkp\.[\w.]+|p12p?)$", "", preset)     # task variants keep their model's options
        want.update(expect.get(base, {}))
        if preset.startswith("K3.ref"):     # the thread-model references and their variants: the preset's own flags
            a = small(preset)
            want.update(robust_weight=a.use_robust_weight, weight=a.dka_weight, kernel=a.dka_kernel,
                        variance=getattr(a, "dka_variance", "chunked"), output=getattr(a, "dka_output", "innovation"),
                        exclude_current=getattr(a, "dka_exclude_current", False),
                        flat_precision=getattr(a, "dka_flat_precision", False))
        assert all(getattr(cfg, k) == v for k, v in want.items()), (preset, cfg)


def test_language_model_trains_one_step():
    """A K preset language model gives a finite loss and finite gradients on every parameter (CPU)."""
    for preset in ("K3", "K3.F", "K3.O"):
        torch.manual_seed(0)
        model = build_language_model(small(preset, vocab_size=97))
        ids = torch.randint(0, 97, (2, 40))
        loss = model.loss(ids)
        loss = loss[0] if isinstance(loss, tuple) else loss
        assert torch.isfinite(loss), preset
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), (preset, name)


def test_dka_and_dkac_share_parameters():
    """K3 and its DKA-C twin D3.b1.r1e4 have the same parameters (names, shapes, initialization): a DKA-C checkpoint loads."""
    torch.manual_seed(1)
    dkac = build_backbone(small("D3.b1.r1e4"))
    torch.manual_seed(1)
    dka = build_backbone(small("K3"))
    sd_d, sd_k = dkac.state_dict(), dka.state_dict()
    assert list(sd_d) == list(sd_k)
    assert all(torch.equal(sd_d[k], sd_k[k]) for k in sd_d)
    dka.load_state_dict(sd_d, strict=True)


def test_build_attention_dispatch():
    """build_attention returns a DKA layer for a DKAConfig (a DKACConfig subclass), not a DKA-C layer."""
    layer = build_attention(DKAConfig(d_model=16, n_heads=2, head_dim=4))
    assert type(layer) is MultiheadIsotropicDKA


def test_dka_rejects_zero_decay_heads():
    try:
        build_backbone(small("K3", zero_frac=0.25))
    except ValueError:
        return
    raise AssertionError("zero-decay heads should be rejected")


def test_stick_breaking_weights():
    """B11's weights equal the literal definition (as published, j < i; with current=True, j <= i), with the query's
    own key DKA's unrolled-gain weights with K = sigmoid(s), and leave a nonnegative remainder."""
    g = torch.Generator().manual_seed(2)
    s = 2 * torch.randn(2, 3, 7, 7, generator=g, dtype=F64)
    beta = torch.sigmoid(s)
    for current in (False, True):
        lit = torch.zeros_like(s)
        for i in range(7):
            last = i if current else i - 1
            for j in range(last + 1):
                lit[..., i, j] = beta[..., i, j] * torch.prod(1 - beta[..., i, j + 1:last + 1], dim=-1)
        close(stick_breaking(s, current=current), lit, 1e-12)
        close(stick_breaking(s[..., 3:, :], i0=3, current=current), lit[..., 3:, :], 1e-12)   # a block of rows
    A = stick_breaking(s, current=True)
    via_dka = kalman_log_weights(F.logsigmoid(s).permute(0, 2, 3, 1), F.logsigmoid(-s).permute(0, 2, 3, 1)).exp()
    close(A, via_dka.permute(0, 3, 1, 2), 1e-12)
    assert (A.sum(-1) <= 1 + 1e-12).all()


def test_stick_breaking_baseline_model():
    """B11 and its variants build and train one step; non-causal use is rejected."""
    for preset in ("B11", "B11.rope", "B11.rbgn", "B11.upd"):
        model = build_language_model(small(preset, vocab_size=97))
        loss = model.loss(torch.randint(0, 97, (2, 30)))
        loss = loss[0] if isinstance(loss, tuple) else loss
        assert torch.isfinite(loss), preset
        loss.backward()
    layer = [m for m in build_backbone(small("B11")).modules() if hasattr(m, "config") and
             getattr(m.config, "stick_breaking", False)][0]
    try:
        layer(torch.randn(1, 5, 32), causal=False)
    except ValueError:
        return
    raise AssertionError("non-causal stick-breaking should be rejected")


def test_stick_breaking_query_blocks():
    """The baseline's query blocks (query_chunk) give the same weights and output as all queries at once."""
    from dka.model.baselines import MultiHeadAttentionLayer
    from dka.model.config import AttentionConfig
    torch.manual_seed(7)
    for kw in (dict(), dict(sb_remainder=True, sb_group_norm=True), dict(output="update"), dict(sb_current=True)):
        layer = MultiHeadAttentionLayer(AttentionConfig(d_model=16, n_heads=2, width=16, rope="rope",
                                                        stick_breaking=True, **kw)).double()
        x = torch.randn(2, 23, 16, dtype=F64)
        full = layer(x)[0]
        layer.query_chunk = 5
        close(layer(x)[0], full, 1e-12)


def test_checkpoint_attention_type():
    """checkpoint_args maps the composite method's old attention_type "dka" (checkpoints before 2026-12-13) to
    "dkac", and leaves the exact estimator's "dka" (its args have dka_variance) alone."""
    from argparse import Namespace
    from dka.training.presets import checkpoint_args
    old = Namespace(attention_type="dka", dka_length_temper=None)
    assert checkpoint_args({"args": old, "model_state_dict": {}}).attention_type == "dkac"
    new = make_args("K3")
    assert checkpoint_args({"args": new, "model_state_dict": {}}).attention_type == "dka"
    assert checkpoint_args({"args": make_args("D3.b1.r1e4"), "model_state_dict": {}}).attention_type == "dkac"


def _windowed_matches_truncated(layer, x, W, tol):
    """With eval_eviction's uniform window W, the output at each query i >= W - 1 equals the layer applied to the
    last W tokens alone (the layers are shift-invariant at regular positions)."""
    import eval_eviction as ev
    hook = layer.register_forward_pre_hook(lambda mod, inp: ev.CUT.update(layer=mod))
    try:
        ev.CUT.update(policy="uniform", W=W, kept=[])
        with torch.no_grad():
            out = layer(x)[0]
        ev.CUT.update(policy=None, W=None)
        with torch.no_grad():
            for i in range(W - 1, x.shape[1]):
                close(out[:, i], layer(x[:, i - W + 1:i + 1])[0][:, -1], tol)
            assert (out[:, -1] - layer(x)[0][:, -1]).abs().max() > 1e-6       # the window does change the output
    finally:
        ev.CUT.update(policy=None, W=None)
        hook.remove()


def test_eviction_dka_is_a_restart():
    """eval_eviction evicts a DKA key by setting its reliability to 0; under the stationary prior this is exactly
    the row's filter restarted at the oldest kept key."""
    torch.manual_seed(4)
    layer = MultiheadIsotropicDKA(DKAConfig(d_model=16, n_heads=2, head_dim=4, damping=0.3)).double()
    _windowed_matches_truncated(layer, torch.randn(2, 14, 16, dtype=F64), W=5, tol=1e-10)


def test_eviction_stick_breaking_is_a_restart():
    """eval_eviction evicts a stick-breaking key by setting its score to -inf: the same as never having seen it."""
    from dka.model.baselines import MultiHeadAttentionLayer
    from dka.model.config import AttentionConfig
    torch.manual_seed(5)
    layer = MultiHeadAttentionLayer(AttentionConfig(d_model=16, n_heads=2, width=16, rope="rope",
                                                    stick_breaking=True)).double()
    _windowed_matches_truncated(layer, torch.randn(2, 14, 16, dtype=F64), W=5, tol=1e-12)


def test_eviction_profile_dka():
    """The calibration profile of a DKA layer is, per head, the mean share of the weight alpha E beyond each lag:
    in [0, 1] and nonincreasing in the lag."""
    import eval_eviction as ev
    torch.manual_seed(6)
    layer = MultiheadIsotropicDKA(DKAConfig(d_model=16, n_heads=2, head_dim=4, damping=0.3)).double()
    hook = layer.register_forward_pre_hook(lambda mod, inp: ev.CUT.update(layer=mod))
    try:
        ev.CUT.update(policy="profile", prof={})
        with torch.no_grad():
            layer(torch.randn(2, 40, 16, dtype=F64))
        prof = ev.CUT["prof"][layer]
        assert prof.shape == (len([T for T in ev.GRID if T < 40]), 2)
        assert (prof >= 0).all() and (prof <= 1 + 1e-6).all() and (prof.diff(dim=0) <= 1e-6).all()
    finally:
        ev.CUT.update(policy=None, prof={})
        hook.remove()



# --- GPU (skipped without one) ---

def _lm_grads(lm, ids):
    lm.zero_grad()
    loss, _ = lm.loss(ids, ids, causal=True)
    loss.backward()
    return loss.detach(), {n: p.grad.clone() for n, p in lm.named_parameters() if p.grad is not None}


def test_compiled_matches_eager():
    """In-place torch.compile of a DKA backbone: same loss, float32-level gradients, unchanged state_dict keys."""
    if not torch.cuda.is_available():
        print("  (no GPU, skipped)")
        return
    for preset in ("K3", "K3.A", "K3.F", "K3.O", "K3.lean"):
        torch.manual_seed(0)
        eager = build_language_model(small(preset, vocab_size=100)).cuda()
        comp = copy.deepcopy(eager)
        comp.backbone.compile()
        ids = torch.randint(0, 100, (2, 64), device="cuda")
        (le, ge), (lc, gc) = _lm_grads(eager, ids), _lm_grads(comp, ids)
        assert torch.allclose(le, lc, rtol=1e-4), preset
        assert all((ge[n] - gc[n]).norm() <= 1e-2 * ge[n].norm() + 1e-6 for n in ge), preset
        assert list(comp.state_dict()) == list(eager.state_dict())


def test_bf16_autocast():
    """Under bf16 autocast the row recursion and the cumulative sums of the weights stay in float32, and the loss
    and gradients stay finite and close to float32."""
    if not torch.cuda.is_available():
        print("  (no GPU, skipped)")
        return
    import dka.dka_attention as dka_mod
    for preset in ("K3", "K3.A", "K3.F", "K3.lean"):
        torch.manual_seed(0)
        lm = build_language_model(small(preset, vocab_size=100, seq_len=256)).cuda()
        ids = torch.randint(0, 100, (2, 256), device="cuda")
        l32, g32 = _lm_grads(lm, ids)
        dtypes, wrapped = [], {}

        def recording(f):
            def g(*a, **k):
                out = f(*a, **k)
                dtypes.extend(x.dtype for x in (out if isinstance(out, tuple) else (out,)))
                return out
            return g

        for fn in ("row_riccati_chunked", "row_riccati_adjoint", "row_riccati_frozen", "kalman_log_weights"):
            wrapped[fn] = getattr(dka_mod, fn)
            setattr(dka_mod, fn, recording(wrapped[fn]))
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                l16, g16 = _lm_grads(lm, ids)
        finally:
            for fn, orig in wrapped.items():
                setattr(dka_mod, fn, orig)
        assert all(dt == torch.float32 for dt in dtypes), (preset, set(dtypes))
        assert torch.isfinite(l16) and all(torch.isfinite(g).all() for g in g16.values()), preset
        assert abs(l16 - l32) < 2e-2 * l32, (preset, l16, l32)
        rel = max(((g16[n] - g32[n]).norm() / (g32[n].norm() + 1e-12)).item() for n in g32)
        print(f"  {preset:5s} bf16 loss {l16.item():.4f} vs fp32 {l32.item():.4f}; "
              f"worst relative gradient error {rel:.3f}")
        assert rel < 0.2, preset


def test_gpu_paper_size():
    """Forward/backward at the 19.4M model's size (d=256, 8 heads, 6 blocks, L=512, B=16): DKA against DKA-C."""
    if not torch.cuda.is_available():
        print("  (no GPU, skipped)")
        return
    x = torch.randn(16, 512, 256, device="cuda")
    for preset in ("D3.b1.r1e4", "K3.A", "K3.F"):
        net = build_backbone(make_args(preset)).cuda()
        net(x)[0].square().mean().backward()   # warm-up
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        for _ in range(3):
            out, _ = net(x)
            out.square().mean().backward()
        torch.cuda.synchronize()
        print(f"  {preset:10s} fwd+bwd: {(time.time() - t0) / 3 * 1000:.0f} ms, "
              f"peak mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
        assert torch.isfinite(out).all()
        del net, out
        torch.cuda.empty_cache()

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

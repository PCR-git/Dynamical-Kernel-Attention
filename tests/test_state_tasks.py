"""Tests of dka/training/state_tasks.py: the A5 word problem and proactive interference (CPU)."""
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from dka.training.state_tasks import A5Task, InterferenceTask, a5_elements, loss_fn, make_model  # noqa: E402


def test_a5_group():
    """60 even permutations, the identity first; the table is a group product (identity, inverses, associativity on
    a sample) that is not commutative."""
    perms, mul = a5_elements()
    assert len(perms) == 60 and perms[0] == (0, 1, 2, 3, 4)
    assert (mul[0] == np.arange(60)).all() and (mul[:, 0] == np.arange(60)).all()
    assert all((mul[a] == 0).sum() == 1 for a in range(60))
    rng = np.random.default_rng(0)
    for a, b, c in rng.integers(0, 60, (500, 3)):
        assert mul[mul[a, b], c] == mul[a, mul[b, c]]
    assert (mul != mul.T).any()


def test_a5_targets_are_prefix_products():
    _, mul = a5_elements()
    d = A5Task().sample(3, 20, np.random.default_rng(1))
    g, y = d["inputs"][0], d["target"]
    for b in range(3):
        p = 0
        for t in range(20):
            p = mul[p, g[b, t]]
            assert y[b, t] == p
    m = A5Task().metrics(y.copy(), d)
    assert m["acc"] == 1.0 and m["solved_length"] == 20
    wrong = y.copy()
    wrong[:, 7] = (wrong[:, 7] + 1) % 60
    assert A5Task().metrics(wrong, d)["solved_length"] == 7


def test_interference_stream():
    """Every key gets `updates` updates, never twice in a row; the queries ask every key once, after the stream; the
    target is the key's last value; `earlier` marks the key's earlier values other than the final one."""
    task = InterferenceTask(n_keys=5, n_values=7)
    u = 6
    d = task.sample(4, u, np.random.default_rng(2))
    keys, values = d["inputs"]
    K, n_up = task.n_keys, task.n_keys * u
    assert keys.shape == (4, n_up + K)
    for b in range(4):
        stream = keys[b, :n_up]
        assert (np.bincount(stream, minlength=K) == u).all()
        assert (stream[1:] != stream[:-1]).mean() > 0.95                   # forced repeats only at the very end
        assert sorted(keys[b, n_up:] - K) == list(range(K)) and (values[b, n_up:] == task.n_values).all()
        for t in range(n_up, n_up + K):
            k = keys[b, t] - K
            hist = values[b, :n_up][stream == k]
            assert d["target"][b, t] == hist[-1]
            want = np.zeros(task.n_values, bool)
            want[hist[:-1]] = True
            want[hist[-1]] = False
            assert (d["earlier"][b, t] == want).all()
    assert (d["target"][:, :n_up] == -1).all()


def test_interference_metrics():
    task = InterferenceTask(n_keys=4, n_values=50)
    d = task.sample(64, 10, np.random.default_rng(3))
    pred = d["target"].copy()
    m = task.metrics(pred, d)
    assert m["acc"] == 1.0
    q = np.argwhere(d["target"] >= 0)
    b, t = q[0]
    stale = np.flatnonzero(d["earlier"][b, t])[0]
    pred[b, t] = stale
    m = task.metrics(pred, d)
    assert m["acc"] < 1.0 and m["stale_share"] == 1.0


def test_models_train_on_both_tasks():
    """The reference DKA and DKA-C, stick-breaking and RoPE + ALiBi take a training step on A5 (two blocks) and PI
    (explicit kernels, CPU): finite loss and gradients."""
    from dka.training.presets import make_args, build_backbone
    from dka.training.state_tasks import make_task
    for preset in ("K3.ref.a5.d2", "D3.ref.pi", "B11.a5.d1", "B2.rope.pi", "K3.ref.pi", "K3.ref.frz.a5.d1"):
        args = make_args(preset, device="cpu", batch_size=2, d_e=32, d_k_total=32, d_v_total=32, n_heads=2,
                         dka_kernel="explicit")
        task = make_task(args)
        torch.manual_seed(0)
        model = make_model(task, build_backbone(args), args.d_e)
        d = task.sample(2, 12 if isinstance(task, A5Task) else 3, np.random.default_rng(0))
        loss = loss_fn(model([torch.as_tensor(x) for x in d["inputs"]]), torch.as_tensor(d["target"]))
        loss.backward()
        assert torch.isfinite(loss), preset
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None), preset


if __name__ == "__main__":
    failed = 0
    for name, fn in [(n, f) for n, f in globals().items() if n.startswith("test_")]:
        try:
            fn()
            print(f"[pass]  {name}")
        except Exception as e:
            failed += 1
            print(f"[FAIL]  {name}: {e!r}")
    print(f"\n{failed} failing test(s)")
    sys.exit(failed > 0)

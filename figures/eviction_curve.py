"""
Perplexity against cache size at L = 4096 (Section "Cache Eviction", Figure fig:eviction), into
images/eviction/eviction_curve.pdf (and .png):

    python figures/eviction_curve.py [--dir C:/dka_runs]

Reads the eviction_*.txt / .log sweeps written by eval_eviction.py (rows "model policy [param] cache ppl ...") and
plots perplexity on positions 2048-4096 against kept keys per head: lines for sliding windows (RoPE, ALiBi, RFA,
DKA-C; DKA-C's also at the per-head policies' cache sizes), calibrated windows (eps sweep, fitted on validation blocks)
for ALiBi and DKA-C, ALiBi's slope windows, DKA-C's windows of k horizons (lags < k / mu_h, from the decay rates
alone; also capped at the training length), the worst-case bound of Proposition 2 at eps = 0.01 as one point, and
dotted horizontal lines at each model's full-context perplexity. No GPU needed.
"""
import argparse
import os
import re

import matplotlib.pyplot as plt

from common import IMAGES

# sweep file -> which (model, policy) rows to take from it
SOURCES = {
    "eviction_sweep.txt": {("B2", "uniform"), ("B2", "full"), ("B2", "thresh")},
    "eviction_b1_rerun.txt": {("B1", "uniform")},                       # RoPE: seed 2025 rerun on the current code
    "eviction_b1.txt": {("DKA-C", "uniform"), ("DKA-C", "full"), ("DKA-C", "bound"), ("DKA-C", "boundcap")},
    "eviction_b1_others.txt": {("RFA", "uniform"), ("RFA", "full")},
    "eviction_b1_matched.txt": {("DKA-C", "uniform")},                                # W at the per-head cache sizes
    "eviction_b1_val_part1.log": {("DKA-C", "cal"), ("RFA", "cal"), ("DKA-C", "calcap")},
    "eviction_b1_val2.txt": {("ALiBi", "cal")},
    "eviction_horizon.txt": {("DKA-C", "horizon"), ("DKA-C", "horizoncap")},              # k horizons, lags < k / mu_h
}
NAMES = {"B1": "RoPE", "B2": "ALiBi", "ALiBi": "ALiBi", "RFA": "RFA", "DKA-C": "DKA-C"}
COLORS = {"RoPE": "#E69F00", "ALiBi": "#0072B2", "RFA": "#CC79A7", "DKA-C": "#000000"}
ROW = re.compile(r"^(\w+)\s+(?:(full)|(uniform|calcap|cal|boundcap|bound|thresh|horizoncap|horizon)\s+([\d.e-]+))"
                 r"\s+([\d.]+)\s+([\d.]+)\s")


def read_rows(directory):
    """{(model, policy): [(cache, ppl, param), ...]} with model names mapped to the paper's."""
    out = {}
    for fname, wanted in SOURCES.items():
        with open(os.path.join(directory, fname), encoding="utf-8") as f:
            for line in f:
                m = ROW.match(line)
                policy = m and (m[2] or m[3])
                if m and (m[1], policy) in wanted:
                    param = float(m[4]) if m[4] else None
                    out.setdefault((NAMES[m[1]], policy), []).append((float(m[5]), float(m[6]), param))
    return {k: sorted(set(v)) for k, v in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=os.environ.get("DKA_EVICTION_DIR", "C:/dka_runs"))
    cli = p.parse_args()
    rows = read_rows(cli.dir)

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    xy = lambda pts: tuple(zip(*[(c, p) for c, p, _ in pts]))
    for model in ("RoPE", "ALiBi", "RFA", "DKA-C"):
        c = COLORS[model]
        x, y = xy(rows[(model, "uniform")])
        ax.plot(x, y, "-o", color=c, ms=3.5, lw=1.4, label=f"{model}, sliding window")
        if (model, "full") in rows and rows[(model, "full")][0][1] < 26.0:     # RoPE's full context is off the axis
            y_full = rows[(model, "full")][0][1]
            ax.axhline(y_full, color=c, ls=":", lw=1.0)
            ax.text(3200, y_full + 0.05, f"{model}, full context", color=c, fontsize=6.5, ha="right", va="bottom")
    for model, marker in (("ALiBi", "^"), ("DKA-C", "s")):
        x, y = xy(rows[(model, "cal")])
        ax.plot(x, y, marker, color=COLORS[model], mfc="white", ms=6, mew=1.3, ls="--", lw=0.8,
                label=f"{model}, calibrated")
    hz = [pt for pt in rows[("DKA-C", "horizon")] if pt[1] < 26.0]       # k horizons per head; k = 1 is off the axis
    x, y = xy(hz)
    ax.plot(x, y, "-D", color=COLORS["DKA-C"], ms=5, lw=1.0, label="DKA-C, $k$ horizons")
    offsets = {1.5: (5, 2), 2: (5, 2), 3: (-4, -11), 5: (-2, 6)}
    for cache, ppl, k in hz:
        if k in offsets:
            ax.annotate(f"$k$={k:g}", (cache, ppl), textcoords="offset points", xytext=offsets[k], fontsize=6)
    bound = [pt for pt in rows[("DKA-C", "bound")] if abs(pt[2] - 0.01) < 1e-9]       # the worst-case bound, eps = 0.01
    x, y = xy(bound)
    ax.plot(x, y, "*", color=COLORS["DKA-C"], ms=9, ls="none", label=r"DKA-C, worst-case bound ($\varepsilon$=0.01)")
    x, y = xy(rows[("ALiBi", "thresh")])
    ax.plot(x, y, "v", color=COLORS["ALiBi"], ms=5.5, ls="none", label="ALiBi, slope windows")
    cap = [pt for pt in rows[("DKA-C", "horizoncap")] if pt[1] < 26.0]
    x, y = xy(cap)
    ax.plot(x, y, "P", color=COLORS["DKA-C"], ms=6, ls="none", label="DKA-C, $k$ horizons capped at 512")
    for cache, ppl, k in cap:
        ax.annotate(f"{k:g}", (cache, ppl), textcoords="offset points", xytext=(-3, -10), fontsize=6)

    ax.set_xscale("log")
    ax.set_xlim(48, 3300)
    ax.set_ylim(21.2, 26.0)
    ax.set_xticks([64, 128, 256, 512, 1024, 2048])
    ax.set_xticklabels(["64", "128", "256", "512", "1024", "2048"])
    ax.set_xlabel("keys kept per head")
    ax.set_ylabel("perplexity (positions 2048-4096)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7, ncol=2, loc="upper right", frameon=False)
    fig.tight_layout()

    out_dir = os.path.join(IMAGES, "eviction")
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"eviction_curve.{ext}"), dpi=200)
    print("wrote", os.path.join(out_dir, "eviction_curve.pdf"))
    off = {f"{m} {pol}": [(round(k), v) for k, v, _ in pts if v > 26.0 or k < 48] for (m, pol), pts in rows.items()}
    print("off-axis:", {m: v for m, v in off.items() if v})


if __name__ == "__main__":
    main()

"""
Reproduction check (RUNBOOK.md, step 4): compares this machine's S2 runs of the reference DKA and DKA-C
(K3.ref.ovw, D3.ref.ovw) with the results in handoff/reference/, run on the authors' machine with the same code.
Every metric (relative MSE, per seed, at 512 and 2048 tokens) must agree within TOL; the training seeds are fixed, so
only GPU arithmetic differs (expected differences: a few thousandths).

    python handoff/check_reproduction.py [--runs runs]

Prints PASS or FAIL per metric and exits with status 1 on any failure.
"""
import argparse
import glob
import json
import os
import sys

TOL = 0.01
METRICS = ("all", "conflict", "superseded_n1-7", "superseded_n8-15", "superseded_n16+")
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    cli = p.parse_args()
    failed = False
    for preset in ("K3.ref.ovw", "D3.ref.ovw"):
        ref = json.load(open(os.path.join(HERE, "reference", f"{preset}.results.json")))
        found = sorted(glob.glob(os.path.join(cli.runs, "tracking", f"{preset}__*", "results.json")))
        if not found:
            print(f"FAIL {preset}: no results.json under {cli.runs}/tracking/{preset}__*")
            failed = True
            continue
        mine = json.load(open(found[-1]))
        for seed, by_len in ref["seeds"].items():
            if seed not in mine["seeds"]:
                print(f"FAIL {preset} seed {seed}: missing (the run did not finish all three seeds)")
                failed = True
                continue
            for L in ("512", "2048"):
                for m in METRICS:
                    a, b = by_len[L][m], mine["seeds"][seed][L][m]
                    ok = abs(a - b) <= TOL
                    failed |= not ok
                    print(f"{'PASS' if ok else 'FAIL'} {preset} seed {seed} @{L} {m:17s} reference {a:.4f} "
                          f"here {b:.4f}")
    print("\nREPRODUCTION FAILED: stop and report (RUNBOOK.md)" if failed else "\nREPRODUCTION OK")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

"""
USHCN next-measurement prediction (paper, Appendix "USHCN"): daily climate records of 1,114 stations of the United
States Historical Climatology Network, 1996-2000, in the release of GRU-ODE-Bayes (De Brouwer et al., NeurIPS 2019;
github.com/edebrouwer/gru_ode_bayes, data_preproc/Climate/process.py) distributed with t-PatchGNN (Zhang et al., ICML
2024; github.com/usail-hkust/t-PatchGNN, data/ushcn/raw/small_chunked_sporadic.csv).

The release: columns ID, Time, Value_0..4, Mask_0..4; each row a (station, day) with the variables read that day. It
keeps a random 5% of each station's daily readings of each variable (about 70 readings per variable and station over
the four years) and z-scores each variable over all stations, so no further normalization is applied here. Times are
in the release's units, 2500 units for 1950-01-01 to 2000-12-31 (18,627 days), so a unit is 7.4508 days (the annual
cycle of the temperatures peaks there); here they are converted to days. The variables are not labelled in the
release; from their statistics: 0 precipitation (73% zeros), 1 snowfall and 2 snow depth (92-96% zeros), 3 and 4 the
maximum and minimum temperatures (annual cycle, correlation 0.75-0.77 with a yearly sinusoid).

The task is PhysioNet's next-measurement prediction (dka/training/physionet.py, p12_task="next", here
p12_dataset="ushcn"): per reading a query token then an observation token, in time order with ties by variable; every
model receives the times in days. Stations split 80/10/10 by a seeded permutation (by ID order). Buckets per query from
its variable's earlier readings at the station: dense (>= 3 in the preceding DENSE_D days), sparse (exactly 1), after
gap (none in the preceding GAP_D days, some earlier), first (none before).
"""
import os

import numpy as np

VARIABLES = ("PRCP", "SNOW", "SNWD", "TEMP_A", "TEMP_B")    # inferred, see above (the two temperatures unordered)
N_VARS = len(VARIABLES)
DAYS_PER_UNIT = 18627 / 2500                              # the release's time unit, in days
DENSE_D, GAP_D = 30.0, 60.0                               # bucket windows, days
TIME_UNIT = 1.0                                           # model time unit: one day
FILE = "small_chunked_sporadic.csv"


def load_records(root="datasets/ushcn"):
    """Per station, in ID order: (id, t days [n], k [n], x [n]), sorted by time and then variable."""
    import pandas as pd
    d = pd.read_csv(os.path.join(root, FILE))
    records = []
    for sid, g in d.groupby("ID", sort=True):
        t = g["Time"].to_numpy() * DAYS_PER_UNIT
        vals = g[[f"Value_{k}" for k in range(N_VARS)]].to_numpy()
        mask = g[[f"Mask_{k}" for k in range(N_VARS)]].to_numpy() > 0
        rows, ks = np.nonzero(mask)
        tt, kk, xx = t[rows], ks.astype(np.int64), vals[rows, ks]
        order = np.lexsort((kk, tt))
        records.append((int(sid), tt[order], kk[order], xx[order]))
    return records


def split_indices(n, seed=0):
    """(train, val, test) index arrays, 80/10/10 of the n stations (in ID order) by a seeded permutation."""
    perm = np.random.default_rng(seed).permutation(n)
    a, b = int(0.8 * n), int(0.9 * n)
    return np.sort(perm[:a]), np.sort(perm[a:b]), np.sort(perm[b:])


def load_records_next(root="datasets/ushcn"):
    """The stations, (train, val, test) indices and the normalization (lo, hi) = (0, 1): the release is already
    z-scored per variable."""
    records = load_records(root)
    return records, split_indices(len(records)), (np.zeros(N_VARS), np.ones(N_VARS))

"""Micro smoke test: same seeds through the batch kernel, print a digest of the trajectory.

Run twice (with and without NUMBA_DISABLE_JIT=1) and compare the digests.
"""
import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eescf_sim_v22 as S
import posthoc as PH

theta = S.build_theta(2.0, 0.0)
cfg = dict(fail_rate=0.05, d_low=0.0, d_high=0.02, r_base=0.0, r_fault=0.5, p0=2, auto_level=4)
seeds = np.random.SeedSequence(12345).generate_state(8, dtype=np.uint64)
for sc in ({"name": "Earth-Moon", "L": 1.3, "lam": 1.0},
           {"name": "Earth-Mars", "L": 720.0, "lam": 0.01}):
    for mode in ("repeated", "single"):
        r = S.run_batch(cfg, sc, theta, seeds, 600, mode, 200, 5)
        h = hashlib.sha256(r["P_hist"].tobytes()).hexdigest()[:16]
        n_ep, cnt, ssum = PH.episode_metrics(r["P_hist"].astype(np.int64),
                                             r["fault_hist"].astype(np.int64), 5, int(np.ceil(sc["L"])))
        print(f"{sc['name']:<12} {mode:<9} P_hist={h} episodes={int(n_ep.sum())} "
              f"dwell_sum={ssum[0].sum():.0f} csi={r['csi'].mean():.6f}")
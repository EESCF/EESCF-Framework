#!/usr/bin/env python3
"""Sensitivity of revised metrics to assumed parameters and dwell length K.
MODEL SIMULATION RESULTS ONLY - NOT MEASURED DATA."""
import csv, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eescf_sim_v22 as S
import posthoc as PH

OUT = os.path.abspath(os.path.join(HERE, "..", "results"))
N_MC, T, B, SEED = 2000, 3600, 500, 20261209
DEFN = ["dwell", "exact", "band", "oldgate_pm1", "oldgate_exact"]


def main():
    seeds = np.random.SeedSequence(SEED).generate_state(N_MC, dtype=np.uint64)
    idx = S.boot_indices(N_MC, B, np.random.default_rng(SEED + 1))
    moon = {"name": "Earth-Moon", "L": 1.3, "lam": 1.0}
    mars = {"name": "Earth-Mars", "L": 720.0, "lam": 0.01}
    base = {"name": "Zero-delay baseline", "L": 0.0, "lam": 1.0}
    variants = []
    for K in (3, 5, 8):
        variants.append((f"dwell_K={K}", 2.0, 0.0, 0.5, K))
    for stay in (0.0, 1.0, 4.0, 8.0):
        variants.append((f"theta_stay={stay:g}", stay, 0.0, 0.5, 5))
    for bias in (0.5, 1.0):
        variants.append((f"theta_bias={bias:g}", 2.0, bias, 0.5, 5))
    for rf in (0.0, 0.9):
        variants.append((f"R_fault={rf:g}", 2.0, 0.0, rf, 5))

    rows = []
    for name, stay, bias, rf, K in variants:
        theta = S.build_theta(stay, bias)
        cfg = dict(fail_rate=0.05, d_low=0.0, d_high=0.02, r_base=0.0, r_fault=rf, p0=2, auto_level=4)
        for mode in ("repeated", "single"):
            res = {}
            for sc in (base, moon, mars):
                r = S.run_batch(cfg, sc, theta, seeds, T, mode, 600, K)
                n_ep, cnt, ssum = PH.episode_metrics(r["P_hist"].astype(np.int64), r["fault_hist"].astype(np.int64),
                                                     K, int(np.ceil(sc["L"])))
                res[sc["name"]] = (r, n_ep, cnt, ssum)
            b = res[base["name"]]
            for sc in (base, moon, mars):
                r, n_ep, cnt, ssum = res[sc["name"]]
                csi = S.boot_mean(r["csi"], idx)
                av = S.boot_mean(r["av_within"], idx)
                row = {"variant": name, "mode": mode, "scenario": sc["name"], "dwell_K": K,
                       "theta_stay": stay, "theta_bias": bias, "r_fault": rf,
                       "CSI_persistence": round(csi[0], 4), "CSI_lo": round(csi[1], 4), "CSI_hi": round(csi[2], 4),
                       "CSI_safe_range": round(float(r["csi_safe_range"].mean()), 4),
                       "AV_within": round(av[0], 4), "AV_lo": round(av[1], 4), "AV_hi": round(av[2], 4),
                       "SF": round(float(r["sf"].mean()), 4),
                       "mean_P": round(r["mean_P"], 4)}
                for d, nm in enumerate(DEFN):
                    ili = S.boot_pooled_ratio(ssum[d], cnt[d], b[3][d], b[2][d], idx, idx)
                    row[f"ILI_{nm}"] = round(ili[0], 4)
                    row[f"ILI_{nm}_lo"] = round(ili[1], 4)
                    row[f"ILI_{nm}_hi"] = round(ili[2], 4)
                    row[f"censored_{nm}"] = round(float(1 - cnt[d].sum() / max(n_ep.sum(), 1)), 4)
                rows.append(row)
        print("done", name, flush=True)
    with open(os.path.join(OUT, "sensitivity_v22.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()

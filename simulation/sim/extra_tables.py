#!/usr/bin/env python3
"""Candidate-metric table (with bootstrap CIs) and lambda-sensitivity at Mars latency.
MODEL SIMULATION RESULTS ONLY - NOT MEASURED DATA."""
import csv, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eescf_sim_v22 as S
import posthoc as PH

OUT = os.path.abspath(os.path.join(HERE, "..", "results"))
N, T, B, SEED, K = 10000, 3600, 1000, 20261209, 5
DEFN = ["dwell", "exact", "band", "oldgate_pm1", "oldgate_exact"]


def run(cfg, sc, theta, seeds, mode):
    r = S.run_batch(cfg, sc, theta, seeds, T, mode, 600, K)
    n_ep, cnt, ssum = PH.episode_metrics(r["P_hist"].astype(np.int64), r["fault_hist"].astype(np.int64), K,
                                         int(np.ceil(sc["L"])))
    return r, n_ep, cnt, ssum


def main():
    seeds = np.random.SeedSequence(SEED).generate_state(N, dtype=np.uint64)
    idx = S.boot_indices(N, B, np.random.default_rng(SEED + 1))
    theta = S.build_theta(2.0, 0.0)
    cfg = dict(fail_rate=0.05, d_low=0.0, d_high=0.02, r_base=0.0, r_fault=0.5, p0=2, auto_level=4)
    rows = []
    for mode in ("repeated", "single"):
        base = run(cfg, {"L": 0.0, "lam": 1.0}, theta, seeds, mode)
        for nm, L, lam, conv in (("Zero-delay baseline", 0.0, 1.0, "paper"),
                                 ("Earth-Moon", 1.3, 1.0, "paper"),
                                 ("Earth-Mars (paper lambda=0.01)", 720.0, 0.01, "paper"),
                                 ("Earth-Mars (unit-consistent lambda=1)", 720.0, 1.0, "unit")):
            r, n_ep, cnt, ssum = run(cfg, {"L": L, "lam": lam}, theta, seeds, mode)
            row = {"mode": mode, "scenario": nm, "L_s": L, "lambda": lam, "lambda_convention": conv,
                   "latency_factor": float(np.exp(-lam * L))}
            for key, arr in (("CSI_persistence", r["csi"]), ("CSI_safe_range", r["csi_safe_range"]),
                             ("CSI_regime_safe", r["csi_regime_safe"]), ("AV_within", r["av_within"]),
                             ("SF", r["sf"]), ("OSC_reversals", r["osc"]), ("SF_high_autonomy", r["high_switch"])):
                m, lo, hi = S.boot_mean(arr, idx)
                row[key] = round(m, 4); row[key + "_lo"] = round(lo, 4); row[key + "_hi"] = round(hi, 4)
            for d, dn in enumerate(DEFN):
                m, lo, hi = S.boot_pooled_ratio(ssum[d], cnt[d], base[3][d], base[2][d], idx, idx)
                row[f"ILI_{dn}"] = round(m, 4); row[f"ILI_{dn}_lo"] = round(lo, 4); row[f"ILI_{dn}_hi"] = round(hi, 4)
                row[f"rectime_{dn}"] = round(float(ssum[d].sum() / max(cnt[d].sum(), 1)), 3)
                row[f"censored_{dn}"] = round(float(1 - cnt[d].sum() / max(n_ep.sum(), 1)), 4)
            rows.append(row)
    with open(os.path.join(OUT, "candidate_metrics_v22.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r["mode"], r["scenario"], "CSI", r["CSI_persistence"], [r["CSI_persistence_lo"], r["CSI_persistence_hi"]],
              "safe", r["CSI_safe_range"], "regime", r["CSI_regime_safe"],
              "ILIdwell", r["ILI_dwell"], [r["ILI_dwell_lo"], r["ILI_dwell_hi"]],
              "ILIband", r["ILI_band"], "ILIexact", r["ILI_exact"], "ILIold", r["ILI_oldgate_pm1"],
              "AV", r["AV_within"], "SF", r["SF"], "OSC", r["OSC_reversals"], "SFhigh", r["SF_high_autonomy"])


if __name__ == "__main__":
    main()

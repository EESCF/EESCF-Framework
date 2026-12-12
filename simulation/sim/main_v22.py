#!/usr/bin/env python3
"""Driver for the EESCF v2.2 simulation: revised metrics, bootstrap CIs, latency sweep, figures,
hash-chain audit.  MODEL SIMULATION RESULTS ONLY - NOT MEASURED DATA."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eescf_sim_v22 as S          # noqa: E402
import posthoc as PH               # noqa: E402

DEF_NAMES = ["dwell", "exact", "band", "oldgate_pm1", "oldgate_exact"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n-mc", type=int, default=10000)
    p.add_argument("--steps", type=int, default=3600)
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--dwell-k", type=int, default=5)
    p.add_argument("--theta-stay", type=float, default=2.0)
    p.add_argument("--theta-bias", type=float, default=0.0)
    p.add_argument("--r-fault", type=float, default=0.5)
    p.add_argument("--fail-rate", type=float, default=0.05)
    p.add_argument("--p0", type=int, default=2)
    p.add_argument("--t-fail-single", type=int, default=600)
    p.add_argument("--sweep-mc", type=int, default=2000)
    p.add_argument("--sweep-points", type=int, default=22)
    p.add_argument("--audit-steps", type=int, default=2000)
    p.add_argument("--out", default=os.path.join(HERE, "..", "results"))
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


def scenario_metrics(r, sc, K):
    P = r["P_hist"].astype(np.int64)
    FH = r["fault_hist"].astype(np.int64)
    n_ep, cnt, ssum = PH.episode_metrics(P, FH, K, int(math.ceil(sc["L"])))
    return n_ep, cnt, ssum


def summarise(r, n_ep, cnt, ssum, base, idx, idx_b, B):
    row = {}
    for key, arr in (("CSI_persistence", r["csi"]), ("CSI_safe_range", r["csi_safe_range"]),
                     ("CSI_regime_safe", r["csi_regime_safe"]), ("SF", r["sf"]),
                     ("SF_up", r["sf_up"]), ("SF_down", r["sf_down"]), ("OSC_reversals", r["osc"]),
                     ("SF_high_autonomy", r["high_switch"]),
                     ("AV_within", r["av_within"])):
        m, lo, hi = S.boot_mean(arr, idx)
        row[key] = m; row[key + "_lo"] = lo; row[key + "_hi"] = hi
    row["AV_cross"] = r["av_cross"]
    row["regime_degraded"] = float(r["regime_degraded"].mean())
    row["regime_autonomous"] = float(r["regime_autonomous"].mean())
    row["mean_P"] = r["mean_P"]
    row["n_episodes"] = int(n_ep.sum())
    for d, nm in enumerate(DEF_NAMES):
        m, lo, hi = S.boot_pooled_ratio(ssum[d], cnt[d], base[2][d], base[1][d], idx, idx_b)
        row[f"ILI_{nm}"] = m; row[f"ILI_{nm}_lo"] = lo; row[f"ILI_{nm}_hi"] = hi
        row[f"rectime_{nm}"] = float(ssum[d].sum() / max(cnt[d].sum(), 1))
        row[f"censored_{nm}"] = float(1 - cnt[d].sum() / max(n_ep.sum(), 1))
    return row


def write_csv(path, rows):
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def main():
    args = parse_args()
    if args.quick:
        args.n_mc, args.bootstrap, args.sweep_mc, args.sweep_points, args.audit_steps = 500, 200, 300, 8, 500
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    K = args.dwell_k
    assert K >= 2
    theta = S.build_theta(args.theta_stay, args.theta_bias)
    cfg = dict(fail_rate=args.fail_rate, d_low=0.0, d_high=0.02, r_base=0.0, r_fault=args.r_fault,
               p0=args.p0, auto_level=4)
    base = {"name": "Zero-delay baseline", "L": 0.0, "lam": 1.0}
    moon = {"name": "Earth-Moon", "L": 1.3, "lam": 1.0}
    mars = {"name": "Earth-Mars", "L": 720.0, "lam": 0.01}
    scen = [base, moon, mars]

    seeds = np.random.SeedSequence(args.seed).generate_state(args.n_mc, dtype=np.uint64)
    boot_rng = np.random.default_rng(args.seed + 1)
    idx = S.boot_indices(args.n_mc, args.bootstrap, boot_rng)   # common bootstrap indices (CRN across scenarios)

    results = {"label": S.LABEL, "config": vars(args),
               "theta": np.where(np.isneginf(theta), None, theta).tolist(), "modes": {}}
    store = {}
    for mode in ("repeated", "single"):
        runs = {}
        for sc in scen:
            r = S.run_batch(cfg, sc, theta, seeds, args.steps, mode, args.t_fail_single, K)
            n_ep, cnt, ssum = scenario_metrics(r, sc, K)
            runs[sc["name"]] = (r, n_ep, cnt, ssum)
        store[mode] = runs
        b = runs[base["name"]]
        rows = []
        for sc in scen:
            r, n_ep, cnt, ssum = runs[sc["name"]]
            row = {"scenario": sc["name"], "L_s": sc["L"], "lambda": sc["lam"],
                   "latency_factor": float(np.exp(-sc["lam"] * sc["L"]))}
            row.update(summarise(r, n_ep, cnt, ssum, (b[1], b[2], b[3]), idx, idx, args.bootstrap))
            rows.append(row)
        results["modes"][mode] = rows
        write_csv(os.path.join(out, f"metrics_v22_{mode}.csv"), rows)

    # ---------------- checks ----------------
    checks = {}
    audit = {}
    for mode in ("repeated", "single"):
        for sc in (moon, mars):
            key = f"{sc['name']}|{mode}"
            same = True
            chain0 = None
            for kk in range(3):
                sd = int(seeds[kk])
                traj, chain = S.simulate_reference(cfg, sc, theta, sd, args.audit_steps, mode, args.t_fail_single, K)
                vb = S.run_batch(cfg, sc, theta, np.array([sd], dtype=np.uint64), args.audit_steps, mode,
                                 args.t_fail_single, K)
                same &= bool(np.array_equal(traj, vb["P_hist"][:, 0].astype(int)))
                if kk == 0:
                    chain0 = chain
            r = store[mode][sc["name"]][0]
            S.stage4_oversight(chain0, {"t": "batch_summary", "scenario": sc["name"], "mode": mode,
                                        "n_mc": int(args.n_mc), "steps": int(args.steps),
                                        "P_hist_sha256": r["P_hist_sha256"],
                                        "fault_hist_sha256": r["fault_hist_sha256"]})
            ok, _ = S.verify_chain(chain0)
            tam = copy.deepcopy(chain0)
            kmid = len(tam) // 2
            tam[kmid]["P_next"] = (int(tam[kmid]["P_next"]) + 1) % 6
            tok, tbad = S.verify_chain(tam)
            fn = f"audit_chain_{sc['name'].lower().replace('-', '_')}_{mode}.jsonl"
            with open(os.path.join(out, fn), "w", newline="\n", encoding="utf-8") as f:
                for e in chain0:
                    f.write(json.dumps(e, sort_keys=True) + "\n")
            audit[key] = {"file": fn, "entries": len(chain0), "valid": ok,
                          "tamper_detected": (not tok) and tbad == kmid, "final_hash": chain0[-1]["hash"]}
            checks[f"reference_equals_batch[{key}]"] = same
            checks[f"audit_chain_valid[{key}]"] = ok
            checks[f"audit_chain_detects_tamper[{key}]"] = (not tok) and tbad == kmid
    # episode detection vs in-kernel injection count
    for mode in store:
        for nm, (r, n_ep, cnt, ssum) in store[mode].items():
            checks[f"episode_detection_matches_injections[{nm}|{mode}]"] = bool(n_ep.sum() == r["n_inj"].sum())
            kin = r["sum_rec"][0].sum() / max(r["n_rec"][0].sum(), 1)
            post = ssum[0].sum() / max(cnt[0].sum(), 1)
            checks[f"dwell_posthoc_equals_kernel[{nm}|{mode}]"] = bool(abs(kin - post) < 1e-9)
    results["checks"] = checks
    results["audit"] = audit

    # ---------------- latency sweep ----------------
    sweep_seeds = np.random.SeedSequence(args.seed + 7).generate_state(args.sweep_mc, dtype=np.uint64)
    grid = np.unique(np.concatenate([
        np.array([0.0]), np.logspace(np.log10(0.1), np.log10(1440.0), args.sweep_points),
        np.array([1.3, 720.0])]))
    sweep_rows = []
    for conv in ("unit_normalised", "paper"):
        for mode in ("repeated", "single"):
            cache = {}
            for L in grid:
                if conv == "paper":
                    lam = 1.0 if L <= 10 else 0.01
                else:
                    lam = 1.0     # exp(-lambda * L / dt) with lambda = 1/s, dt = 1 s
                sc = {"name": f"L={L:g}", "L": float(L), "lam": lam}
                r = S.run_batch(cfg, sc, theta, sweep_seeds, args.steps, mode, args.t_fail_single, K)
                n_ep, cnt, ssum = scenario_metrics(r, sc, K)
                cache[L] = (r, n_ep, cnt, ssum)
            b = cache[0.0]
            for L in grid:
                r, n_ep, cnt, ssum = cache[L]
                lam = (1.0 if L <= 10 else 0.01) if conv == "paper" else 1.0
                row = {"lambda_convention": conv, "mode": mode, "L_s": float(L), "lambda": lam,
                       "latency_factor": float(np.exp(-lam * L)),
                       "CSI_persistence": float(r["csi"].mean()),
                       "CSI_safe_range": float(r["csi_safe_range"].mean()),
                       "CSI_regime_safe": float(r["csi_regime_safe"].mean()),
                       "SF": float(r["sf"].mean()),
                       "OSC_reversals": float(r["osc"].mean()),
                       "AV_within": float(r["av_within"].mean())}
                for d, nm in enumerate(DEF_NAMES):
                    row[f"ILI_{nm}"] = float((ssum[d].sum() / max(cnt[d].sum(), 1)) /
                                             (b[3][d].sum() / max(b[2][d].sum(), 1)))
                    row[f"censored_{nm}"] = float(1 - cnt[d].sum() / max(n_ep.sum(), 1))
                sweep_rows.append(row)
    results["latency_sweep"] = sweep_rows
    write_csv(os.path.join(out, "latency_sweep_v22.csv"), sweep_rows)

    results["runtime_s"] = round(time.time() - t0, 1)
    results["numpy_version"] = np.__version__
    results["python_version"] = platform.python_version()

    make_figures(out, results, moon, mars)
    with open(os.path.join(out, "results_v22.json"), "w", newline="\n", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=float)

    print(S.LABEL)
    for mode, rows in results["modes"].items():
        print(f"\n== {mode} ==")
        for r in rows:
            print(f"{r['scenario']:<20} CSI={r['CSI_persistence']:.4f} [{r['CSI_persistence_lo']:.4f},{r['CSI_persistence_hi']:.4f}]"
                  f"  CSIsafe={r['CSI_safe_range']:.4f}  CSIregime={r['CSI_regime_safe']:.4f}"
                  f"  ILI_dwell={r['ILI_dwell']:.3f} [{r['ILI_dwell_lo']:.3f},{r['ILI_dwell_hi']:.3f}]"
                  f"  ILI_exact={r['ILI_exact']:.3f}  ILI_band={r['ILI_band']:.3f}  ILI_old={r['ILI_oldgate_pm1']:.2f}"
                  f"  AV={r['AV_within']:.4f}  SF={r['SF']:.4f}  OSC={r['OSC_reversals']:.4f}")
    print("\nchecks:", json.dumps(checks, indent=0))
    print("runtime", results["runtime_s"])


def make_figures(out, results, moon, mars):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    sweep = results["latency_sweep"]
    styles = {"unit_normalised": dict(color="#1f4e79", marker="o", ls="-"),
              "paper": dict(color="#c55a11", marker="s", ls="--")}
    names = {"unit_normalised": r"unit-consistent $\lambda$ = 1 s$^{-1}$: $\exp(-L/1\,\mathrm{s})$ (primary)",
             "paper": r"paper's per-scenario $\lambda$ (1.0 for L $\leq$ 10 s, 0.01 for L > 10 s)"}

    # Fig A: revised metrics vs latency
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    panels = [("CSI_persistence", "CSI (revised): permission persistence\nfraction of steps with $P_{t+1}=P_t$"),
              ("ILI_dwell", "ILI (revised): dwell-recovery time ratio\n(no communication-delay gate), K=5"),
              ("AV_within", "AV: Var($P_t$) - dispersion of the permission level")]
    panels2 = [("SF", "SF: switching frequency\nfraction of steps with $P_{t+1}\\neq P_t$  (= 1 - CSI)"),
               ("ILI_band", "ILI candidate: band-dwell recovery ratio (K=5)"),
               ("ILI_oldgate_pm1", "ILI previous version: one-way-latency gate")]
    for r_i, mode in enumerate(("repeated", "single")):
        for c_i, (key, title) in enumerate(panels if r_i == 0 else panels2):
            ax = axes[r_i, c_i]
            for conv in ("unit_normalised", "paper"):
                rows = [r for r in sweep if r["lambda_convention"] == conv and r["mode"] == mode]
                xs = np.array([r["L_s"] for r in rows]); xp = np.where(xs == 0, 0.05, xs)
                ax.plot(xp, [r[key] for r in rows], ms=4, lw=1.3, label=names[conv], **styles[conv])
            for L, col in ((moon["L"], "#2e75b6"), (mars["L"], "#c00000")):
                ax.axvline(L, color=col, lw=0.8, ls=":")
            ax.set_xscale("log")
            ax.grid(alpha=0.3, which="both")
            ax.set_title(title, fontsize=10)
            if r_i == 1:
                ax.set_xlabel("one-way latency L (s, log; L=0 plotted at 0.05)")
        axes[r_i, 0].set_ylabel("repeated failures 0.05/step" if mode == "repeated" else "single failure injection")
    axes[0, 0].set_ylim(0, 1.0)
    axes[1, 0].set_ylim(0, 1.0)
    h, l = axes[0, 0].get_legend_handles_labels()
    h += [Line2D([], [], color="#2e75b6", lw=0.8, ls=":"), Line2D([], [], color="#c00000", lw=0.8, ls=":")]
    l += ["Earth-Moon L=1.3 s", "Earth-Mars L=720 s"]
    axes[0, 1].legend(h, l, fontsize=7, loc="upper left")
    fig.suptitle("EESCF v2.2 revised metrics vs communication latency - MODEL SIMULATION, NOT MEASURED", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figA_revised_metrics_vs_latency.png"), dpi=150)
    plt.close(fig)

    # Fig B: candidate comparison (unit-consistent lambda, repeated failures)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    rows = [r for r in sweep if r["lambda_convention"] == "unit_normalised" and r["mode"] == "repeated"]
    xs = np.array([r["L_s"] for r in rows]); xp = np.where(xs == 0, 0.05, xs)
    ax = axes[0]
    for key, lab, st in (("CSI_persistence", "CSI primary: persistence (unchanged)", "-o"),
                         ("CSI_safe_range", "candidate: safe-range occupancy $P\\leq P3$", "-s"),
                         ("CSI_regime_safe", "candidate: regime-Safe occupancy", "-^")):
        ax.plot(xp, [r[key] for r in rows], st, ms=4, lw=1.2, label=lab)
    ax.set_ylim(0, 1.0); ax.set_title("CSI candidates", fontsize=10)
    ax = axes[1]
    for key, lab, st in (("ILI_dwell", "ILI primary: dwell recovery (K=5)", "-o"),
                         ("ILI_band", "candidate: band-dwell recovery (K=5)", "-s"),
                         ("ILI_exact", "candidate: exact return to $P_{pre}$", "-^"),
                         ("ILI_oldgate_pm1", "previous version: latency gate", ":d")):
        ax.plot(xp, [r[key] for r in rows], st, ms=4, lw=1.2, label=lab)
    ax.set_yscale("log"); ax.set_title("ILI candidates (ratio to zero-delay baseline)", fontsize=10)
    ax = axes[2]
    for key, lab, st in (("AV_within", "AV: Var($P_t$), level dispersion", "-o"),
                         ("SF", "SF: switching frequency", "-s"),
                         ("OSC_reversals", "OSC: direction reversals per step", "-^")):
        ax.plot(xp, [r[key] for r in rows], st, ms=4, lw=1.2, label=lab)
    ax.set_title("AV and switching-based volatility", fontsize=10)
    for ax in axes:
        for L, col in ((moon["L"], "#2e75b6"), (mars["L"], "#c00000")):
            ax.axvline(L, color=col, lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.grid(alpha=0.3, which="both")
        ax.set_xlabel("one-way latency L (s, log; L=0 plotted at 0.05)")
        ax.legend(fontsize=7)
    fig.suptitle("Candidate metric definitions, unit-consistent $\\lambda$, repeated failures - MODEL SIMULATION, NOT MEASURED",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figB_candidate_metrics.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

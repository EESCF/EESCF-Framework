# EESCF simulation code

Monte Carlo simulation for the EESCF paper: *EESCF v2.6: A Stochastic Control Framework for Delay-Constrained Human-AI Shared Autonomy in Extreme Space Environments*.

**All numbers produced by this code are model simulation results, not measured data.** Testing in real extreme-environment scenarios raises ethical concerns and is not feasible.

## Versions

| Artifact | Version | Where |
|---|---|---|
| Paper | v2.6 | [10.5281/zenodo.25116836](https://doi.org/10.5281/zenodo.25116836) |
| Code | frozen at v2.4 | same record, `eescf-v2.4-simulation.zip` |
| Concept DOI | — | [10.5281/zenodo.20687117](https://doi.org/10.5281/zenodo.20687117) |

The code has not changed since v2.4; only the manuscript text moved on (v2.5 fixed a false reproducibility claim, v2.6 unified a subheading and switched to the author's real byline).

## Layout

```
sim/
  eescf_sim_v22.py      kernel: five-stage loop, SHA-256 audit chain, Numba batch + scalar reference
  posthoc.py            episode-based recovery metrics for all candidate definitions
  main_v22.py           driver: repeated/single failure modes, three scenarios, bootstrap, latency sweep
  sensitivity_v22.py    sensitivity to dwell K, theta_stay, theta_bias, R_fault
  extra_tables.py       candidate-metric table, including the unit-consistent Mars lambda
  smoke_jit_vs_pure.py  checks that the Numba path and pure Python agree
requirements.txt        numpy / matplotlib / numba (numba optional)
run_all.ps1             Windows runner; -Quick for a smoke test
```

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run_all.ps1            # full run, about 4 minutes with numba
.\run_all.ps1 -Quick     # smoke test, about 10 seconds
```

Portable equivalent (any OS):

```
cd sim
python main_v22.py --out ../results
python sensitivity_v22.py
python extra_tables.py
```

Defaults: N_MC = 10,000, T = 3,600, seed = 20261209, B = 1,000, K = 5, theta_stay = 2, R_fault = 0.5, fault injection 0.05/step.

Numba is optional: without it the code falls back to plain Python with identical results, only slower.

## Verified reproduction

On Windows 11, Python 3.13.4, NumPy 2.5.5, Numba 0.68.1, Matplotlib 3.11.2, the full run takes about 225 s and reproduces the published artifacts byte-for-byte:

- `metrics_v22_repeated.csv`, `metrics_v22_single.csv`, `latency_sweep_v22.csv`
- the four `audit_chain_*.jsonl` files
- `sensitivity_v22.csv`, `candidate_metrics_v22.csv`

The two figures come out pixel-identical; `results_v22.json` differs only in the output path, runtime, Python patch version and the last floating-point digit of the sweep grid.

Headline numbers (repeated failures): CSI 0.7018 / 0.4521 / 0.3752, ILI 1 / 3.46 / 6.28 for zero delay, Earth-Moon (L = 1.3 s) and Earth-Mars (L = 720 s).

## Notes

- The six modules under `sim/` are byte-identical to the ones in `eescf-v2.4-simulation.zip`. The only intentional difference is `run_all.ps1`: here it points at `sim/`, while the copy inside the archive points at `eescf-v2.2-simulation\sim` because of the archive's top-level directory.
- `explore*.py` and `eescf_sim_v21_base.py` from the Zenodo archive are drafts and the v2.1 baseline; they are not part of the analysis chain and are not included here.
- The generated CSVs, audit chains, figures and the compiled PDF live in the Zenodo record rather than in this repository, so the repository stays text-only.
- License: CC BY 4.0, matching the paper and the repository root.

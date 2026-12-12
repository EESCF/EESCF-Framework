#!/usr/bin/env python3
"""
EESCF v2.2 Monte Carlo simulation with REVISED stability metrics.

MODEL SIMULATION RESULTS ONLY - NOT MEASURED DATA.
真实场景测试涉及伦理问题，不可行；以下全部为模型仿真结果。

Transition kernel (unchanged from the expanded paper, Zenodo 21167592):
    f(P_{t+1}=P_j | P_t=P_i, L,R,D) = exp(theta_ij * w) / sum_k exp(theta_ik * w)
    w(L,R,D) = exp(-lambda * L) * (1 - R) * (1 - D)

Five-stage closed loop: Observation -> Assessment -> Policy Inference
                        -> Oversight (sha256 hash chain) -> Execution.

Revised metrics (v2.2):
  CSI  (primary)  permission persistence = fraction of steps with P_{t+1} = P_t
  CSI-B           safe-range occupancy   = fraction of steps with P_t <= P3
  CSI-C           regime-Safe occupancy  = fraction of steps with Z_t = Safe
  CSI-old         previous-version CSI   = fraction of steps with |P_{t+1}-P_t| <= 1
  ILI  (primary)  dwell recovery: time from failure injection until the permission has
                  been unchanged for K consecutive steps (K=5), divided by the same
                  quantity in the zero-delay baseline. NO communication-delay gate.
  ILI-B           exact-return recovery time ratio
  ILI-C           band-dwell recovery time ratio (unchanged AND within +-1 of P_pre)
  ILI-old         previous-version ILI with the one-way-latency gate
  AV              Var(P_t): dispersion of the permission LEVEL (within run, averaged)
  SF              switching frequency = fraction of steps with P_{t+1} != P_t (= 1 - CSI)
  SFd             directional switches per step: up, down, oscillation (reversals)
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import platform
import time

import numpy as np

try:
    from numba import njit
except Exception:  # pragma: no cover
    def njit(*a, **k):
        def deco(f):
            return f
        return deco

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_TEX = os.path.normpath(os.path.join(HERE, "..", "..", "21167592", "eescf-paper.tex"))
N_LEVELS = 6
GENESIS = "0" * 64
LABEL = "模型仿真结果，非实测；真实场景测试涉及伦理问题，不可行 (model simulation results, not measured data)"
N_REC_DEFS = 5   # 0 dwell, 1 exact-return, 2 band-dwell, 3 old-gate(+-1), 4 old-gate(exact)


# --------------------------------------------------------------------------- #
# Hash-chain audit trail (stage 4: Oversight)
# --------------------------------------------------------------------------- #
def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def chain_hash(prev_hash: str, payload: dict) -> str:
    return hashlib.sha256(prev_hash.encode() + canonical(payload)).hexdigest()


def verify_chain(entries):
    prev = GENESIS
    for i, e in enumerate(entries):
        payload = {k: v for k, v in e.items() if k not in ("prev_hash", "hash")}
        if e.get("prev_hash") != prev or e.get("hash") != chain_hash(prev, payload):
            return False, i
        prev = e["hash"]
    return True, None


def stage4_oversight(chain, payload):
    prev = chain[-1]["hash"] if chain else GENESIS
    entry = dict(payload)
    entry["prev_hash"] = prev
    entry["hash"] = chain_hash(prev, payload)
    chain.append(entry)
    return entry


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_theta(stay: float, bias: float = 0.0) -> np.ndarray:
    """ASSUMPTION A1: theta_ii = stay (default 2), neighbour moves = -+bias (default 0),
    |i-j|>1 forbidden (-inf; the paper's +-1 adjacency constraint)."""
    th = np.full((N_LEVELS, N_LEVELS), -np.inf)
    for i in range(N_LEVELS):
        th[i, i] = stay
        if i + 1 < N_LEVELS:
            th[i, i + 1] = bias
        if i - 1 >= 0:
            th[i, i - 1] = -bias
    return th


def transition_probs(theta, w):
    w = np.asarray(w, dtype=float)
    allowed = ~np.isneginf(theta)
    with np.errstate(invalid="ignore"):
        logits = np.where(allowed[None, :, :], theta[None, :, :] * w.reshape(-1, 1, 1), -np.inf)
    m = np.max(logits, axis=2, keepdims=True)
    e = np.exp(logits - m)
    p = e / e.sum(axis=2, keepdims=True)
    return p.reshape(w.shape + (N_LEVELS, N_LEVELS))


def predraw(seed, n_steps):
    r = np.random.default_rng(seed)
    return r.random(n_steps), r.random(n_steps), r.random(n_steps)


@njit(cache=True)
def _kernel(theta, allowed, lat, L_gate, U_fail, U_drift, U_trans, single, t_fail,
            fail_rate, d_low, d_high, r_base, r_fault, p0, auto_level, K, n_steps):
    """Five-stage loop for n runs. Fault clearance (state of the fault flag) follows the
    PRIMARY recovery definition (dwell-K, no latency gate)."""
    n = lat.shape[0]
    P = np.full(n, p0, dtype=np.int64)
    fault = np.zeros(n, dtype=np.bool_)
    t_f = np.full(n, -1, dtype=np.int64)
    P_pre = np.full(n, -1, dtype=np.int64)
    streak = np.zeros(n, dtype=np.int64)
    streak_band = np.zeros(n, dtype=np.int64)
    done = np.zeros((N_REC_DEFS, n), dtype=np.bool_)
    rec_t = np.full((N_REC_DEFS, n), -1.0)
    n_inj = np.zeros(n, dtype=np.int64)
    n_rec = np.zeros((N_REC_DEFS, n), dtype=np.int64)
    sum_rec = np.zeros((N_REC_DEFS, n))
    last_dir = np.zeros(n, dtype=np.int64)

    stay_cnt = np.zeros(n)
    up_cnt = np.zeros(n)
    down_cnt = np.zeros(n)
    osc_cnt = np.zeros(n)
    safe_range_cnt = np.zeros(n)
    regime_safe_cnt = np.zeros(n)
    regime_degr_cnt = np.zeros(n)
    regime_auto_cnt = np.zeros(n)
    high_cnt = np.zeros(n)
    high_switch_cnt = np.zeros(n)
    sumP = np.zeros(n)
    sumP2 = np.zeros(n)
    cross_sum = np.zeros(n_steps + 1)
    cross_sum2 = np.zeros(n_steps + 1)
    P_hist = np.empty((n_steps + 1, n), dtype=np.int8)
    fault_hist = np.empty((n_steps + 1, n), dtype=np.bool_)
    for k in range(n):
        P_hist[0, k] = P[k]
        fault_hist[0, k] = False
    lg = np.empty(6)

    for t in range(n_steps):
        for k in range(n):
            # exogenous failure
            if single:
                fail_ev = (t == t_fail)
            else:
                fail_ev = U_fail[t, k] < fail_rate
            new_fault = fail_ev and (not fault[k])
            if new_fault:
                t_f[k] = t
                P_pre[k] = P[k]
                n_inj[k] += 1
                fault[k] = True
                streak[k] = 0
                streak_band[k] = 0
                for dfn in range(N_REC_DEFS):
                    done[dfn, k] = False
                    rec_t[dfn, k] = -1.0
            # stage 2 assessment
            if fault[k]:
                R = r_fault
            else:
                R = r_base
            D = d_low + (d_high - d_low) * U_drift[t, k]
            w = lat[k] * (1 - R) * (1 - D)
            # stage 3 policy inference
            i = P[k]
            mx = -1e300
            for j in range(6):
                if allowed[i, j]:
                    lg[j] = theta[i, j] * w
                    if lg[j] > mx:
                        mx = lg[j]
                else:
                    lg[j] = -np.inf
            tot = 0.0
            for j in range(6):
                if allowed[i, j]:
                    lg[j] = np.exp(lg[j] - mx)
                    tot += lg[j]
                else:
                    lg[j] = 0.0
            c = 0.0
            pn = 5
            for j in range(6):
                c += lg[j] / tot
                if U_trans[t, k] <= c:
                    pn = j
                    break
            # switching statistics
            step = pn - i
            if step == 0:
                stay_cnt[k] += 1
            elif step > 0:
                up_cnt[k] += 1
            else:
                down_cnt[k] += 1
            if step != 0:
                dirn = 1 if step > 0 else -1
                if last_dir[k] != 0 and dirn != last_dir[k]:
                    osc_cnt[k] += 1
                last_dir[k] = dirn
            if i >= auto_level:
                high_cnt[k] += 1
                if step != 0:
                    high_switch_cnt[k] += 1

            # recovery candidates (only while an episode is open)
            if fault[k]:
                g = t - t_f[k]            # decisions since injection, 0-based
                elapsed = g + 1           # decision cycles elapsed, including this one
                stayed = (pn == i)
                if stayed:
                    streak[k] += 1
                else:
                    streak[k] = 0
                in_band = abs(pn - P_pre[k]) <= 1
                if stayed and in_band:
                    streak_band[k] += 1
                else:
                    streak_band[k] = 0
                # 0 dwell-K
                if (not done[0, k]) and streak[k] >= K:
                    done[0, k] = True
                    rec_t[0, k] = elapsed
                # 1 exact return
                if (not done[1, k]) and pn == P_pre[k]:
                    done[1, k] = True
                    rec_t[1, k] = elapsed
                # 2 band-dwell
                if (not done[2, k]) and streak_band[k] >= K:
                    done[2, k] = True
                    rec_t[2, k] = elapsed
                # 3 old gate + within +-1 of P_pre
                if (not done[3, k]) and g >= L_gate[k] and in_band:
                    done[3, k] = True
                    rec_t[3, k] = elapsed
                # 4 old gate + exact
                if (not done[4, k]) and g >= L_gate[k] and pn == P_pre[k]:
                    done[4, k] = True
                    rec_t[4, k] = elapsed
                # fault flag cleared by the PRIMARY definition (0)
                if done[0, k]:
                    fault[k] = False
                    for dfn in range(N_REC_DEFS):
                        if done[dfn, k]:
                            n_rec[dfn, k] += 1
                            sum_rec[dfn, k] += rec_t[dfn, k]
            # regime after execution (assumption A6)
            if pn <= 3 and (not fault[k]):
                regime_safe_cnt[k] += 1
            elif fault[k]:
                regime_degr_cnt[k] += 1
            else:
                regime_auto_cnt[k] += 1
            if pn <= 3:
                safe_range_cnt[k] += 1
            P[k] = pn
            sumP[k] += pn
            sumP2[k] += pn * pn
            cross_sum[t + 1] += pn
            cross_sum2[t + 1] += pn * pn
            P_hist[t + 1, k] = pn
            fault_hist[t + 1, k] = fault[k]
    # episodes still open at the end: count recovered candidates for them
    for k in range(n):
        if fault[k]:
            for dfn in range(N_REC_DEFS):
                if done[dfn, k]:
                    n_rec[dfn, k] += 1
                    sum_rec[dfn, k] += rec_t[dfn, k]
    return (P_hist, fault_hist, n_inj, n_rec, sum_rec, stay_cnt, up_cnt, down_cnt, osc_cnt,
            safe_range_cnt, regime_safe_cnt, regime_degr_cnt, regime_auto_cnt,
            high_cnt, high_switch_cnt, sumP, sumP2, cross_sum, cross_sum2)


# --------------------------------------------------------------------------- #
# Scalar reference implementation of the five-stage loop (audit chain)
# --------------------------------------------------------------------------- #
def simulate_reference(cfg, scenario, theta, seed, n_steps, fail_mode, t_fail, K):
    u_fail, u_drift, u_trans = predraw(seed, n_steps)
    L, lam = scenario["L"], scenario["lam"]
    lat = float(np.exp(-lam * L))
    L_gate = math.ceil(L)
    P = cfg["p0"]
    fault = False
    t_f = -1
    P_pre = -1
    streak = 0
    chain = []
    traj = [P]
    Z = "Safe"
    for t in range(n_steps):
        fail_ev = (t == t_fail) if fail_mode == "single" else (u_fail[t] < cfg["fail_rate"])
        if fail_ev and not fault:
            fault = True
            t_f = t
            P_pre = P
            streak = 0
        obs = {"S_t": "fault" if fault else "nominal", "A_t": int(P),
               "E_t": {"L": L, "failure_event": bool(fail_ev)}, "Z_t": Z}
        R = cfg["r_fault"] if fault else cfg["r_base"]
        D = cfg["d_low"] + (cfg["d_high"] - cfg["d_low"]) * float(u_drift[t])
        w = lat * (1 - R) * (1 - D)
        probs = transition_probs(theta, np.array([w]))[0][P]
        cdf = np.cumsum(probs)
        pn = int(min((float(u_trans[t]) > cdf).sum(), N_LEVELS - 1))
        recovered_now = False
        if fault:
            streak = streak + 1 if pn == P else 0
            if streak >= K:
                recovered_now = True
        fault_after = fault and not recovered_now
        if pn <= 3 and not fault_after:
            Z_next = "Safe"
        elif fault_after:
            Z_next = "Degraded"
        else:
            Z_next = "Autonomous"
        stage4_oversight(chain, {
            "t": t,
            "observation": obs,
            "assessment": {"R_t": round(R, 12), "D_t": round(D, 12)},
            "latency_factor": round(lat, 12),
            "w": round(w, 12),
            "P_t": int(P),
            "transition_probs_from_P_t": [round(float(x), 12) for x in probs],
            "P_next": int(pn),
            "dwell_streak": int(streak),
            "recovered_now": bool(recovered_now),
            "Z_next": Z_next,
        })
        P = pn
        Z = Z_next
        fault = fault_after
        traj.append(P)
    return np.array(traj), chain


# --------------------------------------------------------------------------- #
# Batch wrapper
# --------------------------------------------------------------------------- #
def run_batch(cfg, scenario, theta, seeds, n_steps, fail_mode, t_fail, K):
    n = len(seeds)
    if scenario.get("L_low") is None:
        L_run = np.full(n, float(scenario["L"]))
    else:
        L_run = np.random.default_rng(seeds[0] ^ 0x5EED).uniform(scenario["L_low"], scenario["L_high"], size=n)
    U_fail = np.empty((n_steps, n))
    U_drift = np.empty((n_steps, n))
    U_trans = np.empty((n_steps, n))
    for k, sd in enumerate(seeds):
        U_fail[:, k], U_drift[:, k], U_trans[:, k] = predraw(sd, n_steps)
    lat = np.exp(-scenario["lam"] * L_run)
    L_gate = np.ceil(L_run).astype(np.int64)
    allowed = ~np.isneginf(theta)
    res = _kernel(np.where(allowed, theta, 0.0), allowed, np.ascontiguousarray(lat), L_gate,
                  U_fail, U_drift, U_trans, fail_mode == "single", int(t_fail),
                  cfg["fail_rate"], cfg["d_low"], cfg["d_high"], cfg["r_base"], cfg["r_fault"],
                  cfg["p0"], cfg["auto_level"], int(K), n_steps)
    (P_hist, fault_hist, n_inj, n_rec, sum_rec, stay_cnt, up_cnt, down_cnt, osc_cnt,
     safe_range_cnt, regime_safe_cnt, regime_degr_cnt, regime_auto_cnt,
     high_cnt, high_switch_cnt, sumP, sumP2, cross_sum, cross_sum2) = res
    T = n_steps
    m = sumP / T
    av_within = sumP2 / T - m ** 2
    mc = cross_sum[1:] / n
    av_cross = float((cross_sum2[1:] / n - mc ** 2).mean())
    out = {
        "csi": stay_cnt / T,                       # primary CSI: persistence
        "csi_safe_range": safe_range_cnt / T,      # P <= P3
        "csi_regime_safe": regime_safe_cnt / T,    # Z = Safe
        "regime_degraded": regime_degr_cnt / T,
        "regime_autonomous": regime_auto_cnt / T,
        "sf": (up_cnt + down_cnt) / T,
        "sf_up": up_cnt / T,
        "sf_down": down_cnt / T,
        "osc": osc_cnt / T,
        "high_switch": high_switch_cnt / np.maximum(high_cnt, 1),
        "av_within": av_within,
        "av_cross": av_cross,
        "n_inj": n_inj,
        "n_rec": n_rec,
        "sum_rec": sum_rec,
        "P_hist": P_hist,
        "fault_hist": fault_hist,
        "mean_P": float(sumP.sum() / (n * T)),
    }
    h = hashlib.sha256(f"{P_hist.dtype}{P_hist.shape}".encode())
    h.update(np.ascontiguousarray(P_hist).tobytes())
    out["P_hist_sha256"] = h.hexdigest()
    h = hashlib.sha256(f"{fault_hist.dtype}{fault_hist.shape}".encode())
    h.update(np.ascontiguousarray(fault_hist).tobytes())
    out["fault_hist_sha256"] = h.hexdigest()
    return out


# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #
def boot_indices(n, B, rng):
    return rng.integers(0, n, size=(B, n))


def ci_from(stats):
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def boot_mean(x, idx):
    x = np.asarray(x, float)
    return float(x.mean()), *ci_from(x[idx].mean(axis=1))


def boot_pooled_ratio(num_s, den_s, num_b, den_b, idx_s, idx_b):
    rs = num_s[idx_s].sum(1) / np.maximum(den_s[idx_s].sum(1), 1)
    rb = num_b[idx_b].sum(1) / np.maximum(den_b[idx_b].sum(1), 1)
    point = (num_s.sum() / max(den_s.sum(), 1)) / (num_b.sum() / max(den_b.sum(), 1))
    return float(point), *ci_from(rs / rb)


def boot_ratio_of_means(x_s, x_b, idx_s, idx_b):
    point = x_s.mean() / x_b.mean()
    return float(point), *ci_from(x_s[idx_s].mean(1) / x_b[idx_b].mean(1))

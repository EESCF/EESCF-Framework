"""Post-hoc episode metrics computed from stored trajectories (used by eescf_sim_v22.py)."""
import numpy as np

try:  # numba is optional: without it the module falls back to plain Python
    from numba import njit
except Exception:  # pragma: no cover
    def njit(*a, **k):
        def deco(f):
            return f
        return deco


@njit(cache=True)
def episode_metrics(P, FH, K, L_gate):
    """Per-run sums/counts of recovery times for candidate definitions.

    FH[s] = fault flag at the START of decision s (s = 0..T).
    An episode starts at decision t if FH[t] == 0 and FH[t+1] == 1. With K >= 2 the
    primary dwell cannot finish inside the injection cycle, so this identifies every
    injection (verified against the in-kernel injection count).

    Definitions (decision cycles from injection, inclusive):
      0 dwell-K      : permission unchanged for K consecutive decisions
      1 exact-return : permission equals the pre-injection level P_pre
      2 band-dwell-K : unchanged for K consecutive decisions AND within +-1 of P_pre
      3 old-gate+-1  : previous version: elapsed >= ceil(L) and within +-1 of P_pre
      4 old-gate-exact: elapsed >= ceil(L) and equal to P_pre
    Episodes that never satisfy a definition before the horizon are censored for it.
    """
    T1, n = P.shape
    T = T1 - 1
    n_ep = np.zeros(n, dtype=np.int64)
    cnt = np.zeros((5, n))
    ssum = np.zeros((5, n))
    for k in range(n):
        for t in range(T):
            if FH[t, k] == 0 and FH[t + 1, k] == 1:
                n_ep[k] += 1
                pre = P[t, k]
                streak = 0
                bstreak = 0
                fd = -1
                fe = -1
                fb = -1
                g3 = -1
                g4 = -1
                for s in range(t, T):
                    i = P[s, k]
                    pn = P[s + 1, k]
                    el = s - t + 1
                    g = s - t
                    stayed = pn == i
                    streak = streak + 1 if stayed else 0
                    inb = abs(pn - pre) <= 1
                    bstreak = bstreak + 1 if (stayed and inb) else 0
                    if fd < 0 and streak >= K:
                        fd = el
                    if fe < 0 and pn == pre:
                        fe = el
                    if fb < 0 and bstreak >= K:
                        fb = el
                    if g3 < 0 and g >= L_gate and inb:
                        g3 = el
                    if g4 < 0 and g >= L_gate and pn == pre:
                        g4 = el
                vals = (fd, fe, fb, g3, g4)
                for d in range(5):
                    if vals[d] >= 0:
                        cnt[d, k] += 1
                        ssum[d, k] += vals[d]
    return n_ep, cnt, ssum

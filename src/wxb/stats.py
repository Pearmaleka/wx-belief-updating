"""Belief-movement statistics for ensemble forecast streams, with finite-ensemble corrections.

Notation. For one valid time and one grid point, lead index j = 0 is the newest
forecast (1 day ahead) and j = J-1 the oldest (J days ahead). Each ensemble is split
into two independent halves A and B. Every statistic below is a product of
quantities from different halves (or an unbiased U-statistic), so its expectation
equals the same statistic for the infinite ensemble.

Binary event with half frequencies a_j, b_j and outcome o in {0, 1}:
  step j (older j+1 -> newer j):  dA_j = a_j - a_{j+1},  dB_j = b_j - b_{j+1}
  movement      M_j = dA_j * dB_j                       -> E (p_j - p_{j+1})^2
  uncertainty   U_j = [a_j (1 - b_j) + b_j (1 - a_j)] / 2  -> E p_j (1 - p_j)
  reduction     R_j = U_{j+1} - U_j
  excess        X_j = M_j - R_j                         -> 0 for a martingale
  final step    Xf  = [(o - a_0)(1 - 2 b_0) + (o - b_0)(1 - 2 a_0)] / 2, relative to U_0
  revision-error C_j = [(o - b_j) dA_j + (o - a_j) dB_j] / 2   (CG numerator)
  revision autocov Q_j = [dA_j dB_{j+1} + dB_j dA_{j+1}] / 2
  Brier (infinite ensemble) BS_j = (o - a_j)(o - b_j)
  correction p* = p_j + lam * (p_j - p_{j+1}) has BS*(lam) = BS - 2 lam C + lam^2 M.

Continuous (standardized anomaly y; half means mA, mB; half population variances s2A, s2B):
  v_j = [s2A + s2B + (mA - mB)^2] / 2  -> predictive variance (unbiased)
  movement Mc_j = (mA_j - mA_{j+1})(mB_j - mB_{j+1});  Rc_j = v_{j+1} - v_j;  Xc = Mc - Rc
  final    Xcf = (y - mA_0)(y - mB_0) - v_0, relative to v_0   (spread-skill identity)
  and the analogues Cc, Qc, MSE.
"""

from __future__ import annotations

import numpy as np


def to_streams(a: np.ndarray, n_lead: int, per_day: int = 2) -> np.ndarray:
    """Init-major (n_init, n_lead, ...) -> valid-major (n_valid, n_lead, ...).

    Inits are `per_day` per day (2 = 00z and 12z). Lead index j is (j+1) days, i.e.
    per_day * (j+1) init steps. Only valid times with all leads present are kept.
    """
    n_init = a.shape[0]
    vs = np.arange(per_day * n_lead, n_init + per_day)
    out = np.empty((len(vs), n_lead) + a.shape[2:], dtype=a.dtype)
    for j in range(n_lead):
        out[:, j] = a[vs - per_day * (j + 1), j]
    return out


def _wsum(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Area-weighted sum over the trailing grid axis -> (n_valid, n_lead_terms)."""
    return x @ w


def binary_terms(a, b, o, w):
    """a, b: (n_valid, J, G) half frequencies; o: (n_valid, G) outcomes; w: (G,) weights.

    Returns dict of per-valid-time weighted sums, each (n_valid, J or J-1 or J-2 or 1).
    """
    dA = a[:, :-1] - a[:, 1:]
    dB = b[:, :-1] - b[:, 1:]
    U = 0.5 * (a * (1 - b) + b * (1 - a))
    M = dA * dB
    R = U[:, 1:] - U[:, :-1]
    oa = o[:, None, :] - a
    ob = o[:, None, :] - b
    t = dict(
        M=_wsum(M, w),
        R=_wsum(R, w),
        X=_wsum(M - R, w),
        Xf=_wsum(0.5 * (oa[:, 0] * (1 - 2 * b[:, 0]) + ob[:, 0] * (1 - 2 * a[:, 0])), w)[:, None],
        Uf=_wsum(U[:, 0], w)[:, None],
        C=_wsum(0.5 * (ob[:, :-1] * dA + oa[:, :-1] * dB), w),
        Q=_wsum(0.5 * (dA[:, :-1] * dB[:, 1:] + dB[:, :-1] * dA[:, 1:]), w),
        D=_wsum(0.5 * (dA + dB), w),
        BS=_wsum(oa * ob, w),
        N=np.full((a.shape[0], 1), w.sum()),
    )
    return t


def continuous_terms(mA, mB, s2A, s2B, y, w):
    v = 0.5 * (s2A + s2B + (mA - mB) ** 2)
    dA = mA[:, :-1] - mA[:, 1:]
    dB = mB[:, :-1] - mB[:, 1:]
    M = dA * dB
    R = v[:, 1:] - v[:, :-1]
    ya = y[:, None, :] - mA
    yb = y[:, None, :] - mB
    return dict(
        M=_wsum(M, w),
        R=_wsum(R, w),
        X=_wsum(M - R, w),
        Xf=_wsum(ya[:, 0] * yb[:, 0] - v[:, 0], w)[:, None],
        Uf=_wsum(v[:, 0], w)[:, None],
        C=_wsum(0.5 * (yb[:, :-1] * dA + ya[:, :-1] * dB), w),
        Q=_wsum(0.5 * (dA[:, :-1] * dB[:, 1:] + dB[:, :-1] * dA[:, 1:]), w),
        D=_wsum(0.5 * (dA + dB), w),
        BS=_wsum(ya * yb, w),
        V=_wsum(v, w),
        N=np.full((mA.shape[0], 1), w.sum()),
    )


def center(x: np.ndarray, axis: int = 0) -> np.ndarray:
    return x - x.mean(axis=axis, keepdims=True)


def summarize(t: dict, idx=None) -> dict:
    """Ratio statistics from per-valid-time sums, optionally on a resampled index."""
    s = {k: (v if idx is None else v[idx]).sum(0) for k, v in t.items()}
    out = dict(
        nem_lead=s["X"] / s["R"],
        nem_int=s["X"].sum() / s["R"].sum(),
        nem_final=float(s["Xf"][0] / s["Uf"][0]),
        beta=s["C"] / s["M"],
        rho=s["Q"] / np.sqrt(s["M"][:-1] * s["M"][1:]),
        drift=s["D"] / s["N"][0],
        move_share=s["M"] / s["R"],
    )
    return out


def blocks_from_valid(valid_times: np.ndarray, days: int = 14) -> np.ndarray:
    """Block id per valid time: consecutive `days`-day blocks of valid dates."""
    d = (valid_times - valid_times[0]).astype("timedelta64[h]").astype(int) // 24
    return d // days


def bootstrap(terms_by_sys: dict, blocks: np.ndarray, B: int = 1000, seed: int = 0, fn=summarize):
    """Paired block bootstrap: the same resampled blocks for every system.

    Returns {system: list of fn(...) dicts}.
    """
    rng = np.random.default_rng(seed)
    ub = np.unique(blocks)
    members = [np.where(blocks == k)[0] for k in ub]
    res = {s: [] for s in terms_by_sys}
    for _ in range(B):
        pick = rng.integers(0, len(ub), len(ub))
        idx = np.concatenate([members[k] for k in pick])
        for s, t in terms_by_sys.items():
            res[s].append(fn(t, idx))
    return res


def correction_gain(t: dict, train: np.ndarray, test: np.ndarray, leads=range(0, 7)) -> dict:
    """Fit lam_j = sum C / sum M on train valid times; Brier change on test.

    Returns lam per lead and relative reduction of the (infinite-ensemble) Brier score
    over `leads`, pooled as a ratio of sums.
    """
    leads = list(leads)
    C = t["C"][train].sum(0)
    M = t["M"][train].sum(0)
    lam = C / M
    bs = t["BS"][test][:, leads].sum(0)
    Ct = t["C"][test][:, leads].sum(0)
    Mt = t["M"][test][:, leads].sum(0)
    bs_star = bs - 2 * lam[leads] * Ct + lam[leads] ** 2 * Mt
    return dict(lam=lam, gain=1 - bs_star.sum() / bs.sum(), gain_lead=1 - bs_star / bs)

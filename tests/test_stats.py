"""Synthetic checks: rational ensembles give zero excess movement after the split-half
correction; a naive full-ensemble estimate is biased; over-reaction is detected."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wxb import stats  # noqa: E402

J, K, N, THR = 15, 50, 4000, 1.0


def simulate(kappa=0.0, spread=1.0, seed=0, G=8):
    """N valid times x G independent points; J beliefs per stream.

    Truth Y ~ N(0,1); signal t (t = 1..J) is Y + noise. Lead j uses t = J - j signals.
    kappa > 0 makes the forecaster overshoot its latest revision; spread scales the
    ensemble spread (spread < 1 is overconfident).
    """
    rng = np.random.default_rng(seed)
    tau2 = 4.0
    Y = rng.standard_normal((N, G))
    sig = Y[..., None] + np.sqrt(tau2) * rng.standard_normal((N, G, J))
    t = np.arange(1, J + 1)
    prec = 1 + t / tau2
    mu = np.cumsum(sig, -1) / tau2 / prec
    var = 1 / prec
    mu_prev = np.concatenate([np.zeros((N, G, 1)), mu[..., :-1]], -1)
    mu_f = mu + kappa * (mu - mu_prev)
    sd = np.sqrt(var) * spread
    # members: (N, G, J, K)
    z = mu_f[..., None] + sd[None, None, :, None] * rng.standard_normal((N, G, J, K))
    # reorder to lead index j (0 newest = J signals)
    z = z[:, :, ::-1]
    za, zb = z[..., : K // 2], z[..., K // 2:]
    tr = lambda x: np.moveaxis(x, 1, -1)  # (N, J, G)  # noqa: E731
    a, b = tr((za > THR).mean(-1)), tr((zb > THR).mean(-1))
    full = tr((z > THR).mean(-1))
    mA, mB = tr(za.mean(-1)), tr(zb.mean(-1))
    s2A, s2B = tr(za.var(-1)), tr(zb.var(-1))
    o = (Y > THR).astype(float)
    return dict(a=a, b=b, full=full, mA=mA, mB=mB, s2A=s2A, s2B=s2B, o=o, y=Y)


def test_rational_zero_excess_movement():
    s = simulate()
    w = np.ones(s["o"].shape[1])
    t = stats.binary_terms(s["a"], s["b"], s["o"], w)
    r = stats.summarize(t)
    assert abs(r["nem_int"]) < 0.03, r["nem_int"]
    assert abs(r["nem_final"]) < 0.05, r["nem_final"]
    pooled_beta = t["C"].sum() / t["M"].sum()
    assert abs(pooled_beta) < 0.05, pooled_beta
    assert np.all(np.abs(r["beta"]) < 0.3)
    c = stats.summarize(stats.continuous_terms(s["mA"], s["mB"], s["s2A"], s["s2B"], s["y"], w))
    assert abs(c["nem_int"]) < 0.03, c["nem_int"]
    assert abs(c["nem_final"]) < 0.05, c["nem_final"]


def test_naive_estimate_is_biased():
    s = simulate()
    w = np.ones(s["o"].shape[1])
    p = s["full"]
    d = p[:, :-1] - p[:, 1:]
    u = p * (1 - p)
    naive = ((d**2) @ w).sum() / ((u[:, 1:] - u[:, :-1]) @ w).sum() - 1
    assert naive > 0.05, naive  # sampling noise looks like excess movement


def test_over_reaction_detected():
    s = simulate(kappa=0.5)
    w = np.ones(s["o"].shape[1])
    r = stats.summarize(stats.binary_terms(s["a"], s["b"], s["o"], w))
    assert r["nem_int"] > 0.1, r["nem_int"]
    assert np.all(r["beta"][:5] < 0)
    c = stats.summarize(stats.continuous_terms(s["mA"], s["mB"], s["s2A"], s["s2B"], s["y"], w))
    assert c["nem_int"] > 0.1


def test_correction_recovers_brier():
    s = simulate(kappa=0.5, seed=1)
    w = np.ones(s["o"].shape[1])
    t = stats.binary_terms(s["a"], s["b"], s["o"], w)
    half = s["o"].shape[0] // 2
    g = stats.correction_gain(t, np.arange(half), np.arange(half, 2 * half))
    assert g["gain"] > 0
    assert np.all(g["lam"][:5] < 0)


def test_to_streams_alignment():
    n_init, n_lead = 40, 3
    a = np.zeros((n_init, n_lead, 1))
    for i in range(n_init):
        for j in range(n_lead):
            a[i, j, 0] = i + 2 * (j + 1)  # valid index
    s = stats.to_streams(a, n_lead)
    assert s.shape[0] == n_init + 2 - 2 * n_lead
    assert np.all(s[:, :, 0] == s[:, :1, 0])  # every lead points at the same valid time


def test_decomposition_is_exact_and_separates_the_parts():
    """1 + NEM = F_cal / (1 + 2 beta_bar) holds exactly; spread error loads on F_cal, overshooting on beta_bar."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    from decompose import parts

    w = np.ones(8)
    res = {}
    for name, kw in dict(rational={}, spread=dict(spread=0.8), overshoot=dict(kappa=0.5)).items():
        s = simulate(seed=3, **kw)
        tb = stats.binary_terms(s["a"], s["b"], s["o"], w)
        tc = stats.continuous_terms(s["mA"], s["mB"], s["s2A"], s["s2B"], s["y"], w)
        for kind, t in (("binary", tb), ("cont", tc)):
            p = parts(t)
            assert abs(p["identity_gap"]) < 1e-9
            assert abs((1 + p["nem"]) - p["f_cal"] * p["f_upd"]) < 1e-9
            res[name, kind] = p
    assert abs(res["rational", "cont"]["f_cal"] - 1) < 0.05 and abs(res["rational", "cont"]["beta_bar"]) < 0.02
    assert res["spread", "cont"]["f_cal"] > 1.4 and abs(res["spread", "cont"]["beta_bar"]) < 0.02
    assert res["overshoot", "cont"]["beta_bar"] < -0.1

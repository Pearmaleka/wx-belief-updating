"""Belief-updating statistics for the TSFM rolling-origin pilot (tsfm/PLAN.md)."""

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
FC = Path("/home/claude/monoculture/results/forecasts")
HALF = os.environ.get("TSFM_HALF", "even")  # "odd" = replication sample, "both" = pooled (tsfm/PLAN.md addendum)
SETS = {"even": [("tsfm_items.pkl", "ar-")], "odd": [("tsfm_items_odd.pkl", "ar2-")]}
SETS["both"] = SETS["even"] + SETS["odd"]
LEVELS = np.arange(1, 10) / 10
ZL = norm.ppf(LEVELS)
S = 8


def cdf_from_quantiles(q, c):
    """P(Y <= c) from 9 quantiles: linear in probit space between quantiles, linear probit tails."""
    # Tied quantiles are a point mass: the CDF jumps from the first to the last tied level and is
    # right-continuous, so P(Y <= v) at an atom v is the last tied level (notes/deviations.md, entry 4).
    # Without ties this is the plain probit interpolation used before.
    q = np.sort(q)
    if q[-1] - q[0] <= 0:
        return 1.0 if c >= q[0] else 0.0
    v, first = np.unique(q, return_index=True)
    last = np.r_[first[1:] - 1, len(q) - 1]
    zf, zl = ZL[first], ZL[last]
    if c < v[0]:
        return float(norm.cdf(zf[0] - (zf[1] - zl[0]) / (v[1] - v[0]) * (v[0] - c)))
    if c >= v[-1]:
        return float(norm.cdf(zl[-1] + (zf[-1] - zl[-2]) / (v[-1] - v[-2]) * (c - v[-1])))
    k = np.searchsorted(v, c, side="right") - 1
    if c == v[k]:
        return float(norm.cdf(zl[k]))
    w = (c - v[k]) / (v[k + 1] - v[k])
    return float(norm.cdf(zl[k] + w * (zf[k + 1] - zl[k])))


def beliefs_all(model, rw=None):
    """Beliefs pooled over the item sets of HALF."""
    ps, os_ = [], []
    for fname, prefix in SETS[HALF]:
        with open(ROOT / "data" / fname, "rb") as f:
            items = pickle.load(f)
        p, o = rw_beliefs(items, seasonal=rw == "seasonal") if rw else beliefs(items, model, prefix)
        ps.append(p)
        os_.append(o)
    return np.concatenate(ps), np.concatenate(os_)


def beliefs(items, model, prefix="ar-"):
    z = np.load(FC / f"{prefix}{model}.npz")
    q = z["q"].reshape(-1, S, 9)
    assert len(q) == len(items)
    nb = max(it["base"] for it in items) + 1
    p = np.full((nb, S), np.nan)  # column s: origin T - s (lead s + 1)
    c, y = np.zeros(nb), np.zeros(nb)
    for it, qi in zip(items, q, strict=True):
        s = it["shift"]
        p[it["base"], s] = 1 - cdf_from_quantiles(qi[s], it["c"])
        c[it["base"]], y[it["base"]] = it["c"], it["y"]
    return p[:, ::-1], (y > c).astype(float)  # columns now old (s=7) -> new (s=0)


def rw_beliefs(items, seasonal=False):
    """Gaussian random walk (or seasonal random walk) with the step sd estimated from the last 1000 points."""
    base = {it["base"]: it for it in items if it["shift"] == 0}
    nb = len(base)
    p, o = np.zeros((nb, S)), np.zeros(nb)
    for b in range(nb):
        it = base[b]
        x = np.asarray(it["context"], float)
        n = len(x)
        m = max(1, int(it["season"])) if seasonal else 1
        for s in range(S):
            xs, h = x[: n - s], s + 1
            if m == 1 or len(xs) < 3 * m:
                sig, mu, sd = np.std(np.diff(xs[-1000:])) + 1e-9, xs[-1], None
                sd = sig * np.sqrt(h)
            else:
                w = xs[-1000:]
                sig = np.std(w[m:] - w[:-m]) + 1e-9
                mu, sd = xs[len(xs) - m + (h - 1) % m], sig * np.sqrt((h - 1) // m + 1)
            p[b, s] = 1 - norm.cdf((it["c"] - mu) / sd)
        o[b] = float(it["y"] > it["c"])
    return p[:, ::-1], o


def stats(p, o, idx=None):
    if idx is not None:
        p, o = p[idx], o[idx]
    old, new = p[:, :-1], p[:, 1:]
    d = new - old
    u = lambda x: x * (1 - x)  # noqa: E731
    X = (d * (1 - 2 * old)).sum()
    R = (u(old) - u(new)).sum()
    last = p[:, -1]
    return dict(nem_int=X / R, nem_final=((o - last) * (1 - 2 * last)).sum() / u(last).sum(),
                beta=((o[:, None] - new) * d).sum() / (d * d).sum(),
                rho=(d[:, :-1] * d[:, 1:]).sum() / np.sqrt((d[:, :-1] ** 2).sum() * (d[:, 1:] ** 2).sum()),
                move_per_step=float((d * d).mean()), brier_last=float(((o - last) ** 2).mean()))


def main():
    models = sys.argv[1:] or ["chronos-bolt-small", "chronos-2", "tirex", "timesfm-2.5", "moirai-2", "auto-ets",
                              "random-walk", "seasonal-random-walk"]
    rng = np.random.default_rng(0)
    res = {}
    beliefs_by = {}
    for m in models:
        if m in ("random-walk", "seasonal-random-walk"):
            p, o = beliefs_all(m, rw="seasonal" if m.startswith("seasonal") else "plain")
        elif not all((FC / f"{prefix}{m}.npz").exists() for _, prefix in SETS[HALF]):
            print(m, "missing")
            continue
        else:
            p, o = beliefs_all(m)
        beliefs_by[m] = (p, o)
        est = stats(p, o)
        boot = [stats(p, o, rng.integers(0, len(p), len(p))) for _ in range(1000)]
        ci = {k: np.percentile([b[k] for b in boot], [2.5, 97.5]).tolist()
              for k in ("nem_int", "nem_final", "beta", "rho")}
        res[m] = dict(est={k: float(v) for k, v in est.items()}, ci=ci, n=int(len(p)))
        print(f"{m:20s} NEM_int {est['nem_int']:+.3f} [{ci['nem_int'][0]:+.3f}, {ci['nem_int'][1]:+.3f}]"
              f"  final {est['nem_final']:+.3f}  beta {est['beta']:+.3f} [{ci['beta'][0]:+.3f}, {ci['beta'][1]:+.3f}]"
              f"  rho {est['rho']:+.3f}  Brier {est['brier_last']:.3f}", flush=True)
    if "auto-ets" in beliefs_by:  # paired differences against the classical reference, same resampled series
        pe, oe = beliefs_by["auto-ets"]
        idxs = [rng.integers(0, len(pe), len(pe)) for _ in range(1000)]
        for m, (p, o) in beliefs_by.items():
            if m == "auto-ets":
                continue
            d = [stats(p, o, i)["nem_int"] - stats(pe, oe, i)["nem_int"] for i in idxs]
            res[m]["diff_vs_ets"] = dict(est=res[m]["est"]["nem_int"] - res["auto-ets"]["est"]["nem_int"],
                                         ci=np.percentile(d, [2.5, 97.5]).tolist())
            print(f"{m:20s} minus AutoETS: {res[m]['diff_vs_ets']['est']:+.3f}"
                  f" [{res[m]['diff_vs_ets']['ci'][0]:+.3f}, {res[m]['diff_vs_ets']['ci'][1]:+.3f}]", flush=True)
    out = {"even": "tsfm_pilot.json", "odd": "tsfm_replication.json", "both": "tsfm_pooled.json"}[HALF]
    (ROOT / "results" / out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

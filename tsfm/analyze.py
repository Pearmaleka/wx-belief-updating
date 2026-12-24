"""Belief-updating statistics for the TSFM rolling-origin pilot (tsfm/PLAN.md)."""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
FC = Path("/home/claude/monoculture/results/forecasts")
LEVELS = np.arange(1, 10) / 10
ZL = norm.ppf(LEVELS)
S = 8


def cdf_from_quantiles(q, c):
    """P(Y <= c) from 9 quantiles: linear in probit space between quantiles, linear probit tails."""
    q = np.sort(q)
    if q[-1] - q[0] <= 0:
        return 1.0 if c >= q[0] else 0.0
    # collapse ties so interpolation is well defined
    qq, idx = np.unique(q, return_index=True)
    zz = ZL[idx]
    if len(qq) == 1:
        return 1.0 if c >= qq[0] else 0.0
    if c <= qq[0]:
        slope = (zz[1] - zz[0]) / (qq[1] - qq[0])
        return float(norm.cdf(zz[0] - slope * (qq[0] - c)))
    if c >= qq[-1]:
        slope = (zz[-1] - zz[-2]) / (qq[-1] - qq[-2])
        return float(norm.cdf(zz[-1] + slope * (c - qq[-1])))
    return float(norm.cdf(np.interp(c, qq, zz)))


def beliefs(items, model):
    z = np.load(FC / f"ar-{model}.npz")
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
    with open(ROOT / "data" / "tsfm_items.pkl", "rb") as f:
        items = pickle.load(f)
    models = sys.argv[1:] or ["chronos-bolt-small", "chronos-2", "tirex", "timesfm-2.5", "moirai-2", "auto-ets"]
    rng = np.random.default_rng(0)
    res = {}
    for m in models:
        if not (FC / f"ar-{m}.npz").exists():
            print(m, "missing")
            continue
        p, o = beliefs(items, m)
        est = stats(p, o)
        boot = [stats(p, o, rng.integers(0, len(p), len(p))) for _ in range(1000)]
        ci = {k: np.percentile([b[k] for b in boot], [2.5, 97.5]).tolist()
              for k in ("nem_int", "nem_final", "beta", "rho")}
        res[m] = dict(est={k: float(v) for k, v in est.items()}, ci=ci, n=int(len(p)))
        print(f"{m:20s} NEM_int {est['nem_int']:+.3f} [{ci['nem_int'][0]:+.3f}, {ci['nem_int'][1]:+.3f}]"
              f"  final {est['nem_final']:+.3f}  beta {est['beta']:+.3f} [{ci['beta'][0]:+.3f}, {ci['beta'][1]:+.3f}]"
              f"  rho {est['rho']:+.3f}  Brier {est['brier_last']:.3f}", flush=True)
    (ROOT / "results" / "tsfm_pilot.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

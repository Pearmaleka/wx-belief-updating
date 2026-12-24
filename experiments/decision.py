"""Exploratory: value of the belief stream in an act-now-or-wait decision.

At leads 15, 14, ..., 1 days a user may commit to protection against the event at cost
c_L = c0 * (1 + g * (15 - L) / 14) (late commitments are dearer). Without protection an
occurring event costs 1. The policy acts at the first lead where p_L >= theta_L, with
theta_L linear in the lead; its two parameters are fitted on Jan-Jun valid dates and the
cost is evaluated on Jul-Dec. Forecasts compared:
  raw         ensemble probability
  recal       per-lead linear recalibration (static)
  recal+cg    recalibration plus the CG revision correction p + lam (p - p_prev) (dynamic)
Value = (C_clim - C) / (C_clim - C_perfect), where C_clim is the better of always/never
acting at 15 days and C_perfect acts at 15 days exactly when the event will happen.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from pilot import complete_streams, load_system  # noqa: E402
from wxb import data  # noqa: E402

TH0 = np.linspace(0.02, 0.9, 23)
TH1 = np.linspace(-0.4, 0.6, 11)


def policy_cost(p, o, w, c, th0, th1):
    """p: (N, J) beliefs ordered newest (j=0, 1 day) to oldest; returns weighted mean cost."""
    J = p.shape[1]
    theta = th0 + th1 * (np.arange(J) / (J - 1))  # higher j = earlier
    hit = p >= theta[None, :]
    # first crossing in time order: from j = J-1 (earliest) down to 0
    rev = hit[:, ::-1]
    any_ = rev.any(1)
    first = J - 1 - rev.argmax(1)
    cost = np.where(any_, c[first], o)
    return float((cost * w).sum() / w.sum())


def best_policy(p, o, w, c):
    best = (np.inf, None)
    for a in TH0:
        for b in TH1:
            v = policy_cost(p, o, w, c, a, b)
            if v < best[0]:
                best = (v, (a, b))
    return best


def main():
    tag, year = (sys.argv[1], int(sys.argv[2])) if len(sys.argv) > 2 else ("temperature850", 2020)
    systems = sys.argv[3:] or ["ifs_ens", "gencast", "ngcm_ens"]
    mu, sd = data.climatology(*(("temperature", 850) if tag == "temperature850" else ("geopotential", 500)))
    keep = None
    for s in systems:
        ok, v_all = complete_streams(s, tag, year)
        keep = ok if keep is None else keep & ok
    valid = v_all[keep]
    var, lev = ("temperature", 850) if tag == "temperature850" else ("geopotential", 500)
    tt, z = data.truth(var, lev, str(valid[0]), str(valid[-1]), mu, sd)
    z = z[np.searchsorted(tt, valid)].reshape(len(valid), -1)
    lat = np.linspace(-87.1875, 87.1875, 32)
    wg = np.cos(np.deg2rad(np.broadcast_to(lat, (64, 32)).reshape(-1)))
    gsel = np.arange(0, 2048, 2)  # every other grid point keeps the grid search cheap
    split = np.datetime64(f"{year}-07-01")
    tr = valid < split
    settings = [(c0, g) for c0 in (0.05, 0.1, 0.2) for g in (0.0, 1.0, 3.0)]
    res = {}
    for s in systems:
        f, _ = load_system(s, tag, year, keep=keep)
        rows = {}
        for ev, sgn in (("hi", 1), ("lo", -1)):
            a, b = f[f"pA_{ev}"][..., gsel], f[f"pB_{ev}"][..., gsel]
            p = 0.5 * (a + b)  # (n_valid, J, G)
            o = (sgn * z[:, gsel] > data.THRESH).astype(np.float32)
            # per-lead linear recalibration fitted on train
            q, r = np.zeros(p.shape[1]), np.ones(p.shape[1])
            for j in range(p.shape[1]):
                x, y = p[tr, j].ravel(), o[tr].ravel()
                r[j] = np.cov(x, y)[0, 1] / x.var()
                q[j] = y.mean() - r[j] * x.mean()
            pr = np.clip(q[None, :, None] + r[None, :, None] * p, 0, 1)
            d = pr[:, :-1] - pr[:, 1:]
            lam_ev = ((o[tr][:, None, :] - pr[tr, :-1]) * d[tr]).sum((0, 2)) / (d[tr] ** 2).sum((0, 2))
            pc = pr.copy()
            pc[:, :-1] = np.clip(pr[:, :-1] + lam_ev[None, :, None] * d, 0, 1)
            for name, P in (("raw", p), ("recal", pr), ("recal+cg", pc)):
                rows.setdefault(name, []).append(P)
            rows.setdefault("o", []).append(o)
        # stack events as extra streams
        P = {k: np.concatenate([np.moveaxis(x, 1, -1).reshape(-1, x.shape[1]) for x in v])
             for k, v in rows.items() if k != "o"}
        obs = np.concatenate([x.reshape(-1) for x in rows["o"]])
        W = np.concatenate([np.broadcast_to(wg[gsel], x.shape).reshape(-1) for x in rows["o"]])
        T = np.concatenate([np.broadcast_to(tr[:, None], x.shape).reshape(-1) for x in rows["o"]])
        out = {}
        for c0, g in settings:
            J = 15
            c = c0 * (1 + g * (J - 1 - np.arange(J)) / (J - 1))  # c[j]: j=0 (1 day) dearest when g>0
            base = float((obs[~T] * W[~T]).sum() / W[~T].sum())
            c_clim, c_perf = min(c[-1], base), c[-1] * base
            entry = dict(base_rate=base, clim=c_clim, perfect=c_perf)
            for name, Pm in P.items():
                _, th = best_policy(Pm[T], obs[T], W[T], c)
                cost = policy_cost(Pm[~T], obs[~T], W[~T], c, *th)
                entry[name] = dict(cost=cost, value=(c_clim - cost) / (c_clim - c_perf), theta=list(th))
            out[f"c0={c0},g={g}"] = entry
            print(f"{s:9s} c0={c0:<4} g={g:<3} value raw {entry['raw']['value']:.3f}"
                  f"  recal {entry['recal']['value']:.3f}  recal+cg {entry['recal+cg']['value']:.3f}", flush=True)
        res[s] = out
        del f
    (ROOT / "results" / f"decision_{tag}_{year}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

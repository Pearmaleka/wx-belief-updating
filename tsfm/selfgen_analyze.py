"""Statistics of the self-generated coherence test (tsfm/PLAN-selfgen.md).

    python3 tsfm/selfgen_analyze.py [TAG ...]      # tags of results/selfgen/*.npz, e.g. rw-frozen_M4
writes results/selfgen_summary.json.
"""

import json
import pickle
import re
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402
import selfgen as G  # noqa: E402

B = 2000
RES = A.ROOT / "results"


def parts(p, o=None, lo=None, hi=None):
    """Sums over the internal steps of the last axis: X, R, and with outcomes the Brier gain and C, M of the split.

    With lo/hi, only steps whose earlier belief lies in [lo, hi] (an F_k-measurable selection, so a coherent
    forecaster still has expectation 0)."""
    old, new = p[..., :-1], p[..., 1:]
    d = new - old
    keep = np.ones_like(old) if lo is None else ((old >= lo) & (old <= hi)).astype(float)
    out = {"X": (keep * d * (1 - 2 * old)).sum(-1), "R": (keep * (old * (1 - old) - new * (1 - new))).sum(-1)}
    if o is not None:
        oo = o[..., None]
        out["C"] = ((oo - new) * d).sum(-1)
        out["M"] = (d * d).sum(-1)
        out["dBS"] = ((oo - old) ** 2 - (oo - new) ** 2).sum(-1)
    return out


DENSE = ("chronos-3-small-", "chronos-2-")  # tags of the tail-rule arm (tsfm/selfgen_dense.py); "chronos-2" is not


def real_beliefs(model, every):
    """Real-data beliefs on the same windows, in the same order as selfgen.windows()."""
    if model.startswith(DENSE):  # exploratory arm: its real stream comes from tsfm/selfgen_dense.py
        tag = f"{model}{f'_every{every}' if every > 1 else ''}_real"
        return np.load(RES / "selfgen" / f"{tag}.npz")["p"][:, 0, :]
    ps = []
    for fname, prefix in G.HALVES:
        with open(A.ROOT / "data" / fname, "rb") as f:
            items = pickle.load(f)
        if model == "rw":
            p, _ = A.rw_beliefs(items)
        elif model == "rw-frozen":
            p = frozen_rw_real(items)
        else:
            p, _ = A.beliefs(items, model, prefix)
        ps.append(p)
    return np.concatenate(ps)[::every]


def frozen_rw_real(items):
    from scipy.stats import norm

    base = {it["base"]: it for it in items if it["shift"] == 0}
    p = np.zeros((len(base), G.S))
    for b in sorted(base):
        it = base[b]
        x = np.asarray(it["context"], float)
        n = len(x)
        sig = np.std(np.diff(x[: n - (G.S - 1)][-1000:])) + 1e-9
        for s in range(G.S):
            xs = x[: n - s]
            p[b, s] = 1 - norm.cdf((it["c"] - xs[-1]) / (sig * np.sqrt(s + 1)))
    return p[:, ::-1]


def first_cdfs(model, every):
    """Each window's CDF of the target at the first origin, as the stored real-run forecasts give it."""
    from scipy.stats import norm

    ws = G.windows(every)
    if model in ("rw", "rw-frozen"):
        out = []
        for w in ws:
            x = np.asarray(w["context"], float)[: len(w["context"]) - (G.S - 1)]
            sd = (np.std(np.diff(x[-1000:])) + 1e-9) * np.sqrt(G.S)
            out.append(lambda y, m=x[-1], sd=sd: float(norm.cdf((y - m) / sd)))
        return out
    if model.startswith(DENSE):
        import selfgen_dense as D

        z = np.load(RES / "selfgen" / f"{model}{f'_every{every}' if every > 1 else ''}_real.npz")
        zl = norm.ppf(z["levels"])
        return [lambda y, qq=qq: D.cdf(qq, y, zl) for qq in z["q_first"]]
    q0 = []
    for fname, prefix in G.HALVES:
        with open(A.ROOT / "data" / fname, "rb") as f:
            items = pickle.load(f)
        q = np.load(A.FC / f"{prefix}{model}.npz")["q"].reshape(-1, G.S, 9)
        d = {it["base"]: qi[G.S - 1] for it, qi in zip(items, q, strict=True) if it["shift"] == G.S - 1}
        q0 += [d[b] for b in sorted(d)]
    return [lambda y, qq=qq: A.cdf_from_quantiles(qq, y) for qq in q0[::every]]


def pit_summary(u):
    u = np.asarray(u, float).ravel()
    return {"var": round(float(u.var()), 4), "outside_10_90": round(float(((u < 0.1) | (u > 0.9)).mean()), 4),
            "mean": round(float(u.mean()), 4), "below_10": round(float((u < 0.1).mean()), 4),
            "above_90": round(float((u > 0.9).mean()), 4)}


def boot_weights(keys, rng):
    u, inv = np.unique(keys, return_inverse=True)
    W = rng.multinomial(len(u), np.full(len(u), 1.0 / len(u)), size=B).astype(float)
    return W[:, inv]  # (B, windows)


def ci(a):
    return [round(float(x), 4) for x in np.percentile(a, [2.5, 97.5])]


def per_config(tag):
    """Sums of X and R over each dataset configuration's windows and paths."""
    z = np.load(RES / "selfgen" / f"{tag}.npz")
    q = parts(z["p"])
    X, R, cfg = q["X"].sum(1), q["R"].sum(1), z["config"].astype(str)
    return {str(c): (float(X[cfg == c].sum()), float(R[cfg == c].sum())) for c in np.unique(cfg)}


FIVE = [f"{m}_M4" for m in ("chronos-bolt-small", "chronos-2", "tirex", "timesfm-2.5", "moirai-2")]


def summarize(tag):
    rng = np.random.default_rng(zlib.crc32(tag.encode()))  # the same draws whatever else is analysed
    z = np.load(RES / "selfgen" / f"{tag}.npz")
    model = re.sub(r"_seed\d+$", "", tag.rsplit("_M", 1)[0]).split("_every")[0]
    every = int(tag.split("_every")[1].split("_")[0]) if "_every" in tag else 1
    p, o = z["p"], z["o"]
    q = parts(p, o)
    Xq, Rq = q["X"].sum(1), q["R"].sum(1)  # per window, summed over paths
    pr = real_beliefs(model, every)
    p0_gap = float(np.abs(pr[:, 0] - p[:, 0, 0]).max())  # batch composition moves beliefs by ~1e-6
    assert p0_gap < 1e-4, f"first belief differs from the real analysis by {p0_gap:.1e}"
    r = parts(pr)
    Xr, Rr = r["X"], r["R"]
    drift = (p[:, :, -1] - p[:, :, 0]).mean(1)
    series = np.char.add(np.char.add(z["config"].astype(str), "|"), z["series"].astype(str))
    est = dict(nem_q=Xq.sum() / Rq.sum(), nem_real=Xr.sum() / Rr.sum(), drift=drift.mean(),
               beta_q=q["C"].sum() / q["M"].sum(), fcal_q=q["dBS"].sum() / q["R"].sum())
    est["real_minus_q"] = est["nem_real"] - est["nem_q"]
    out = {"model": model, "windows": int(p.shape[0]), "paths": int(p.shape[1]), "seconds": float(z["seconds"]),
           "first_belief_gap": p0_gap,
           "thresholds_below_tied_lowest_quantile": int(z["below"]),
           "est": {k: round(float(v), 4) for k, v in est.items()}}
    Cw, Mw, Bw = q["C"].sum(1), q["M"].sum(1), q["dBS"].sum(1)
    for label, keys in (("series", series), ("config", z["config"].astype(str))):
        W = boot_weights(keys, rng)
        nq, nr = (W @ Xq) / (W @ Rq), (W @ Xr) / (W @ Rr)
        out[f"ci_{label}"] = {"nem_q": ci(nq), "nem_real": ci(nr), "real_minus_q": ci(nr - nq),
                              "drift": ci((W @ drift) / W.sum(1)), "beta_q": ci((W @ Cw) / (W @ Mw)),
                              "fcal_q": ci((W @ Bw) / (W @ Rq))}
        if label == "series":
            dr = (W @ drift) / W.sum(1)
            out["se_series"] = {"nem_q": round(float(nq.std()), 4), "drift": round(float(dr.std()), 4)}
    # exploratory: where the self-generated (and the real) target falls in the first origin's own predictive;
    # a uniform PIT (variance 1/12, 20% outside the 10-90% band) is what coherence (calibration) needs
    F = first_cdfs(model, every)
    ws = G.windows(every)
    out["exploratory"] = {"pit_self": pit_summary([[F[i](y) for y in z["draws"][i, :, -1]] for i in range(len(F))]),
                          "pit_real": pit_summary([F[i](ws[i]["y"]) for i in range(len(F))])}
    # exploratory: steps whose earlier belief lies in [0.1, 0.9], where the belief map interpolates the quantiles
    qm, rm = parts(p, lo=0.1, hi=0.9), parts(pr, lo=0.1, hi=0.9)
    Wm = boot_weights(series, rng)
    Xm, Rm, Xrm, Rrm = qm["X"].sum(1), qm["R"].sum(1), rm["X"], rm["R"]
    out["exploratory"]["mid_0.1_0.9"] = {
        "nem_q": round(float(Xm.sum() / Rm.sum()), 4), "nem_q_ci": ci((Wm @ Xm) / (Wm @ Rm)),
        "nem_real": round(float(Xrm.sum() / Rrm.sum()), 4), "nem_real_ci": ci((Wm @ Xrm) / (Wm @ Rrm)),
        "steps_kept_q": round(float(((p[..., :-1] >= 0.1) & (p[..., :-1] <= 0.9)).mean()), 4)}
    pc = {c: x / r for c, (x, r) in per_config(tag).items()}
    out["exploratory"]["configs_nem_q"] = {c: round(v, 4) for c, v in pc.items()}
    out["exploratory"]["configs_positive"] = int(sum(v > 0 for v in pc.values()))
    return out


def main():
    tags = sys.argv[1:] or sorted(f.stem for f in (RES / "selfgen").glob("*.npz"))
    path = RES / "selfgen_summary.json"
    allres = json.loads(path.read_text()) if path.exists() else {}
    for tag in tags:
        s = summarize(tag)
        allres[tag] = s
        e, c = s["est"], s["ci_series"]
        print(f"{tag:28s} NEM_Q {e['nem_q']:+.3f} [{c['nem_q'][0]:+.3f}, {c['nem_q'][1]:+.3f}]  "
              f"NEM_real {e['nem_real']:+.3f}  real-Q {e['real_minus_q']:+.3f} [{c['real_minus_q'][0]:+.3f}, "
              f"{c['real_minus_q'][1]:+.3f}]  drift {e['drift']:+.4f} [{c['drift'][0]:+.4f}, {c['drift'][1]:+.4f}]  "
              f"beta_Q {e['beta_q']:+.3f}  Fcal_Q {e['fcal_q']:.3f}  ({s['windows']} x {s['paths']}, "
              f"{s['seconds']:.0f} s)  self-PIT outside 10-90%: {s['exploratory']['pit_self']['outside_10_90']:.3f}, "
              f"real {s['exploratory']['pit_real']['outside_10_90']:.3f}", flush=True)
    if all((RES / "selfgen" / f"{t}.npz").exists() for t in FIVE):  # the five TSFMs pooled, per configuration
        sums = [per_config(t) for t in FIVE]
        pooled = {c: sum(s[c][0] for s in sums) / sum(s[c][1] for s in sums) for c in sums[0]}
        allres["five_tsfms_M4"] = {"configs_nem_q": {c: round(v, 4) for c, v in pooled.items()},
                                   "configs_positive": int(sum(v > 0 for v in pooled.values())),
                                   "median": round(float(np.median(list(pooled.values()))), 4)}
        print("five TSFMs pooled:", allres["five_tsfms_M4"]["configs_positive"], "of", len(pooled),
              "configurations positive, median", allres["five_tsfms_M4"]["median"])
        clustered = RES / "tsfm_clustered.json"  # real-series NEM by configuration (tsfm/clustered.py)
        if clustered.exists() and all(t in allres for t in FIVE):
            from scipy.stats import spearmanr

            real = json.loads(clustered.read_text())["models"]
            cfgs = sorted(pooled)
            per_model, xs, ys = {}, [], []
            for t in FIVE:
                m = t.rsplit("_M", 1)[0]
                a = [allres[t]["exploratory"]["configs_nem_q"][c] for c in cfgs]
                b = [real[m]["per_config"][c] for c in cfgs]
                per_model[m] = round(float(spearmanr(a, b).statistic), 3)
                xs += a
                ys += b
            allres["five_tsfms_M4"]["spearman_nem_q_vs_real"] = {
                "pooled_model_configs": round(float(spearmanr(xs, ys).statistic), 3), "within_model": per_model}
            print("Spearman of NEM_Q with real-series NEM across configurations:",
                  allres["five_tsfms_M4"]["spearman_nem_q_vs_real"])
    path.write_text(json.dumps(allres, indent=1))


if __name__ == "__main__":
    main()

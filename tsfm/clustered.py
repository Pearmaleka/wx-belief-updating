"""Clustered inference for the real-data TSFM result (exploratory, added after the pre-registered analysis).

    python3 -I tsfm/clustered.py          # writes results/tsfm_clustered.json

Windows of one series, and series of one dataset configuration, are not independent draws. This resamples whole
series (659) or whole configurations (18; approximate with so few clusters). The same draws are used for every
model, so differences from AutoETS are paired. It also reports:
  - the gap to AutoETS with each configuration left out in turn;
  - the test restricted to steps whose earlier belief lies in [0.1, 0.9], each model on its own steps;
  - excess movement per configuration, and the five TSFMs pooled per configuration against AutoETS;
  - the share of beliefs below 0.1 or above 0.9.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr

os.environ["TSFM_HALF"] = "both"  # read when analyze is imported
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402
import selfgen as G  # noqa: E402

TSFMS = ["chronos-bolt-small", "chronos-2", "tirex", "timesfm-2.5", "moirai-2"]
MODELS = TSFMS + ["auto-ets", "random-walk"]
B = 2000
SEED = 20270102


def xr(p, lo=None, hi=None):
    """Per-window sums of X and R over the internal steps; with lo/hi only steps whose earlier belief is inside."""
    old, new = p[:, :-1], p[:, 1:]
    d = new - old
    X, R = d * (1 - 2 * old), old * (1 - old) - new * (1 - new)
    if lo is not None:
        keep = (old >= lo) & (old <= hi)
        X, R = X * keep, R * keep
    return X.sum(1), R.sum(1)


def ratio_ci(Xw, Rw, codes, W):
    """Percentile interval of sum X / sum R when clusters are resampled with counts W (B x clusters)."""
    K = W.shape[1]
    Xc, Rc = np.bincount(codes, Xw, K), np.bincount(codes, Rw, K)
    return W @ Xc / (W @ Rc)


def pct(a):
    return [round(float(v), 4) for v in np.percentile(a, [2.5, 97.5])]


def main():
    wins = G.windows(1)
    config = np.array([w["config"] for w in wins])
    series = np.char.add(np.char.add(config, "|"), np.array([str(w["series"]) for w in wins]))
    rng = np.random.default_rng(SEED)
    codes, W = {}, {}
    for label, keys in (("series", series), ("config", config)):
        u, codes[label] = np.unique(keys, return_inverse=True)
        K = len(u)
        W[label] = np.stack([np.bincount(rng.integers(0, K, K), minlength=K) for _ in range(B)]).astype(float)
    cfgs = np.unique(config)

    P, OUT = {}, {}
    for m in MODELS:
        P[m], OUT[m] = A.beliefs_all(m, rw="plain") if m == "random-walk" else A.beliefs_all(m)
        assert len(P[m]) == len(wins), (m, len(P[m]))

    full = {m: xr(P[m]) for m in MODELS}
    mid = {m: xr(P[m], 0.1, 0.9) for m in MODELS}
    boot = {lab: {m: ratio_ci(*full[m], codes[lab], W[lab]) for m in MODELS} for lab in W}
    boot_mid = {m: ratio_ci(*mid[m], codes["series"], W["series"]) for m in MODELS}
    nem = {m: float(full[m][0].sum() / full[m][1].sum()) for m in MODELS}
    cm = {}  # error-on-revision slope: sum (o - p_new) d / sum d^2 over the internal steps
    for m in MODELS:
        d = np.diff(P[m], axis=1)
        cm[m] = (((OUT[m][:, None] - P[m][:, 1:]) * d).sum(1), (d * d).sum(1))
    beta_boot = {m: ratio_ci(*cm[m], codes["series"], W["series"]) for m in MODELS}

    def per_cfg(X, R):
        return {c: float(X[config == c].sum() / R[config == c].sum()) for c in cfgs}

    pc = {m: per_cfg(*full[m]) for m in MODELS}
    out = {"n_windows": len(wins), "n_series": int(codes["series"].max() + 1), "n_configs": len(cfgs), "B": B,
           "seed": SEED, "models": {}}
    e = "auto-ets"
    for m in MODELS:
        r = {"nem": round(nem[m], 4), "ci_series": pct(boot["series"][m]), "ci_config": pct(boot["config"][m]),
             "beta": {"est": round(float(cm[m][0].sum() / cm[m][1].sum()), 4), "ci_series": pct(beta_boot[m])},
             "tail_share": round(float(((P[m] < 0.1) | (P[m] > 0.9)).mean()), 4),
             "mid": {"nem": round(float(mid[m][0].sum() / mid[m][1].sum()), 4), "ci_series": pct(boot_mid[m]),
                     "steps_kept": round(float(((P[m][:, :-1] >= 0.1) & (P[m][:, :-1] <= 0.9)).mean()), 4)},
             "per_config": {str(c): round(v, 4) for c, v in pc[m].items()}}
        if m != e:
            r["minus_ets"] = {"est": round(nem[m] - nem[e], 4),
                              "ci_series": pct(boot["series"][m] - boot["series"][e]),
                              "ci_config": pct(boot["config"][m] - boot["config"][e])}
            gaps = {}
            for c in cfgs:
                k = config != c
                gaps[c] = (full[m][0][k].sum() / full[m][1][k].sum()) - (full[e][0][k].sum() / full[e][1][k].sum())
            worst = min(gaps, key=gaps.get)
            r["loo_config_min_gap"] = {"gap": round(float(gaps[worst]), 4), "left_out": str(worst)}
            mm = mid[m][0].sum() / mid[m][1].sum() - mid[e][0].sum() / mid[e][1].sum()
            r["mid"]["minus_ets"] = {"est": round(float(mm), 4), "ci_series": pct(boot_mid[m] - boot_mid[e])}
            r["configs_above_ets"] = int(sum(pc[m][c] > pc[e][c] for c in cfgs))
            r["configs_not_above_ets"] = [str(c) for c in cfgs if pc[m][c] <= pc[e][c]]
        if m in TSFMS:
            rho = spearmanr([pc[m][c] for c in cfgs], [pc["random-walk"][c] for c in cfgs])
            r["spearman_with_random_walk"] = round(float(rho.statistic), 3)
        out["models"][m] = r
    X5 = sum(full[m][0] for m in TSFMS)
    R5 = sum(full[m][1] for m in TSFMS)
    p5 = per_cfg(X5, R5)
    above = [c for c in cfgs if p5[c] > pc[e][c]]
    out["five_pooled"] = {"configs_above_ets": len(above),
                          "sign_test_p": round(float(binomtest(len(above), len(cfgs)).pvalue), 3),
                          "not_above": [str(c) for c in cfgs if c not in above]}
    (A.ROOT / "results" / "tsfm_clustered.json").write_text(json.dumps(out, indent=1))
    for m in MODELS:
        r = out["models"][m]
        line = f"{m:19s} NEM {r['nem']:+.3f} series {r['ci_series']} config {r['ci_config']}"
        if "minus_ets" in r:
            d = r["minus_ets"]
            line += (f" | -ETS {d['est']:+.3f} series {d['ci_series']} config {d['ci_config']}"
                     f" | LOO min {r['loo_config_min_gap']['gap']:+.3f} ({r['loo_config_min_gap']['left_out']})"
                     f" | mid {r['mid']['nem']:+.3f}, -ETS {r['mid']['minus_ets']['est']:+.3f}"
                     f" {r['mid']['minus_ets']['ci_series']}"
                     f" | cfgs>ETS {r['configs_above_ets']}/18")
        print(line + f" | tails {r['tail_share']:.2f}" + (f" | rho_rw {r['spearman_with_random_walk']:+.2f}"
                                                         if "spearman_with_random_walk" in r else ""))
    print("five pooled:", out["five_pooled"])


if __name__ == "__main__":
    main()

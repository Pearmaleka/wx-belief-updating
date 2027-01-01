"""Out-of-sample value of the one-step correction p* = p_new + lambda * (p_new - p_old) for the TSFMs.

lambda is fitted per step (pair of consecutive origins) by least squares on one half of the windows and applied to
the other half, in both directions. The least-squares lambda of a step is that step's error slope beta. The Brier
score of the corrected beliefs (clipped to [0, 1]) is compared with the raw beliefs at the same origins, over all
seven steps and at the newest origin alone. Intervals: bootstrap over the test windows. The halves share most series,
so this is out of sample in time (other windows), not in series.

    python tsfm/correction.py     # writes results/tsfm_correction.json
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze as A  # noqa: E402

MODELS = ["chronos-bolt-small", "chronos-2", "tirex", "timesfm-2.5", "moirai-2", "auto-ets", "random-walk"]
B = 2000


def load(half, model):
    fname, prefix = A.SETS[half][0]
    with open(A.ROOT / "data" / fname, "rb") as f:
        items = pickle.load(f)
    return A.rw_beliefs(items) if model == "random-walk" else A.beliefs(items, model, prefix)


def fit(p, o):
    d = p[:, 1:] - p[:, :-1]
    return ((o[:, None] - p[:, 1:]) * d).sum(0) / (d * d).sum(0)


def change(p, o, lam, rng):
    new, d = p[:, 1:], p[:, 1:] - p[:, :-1]
    star = np.clip(new + lam * d, 0, 1)
    raw, cor = (o[:, None] - new) ** 2, (o[:, None] - star) ** 2
    out = {}
    for lab, cols in (("all steps", slice(None)), ("newest origin", slice(-1, None))):
        r, c = raw[:, cols].mean(1), cor[:, cols].mean(1)
        idx = rng.integers(0, len(r), (B, len(r)))
        pct = 100 * (c[idx].mean(1) / r[idx].mean(1) - 1)
        out[lab] = dict(brier_raw=round(float(r.mean()), 4), brier_corrected=round(float(c.mean()), 4),
                        change_pct=round(float(100 * (c.mean() / r.mean() - 1)), 2),
                        ci=[round(float(x), 2) for x in np.percentile(pct, [2.5, 97.5])])
    return out


def main():
    rng = np.random.default_rng(0)
    res = {}
    for m in MODELS:
        (pe, oe), (po, oo) = load("even", m), load("odd", m)
        res[m] = {}
        for lab, (ptr, otr, pte, ote) in {"pilot to replication": (pe, oe, po, oo),
                                          "replication to pilot": (po, oo, pe, oe)}.items():
            lam = fit(ptr, otr)
            res[m][lab] = dict(lam=[round(float(x), 3) for x in lam], **change(pte, ote, lam, rng))
            a, n = res[m][lab]["all steps"], res[m][lab]["newest origin"]
            print(f"{m:20s} {lab:21s} all steps {a['change_pct']:+.2f}% [{a['ci'][0]:+.2f}, {a['ci'][1]:+.2f}]"
                  f"   newest {n['change_pct']:+.2f}% [{n['ci'][0]:+.2f}, {n['ci'][1]:+.2f}]", flush=True)
    (A.ROOT / "results" / "tsfm_correction.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

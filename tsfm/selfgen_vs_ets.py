"""Exploratory: each forecaster's self-generated excess movement against the AutoETS yardstick (tsfm/PLAN-selfgen.md).

AutoETS is refitted at every origin on its own streams: on every 4th window as pre-registered, and on every window
as an extension (results/selfgen/auto-ets_M4.npz). The other streams are cut to the same windows. The uniforms
that drive the draws depend only on window, path and step, so every model received the same
ones there. Differences are paired over the same resampled series.

    python3 -I tsfm/selfgen_vs_ets.py [--every 4]   # writes results/selfgen_vs_ets[_every4].json
"""

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import selfgen_analyze as SA  # noqa: E402

RES = SA.RES
TAGS = ["rw-frozen_M4", "rw_M4", "chronos-bolt-small_M4", "chronos-2_M4", "tirex_M4", "timesfm-2.5_M4", "moirai-2_M4"]
# the tail-rule arm (tsfm/selfgen_dense.py), run on every 4th window only: read through nine levels and at native ones
DENSE = ["chronos-2-nine_every4_M4", "chronos-2-native_every4_M4", "chronos-3-small-nine_every4_M4",
         "chronos-3-small-native_every4_M4"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=1)
    EVERY = ap.parse_args().every
    suffix = f"_every{EVERY}" if EVERY > 1 else ""
    e = np.load(RES / "selfgen" / f"auto-ets{suffix}_M4.npz")
    series = np.char.add(np.char.add(e["config"].astype(str), "|"), e["series"].astype(str))
    rng = np.random.default_rng(zlib.crc32(b"selfgen-vs-ets"))
    W = SA.boot_weights(series, rng)

    def nem_draws(z, lo=None, hi=None):
        q = SA.parts(z["p"], lo=lo, hi=hi)
        X, R = q["X"].sum(1), q["R"].sum(1)
        return float(X.sum() / R.sum()), (W @ X) / (W @ R)

    ets, ets_b = nem_draws(e)
    etsm, etsm_b = nem_draws(e, 0.1, 0.9)
    out = {"windows": int(len(series)), "every": EVERY, "B": SA.B,
           "auto-ets": {"nem_q": round(ets, 4), "ci": SA.ci(ets_b), "mid": round(etsm, 4), "mid_ci": SA.ci(etsm_b)}}
    print(f"auto-ets            NEM_Q {ets:+.3f} {out['auto-ets']['ci']}  on [0.1, 0.9] {etsm:+.3f}")
    dense = [t for t in DENSE if EVERY == 4 and (RES / "selfgen" / f"{t}.npz").exists()]
    for tag in TAGS + dense:
        z = dict(np.load(RES / "selfgen" / f"{tag}.npz"))
        n = len(z["series"])
        if n != len(series):  # the full streams cover every window; keep every EVERY-th, as the AutoETS run did
            z = {k: (v[::EVERY] if np.ndim(v) and len(v) == n else v) for k, v in z.items()}
        assert (z["series"].astype(str) == e["series"].astype(str)).all(), tag
        est, b = nem_draws(z)
        estm, bm = nem_draws(z, 0.1, 0.9)
        out[tag] = {"nem_q": round(est, 4), "ci": SA.ci(b), "minus_ets": round(est - ets, 4),
                    "minus_ets_ci": SA.ci(b - ets_b), "mid": round(estm, 4), "mid_ci": SA.ci(bm),
                    "mid_minus_ets": round(estm - etsm, 4), "mid_minus_ets_ci": SA.ci(bm - etsm_b)}
        print(f"{tag:32s} NEM_Q {est:+.3f} minus AutoETS {est - ets:+.3f} {out[tag]['minus_ets_ci']}"
              f" | on [0.1, 0.9] {estm:+.3f} minus AutoETS {estm - etsm:+.3f} {out[tag]['mid_minus_ets_ci']}")
    (RES / f"selfgen_vs_ets{suffix}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

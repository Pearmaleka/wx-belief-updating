"""Exploratory tail-rule check of tsfm/PLAN-selfgen.md: Chronos-3-small read through nine quantile levels against
its 103 native levels, on the same windows, paths and uniforms (tsfm/selfgen_dense.py).

    python3 -I tsfm/selfgen_dense_compare.py [--every 4] [--model chronos-3-small|chronos-2]
writes results/selfgen_dense_compare.json (Chronos-3-small) or results/selfgen_dense_compare_<model>.json

With native levels only 0.2% of the predictive mass lies in the extrapolated tails, against 20% with nine. If the
tail rule drove the self-generated result, NEM_Q would change between the two readings of the same model.
Differences are paired: the same resampled series enter both readings.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--model", default="chronos-3-small", choices=["chronos-3-small", "chronos-2"])
    a = ap.parse_args()
    suffix = f"_every{a.every}" if a.every > 1 else ""
    z = {lv: np.load(RES / "selfgen" / f"{a.model}-{lv}{suffix}_M4.npz") for lv in ("nine", "native")}
    zr = {lv: np.load(RES / "selfgen" / f"{a.model}-{lv}{suffix}_real.npz") for lv in ("nine", "native")}
    assert (z["nine"]["series"] == z["native"]["series"]).all()
    series = np.char.add(np.char.add(z["nine"]["config"].astype(str), "|"), z["nine"]["series"].astype(str))
    rng = np.random.default_rng(zlib.crc32(b"dense-compare"))
    W = SA.boot_weights(series, rng)
    out = {"windows": int(len(series)), "paths": int(z["nine"]["p"].shape[1]), "B": SA.B}
    draws = {}
    for lv in ("nine", "native"):
        q = SA.parts(z[lv]["p"], z[lv]["o"])
        Xq, Rq = q["X"].sum(1), q["R"].sum(1)
        r = SA.parts(zr[lv]["p"][:, 0, :])
        Xr, Rr = r["X"], r["R"]
        nq, nr = (W @ Xq) / (W @ Rq), (W @ Xr) / (W @ Rr)
        draws[lv] = (nq, nr)
        F = SA.first_cdfs(f"{a.model}-{lv}", a.every)
        u = [[F[i](y) for y in z[lv]["draws"][i, :, -1]] for i in range(len(F))]
        out[lv] = {"nem_q": round(float(Xq.sum() / Rq.sum()), 4), "nem_q_ci": SA.ci(nq),
                   "nem_real": round(float(Xr.sum() / Rr.sum()), 4), "nem_real_ci": SA.ci(nr),
                   "beta_q": round(float(q["C"].sum() / q["M"].sum()), 4),
                   "pit_self": SA.pit_summary(u)}
    out["native_minus_nine"] = {
        "nem_q": round(out["native"]["nem_q"] - out["nine"]["nem_q"], 4),
        "nem_q_ci": SA.ci(draws["native"][0] - draws["nine"][0]),
        "nem_real": round(out["native"]["nem_real"] - out["nine"]["nem_real"], 4),
        "nem_real_ci": SA.ci(draws["native"][1] - draws["nine"][1])}
    name = "selfgen_dense_compare.json" if a.model == "chronos-3-small" else f"selfgen_dense_compare_{a.model}.json"
    (RES / name).write_text(json.dumps(out, indent=1))
    for lv in ("nine", "native"):
        o = out[lv]
        print(f"{lv:7s} NEM_Q {o['nem_q']:+.3f} {o['nem_q_ci']}  NEM_real {o['nem_real']:+.3f} {o['nem_real_ci']}"
              f"  beta_Q {o['beta_q']:+.3f}  self-PIT outside 10-90% {o['pit_self']['outside_10_90']:.3f}")
    d = out["native_minus_nine"]
    print(f"native - nine: NEM_Q {d['nem_q']:+.3f} {d['nem_q_ci']}, NEM_real {d['nem_real']:+.3f} {d['nem_real_ci']}")


if __name__ == "__main__":
    main()

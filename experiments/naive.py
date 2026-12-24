"""Exploratory: naive (full-ensemble, uncorrected) excess movement vs the split-half estimate."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from pilot import complete_streams, load_system  # noqa: E402

tag, year = (sys.argv[1], int(sys.argv[2])) if len(sys.argv) > 2 else ("temperature850", 2020)
systems = sys.argv[3:] or ["ifs_ens", "gencast", "ngcm_ens"]
lat = np.linspace(-87.1875, 87.1875, 32)
w = np.cos(np.deg2rad(np.broadcast_to(lat, (64, 32)).reshape(-1)))
keep = None
for s in systems:
    ok, v_all = complete_streams(s, tag, year)
    keep = ok if keep is None else keep & ok
print(f"{tag} {year}: naive vs corrected NEM_int (binary pooled | continuous)")
res = {}
for s in systems:
    f, _ = load_system(s, tag, year, keep=keep)
    out = []
    for kind in ("naive", "corrected"):
        X = R = 0.0
        for ev in ("hi", "lo"):
            a, b = f[f"pA_{ev}"], f[f"pB_{ev}"]
            if kind == "naive":
                p = 0.5 * (a + b)
                d = p[:, :-1] - p[:, 1:]
                M = (d * d) @ w
                u = p * (1 - p)
            else:
                M = ((a[:, :-1] - a[:, 1:]) * (b[:, :-1] - b[:, 1:])) @ w
                u = 0.5 * (a * (1 - b) + b * (1 - a))
            Rr = (u[:, 1:] - u[:, :-1]) @ w
            X += (M - Rr).sum()
            R += Rr.sum()
        mA, mB, s2A, s2B = f["mA"], f["mB"], f["s2A"], f["s2B"]
        if kind == "naive":
            m = 0.5 * (mA + mB)
            v = 0.5 * (s2A + s2B) + 0.25 * (mA - mB) ** 2
            d = m[:, :-1] - m[:, 1:]
            Mc = (d * d) @ w
        else:
            v = 0.5 * (s2A + s2B + (mA - mB) ** 2)
            Mc = ((mA[:, :-1] - mA[:, 1:]) * (mB[:, :-1] - mB[:, 1:])) @ w
        Rc = (v[:, 1:] - v[:, :-1]) @ w
        out.append(f"{kind}: {X / R:+.3f} | {(Mc - Rc).sum() / Rc.sum():+.3f}")
        res.setdefault(s, {})[kind] = dict(binary=float(X / R), continuous=float((Mc - Rc).sum() / Rc.sum()))
    print(f"  {s:9s} " + "   ".join(out))
    del f
(ROOT / "results" / f"naive_{tag}_{year}.json").write_text(json.dumps(res, indent=1))

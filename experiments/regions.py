"""Exploratory: NEM by latitude band and season (pooled binary events and continuous)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from pilot import complete_streams, load_system  # noqa: E402

from wxb import stats  # noqa: E402

tag, year = (sys.argv[1], int(sys.argv[2])) if len(sys.argv) > 2 else ("temperature850", 2020)
systems = sys.argv[3:] or ["ifs_ens", "gencast", "ngcm_ens"]
lat = np.linspace(-87.1875, 87.1875, 32)
lat2 = np.broadcast_to(lat, (64, 32)).reshape(-1)
wall = np.cos(np.deg2rad(lat2))
bands = {"tropics": np.abs(lat2) < 20, "NH extratropics": lat2 >= 20, "SH extratropics": lat2 <= -20}
keep = None
for s in systems:
    ok, v_all = complete_streams(s, tag, year)
    keep = ok if keep is None else keep & ok
valid = v_all[keep]
month = valid.astype("datetime64[M]").astype(int) % 12 + 1
seasons = {"DJF": np.isin(month, [12, 1, 2]), "MAM": np.isin(month, [3, 4, 5]), "JJA": np.isin(month, [6, 7, 8]),
           "SON": np.isin(month, [9, 10, 11])}
print(f"{tag} {year}: NEM_int (binary pooled hi+lo | continuous) by region and season")
for s in systems:
    f, _ = load_system(s, tag, year, keep=keep)
    line = []
    for bn, bm in bands.items():
        w = wall * bm
        tb = stats.binary_terms(f["pA_hi"], f["pB_hi"], np.zeros((len(valid), 2048), np.float32), w)
        tl = stats.binary_terms(f["pA_lo"], f["pB_lo"], np.zeros((len(valid), 2048), np.float32), w)
        nb = (tb["X"].sum() + tl["X"].sum()) / (tb["R"].sum() + tl["R"].sum())
        tc = stats.continuous_terms(f["mA"], f["mB"], f["s2A"], f["s2B"], np.zeros((len(valid), 2048), np.float32), w)
        nc = tc["X"].sum() / tc["R"].sum()
        line.append(f"{bn}: {nb:+.3f} | {nc:+.3f}")
    print(f"  {s:9s} " + "   ".join(line))
    line = []
    for sn, sm in seasons.items():
        tb = stats.binary_terms(f["pA_hi"][sm], f["pB_hi"][sm], np.zeros((sm.sum(), 2048), np.float32), wall)
        tl = stats.binary_terms(f["pA_lo"][sm], f["pB_lo"][sm], np.zeros((sm.sum(), 2048), np.float32), wall)
        nb = (tb["X"].sum() + tl["X"].sum()) / (tb["R"].sum() + tl["R"].sum())
        line.append(f"{sn}: {nb:+.3f}")
    print(f"  {'':9s} " + "   ".join(line))
    del f

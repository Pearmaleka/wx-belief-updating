"""Exploratory: naive vs split-half excess movement as the ensemble is subsampled (real members, T850 2020)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wxb import data, stats  # noqa: E402

systems = sys.argv[1:] or ["ngcm_ens", "gencast", "ifs_ens"]
lat = np.linspace(-87.1875, 87.1875, 32)
rng = np.random.default_rng(3)
res = {}
for s in systems:
    arr = np.load(data.DATA / f"members_{s}_2020_temperature850" / "members.npy", mmap_mode="r")
    n_init, n_lead, K = arr.shape[:3]
    nanc = np.isnan(np.asarray(arr[:, :, :, 0, 0], dtype=np.float32)).any(-1)
    keep = ~stats.to_streams(nanc[..., None].astype(np.float32), n_lead)[..., 0].any(1)
    sizes = [k for k in (8, 16, 24, 32, 48, K) if k <= K]
    acc = {k: dict(Xn=0.0, Rn=0.0, Xs=0.0, Rs=0.0) for k in sizes}
    subsets = {k: np.sort(rng.permutation(K)[:k]) for k in sizes}
    for l0 in range(0, 32, 8):
        zc = np.asarray(arr[:, :, :, :, l0:l0 + 8]).reshape(n_init, n_lead, K, -1)
        w = np.cos(np.deg2rad(np.broadcast_to(lat[l0:l0 + 8], (64, 8)).reshape(-1)))
        for k, sub in subsets.items():
            z = zc[:, :, sub].astype(np.float32)
            for sgn in (1, -1):
                e = (sgn * z > 1.0)
                p = stats.to_streams(e.mean(2), n_lead)[keep]
                a = stats.to_streams(e[:, :, : k // 2].mean(2), n_lead)[keep]
                b = stats.to_streams(e[:, :, k // 2:].mean(2), n_lead)[keep]
                d = p[:, :-1] - p[:, 1:]
                u = p * (1 - p)
                acc[k]["Xn"] += ((d * d - (u[:, 1:] - u[:, :-1])) @ w).sum()
                acc[k]["Rn"] += ((u[:, 1:] - u[:, :-1]) @ w).sum()
                t = stats.binary_terms(a, b, np.zeros(a.shape[::2], np.float32), w)
                acc[k]["Xs"] += t["X"].sum()
                acc[k]["Rs"] += t["R"].sum()
        del zc
    res[s] = {k: dict(naive=v["Xn"] / v["Rn"], split_half=v["Xs"] / v["Rs"]) for k, v in acc.items()}
    print(s, {k: (round(v["naive"], 3), round(v["split_half"], 3)) for k, v in res[s].items()}, flush=True)
(ROOT / "results" / "ensemble_size_temperature850_2020.json").write_text(json.dumps(res, indent=1))

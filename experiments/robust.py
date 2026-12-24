"""Robustness from stored members: other ensemble splits and other event thresholds.

Internal-step NEM only (truth-free). Works in latitude chunks to stay within memory.
python experiments/robust.py [tag] [year] [systems...]
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wxb import data, stats  # noqa: E402

tag, year = (sys.argv[1], int(sys.argv[2])) if len(sys.argv) > 2 else ("temperature850", 2020)
systems = sys.argv[3:] or ["ngcm_ens", "gencast", "ifs_ens"]
lat = np.linspace(-87.1875, 87.1875, 32)
rng = np.random.default_rng(7)
res = {}
for s in systems:
    d = data.DATA / f"members_{s}_{year}_{tag}"
    arr = np.load(d / "members.npy", mmap_mode="r")
    n_init, n_lead, K = arr.shape[:3]
    nanc = np.isnan(np.asarray(arr[:, :, :, 0, 0], dtype=np.float32)).any(-1)  # (n_init, n_lead)
    bad = stats.to_streams(nanc[..., None].astype(np.float32), n_lead)[..., 0].any(1)
    keep = ~bad
    splits = {"block": (np.arange(K // 2), np.arange(K // 2, K)),
              "interleaved": (np.arange(0, K, 2), np.arange(1, K, 2))}
    if s == "fgn":
        splits["block"] = (np.array([i for i in range(K) if i % 16 < 8]),
                           np.array([i for i in range(K) if i % 16 >= 8]))
        splits["interleaved"] = splits["block"]
    for r in range(4):
        p = rng.permutation(K)
        if s == "fgn":  # keep 8 per model in each half
            p = np.concatenate([16 * m + rng.permutation(16) for m in range(K // 16)])
            q = p.reshape(-1, 16)
            splits[f"random{r}"] = (np.sort(q[:, :8].ravel()), np.sort(q[:, 8:].ravel()))
        else:
            splits[f"random{r}"] = (np.sort(p[: K // 2]), np.sort(p[K // 2:]))
    configs = [(k, ia, ib, 1.0) for k, (ia, ib) in splits.items()]
    configs += [("block_thr1.5", *splits["block"], 1.5), ("block_thr2.0", *splits["block"], 2.0)]
    acc = {c[0]: dict(Xb=0.0, Rb=0.0, Xc=0.0, Rc=0.0) for c in configs}
    for l0 in range(0, 32, 8):
        zc = np.asarray(arr[:, :, :, :, l0:l0 + 8]).reshape(n_init, n_lead, K, -1)
        w = np.cos(np.deg2rad(np.broadcast_to(lat[l0:l0 + 8], (64, 8)).reshape(-1))).astype(np.float64)
        for name, ia, ib, thr in configs:
            f = data.fields_from_members(zc, ia, ib, thr)
            st = {k: stats.to_streams(v, n_lead)[keep] for k, v in f.items()}
            zero = np.zeros(st["mA"].shape[::2], np.float32)
            for ev in ("hi", "lo"):
                t = stats.binary_terms(st[f"pA_{ev}"], st[f"pB_{ev}"], zero, w)
                acc[name]["Xb"] += t["X"].sum()
                acc[name]["Rb"] += t["R"].sum()
            if thr == 1.0:
                t = stats.continuous_terms(st["mA"], st["mB"], st["s2A"], st["s2B"], zero, w)
                acc[name]["Xc"] += t["X"].sum()
                acc[name]["Rc"] += t["R"].sum()
        del zc
        print(f"  {s}: lat chunk {l0} done", flush=True)
    out = {k: dict(nem_bin=v["Xb"] / v["Rb"], nem_cont=(v["Xc"] / v["Rc"]) if v["Rc"] else None)
           for k, v in acc.items()}
    res[s] = out
    print(f"== {s} (K={K}, streams kept {keep.sum()})")
    for k, v in out.items():
        c = f"{v['nem_cont']:+.3f}" if v["nem_cont"] is not None else "   -  "
        print(f"   {k:14s} binary {v['nem_bin']:+.3f}   continuous {c}")
outf = ROOT / "results" / f"robust_{tag}_{year}.json"
old = json.loads(outf.read_text()) if outf.exists() else {}
old.update(res)
outf.write_text(json.dumps(old, indent=1))

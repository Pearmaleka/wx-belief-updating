"""Analyse the GPU runs of gpu/run_neuralgcm_kappa.py: excess movement, CG slope and skill per kappa.

python experiments/kappa_analysis.py --runs path/to/ngcm_kappa --var temperature850
Each run directory holds <kappa>/<YYYYMMDD>.npz with x of shape (member, lead 0..15, var, 64, 32).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wxb import data, stats  # noqa: E402

VARS = {"temperature850": ("temperature", 850, 0), "geopotential500": ("geopotential", 500, 1)}


def load_runs(d: Path, vi: int):
    files = sorted(d.glob("*.npz"))
    inits = np.array([np.datetime64(f"{f.stem[:4]}-{f.stem[4:6]}-{f.stem[6:]}T00", "ns") for f in files])
    full = np.arange(inits[0], inits[-1] + np.timedelta64(1, "D"), np.timedelta64(1, "D")).astype("datetime64[ns]")
    x0 = np.load(files[0])["x"]
    K, L = x0.shape[0], x0.shape[1] - 1
    arr = np.full((len(full), L, K, 64, 32), np.nan, np.float32)
    pos = {t: i for i, t in enumerate(full)}
    for f, t in zip(files, inits, strict=True):
        arr[pos[t]] = np.moveaxis(np.load(f)["x"][:, 1:, vi].astype(np.float32), 1, 0)  # (lead, member, lon, lat)
    return full, arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--var", default="temperature850", choices=list(VARS))
    ap.add_argument("--B", type=int, default=500)
    a = ap.parse_args()
    var, level, vi = VARS[a.var]
    mu, sd = data.climatology(var, level)
    lat = np.linspace(-87.1875, 87.1875, 32)
    w = np.cos(np.deg2rad(np.broadcast_to(lat, (64, 32)).reshape(-1)))
    out, terms = {}, {}
    for kd in sorted(Path(a.runs).iterdir(), key=lambda p: float(p.name)):
        inits, x = load_runs(kd, vi)
        n_init, L, K = x.shape[:3]
        valid_lead = inits[:, None] + (np.arange(1, L + 1) * np.timedelta64(1, "D"))[None]
        z = np.empty_like(x)
        for j in range(L):
            z[:, j] = data.standardize(x[:, j], valid_lead[:, j], mu, sd)
        f = data.fields_from_members(z.reshape(n_init, L, K, -1), np.arange(K // 2), np.arange(K // 2, K))
        st = {k: stats.to_streams(v, L, per_day=1) for k, v in f.items()}
        valid = inits[L - 1:] + np.timedelta64(1, "D")
        ok = np.isfinite(st["mA"]).all(axis=(1, 2))
        st = {k: v[ok] for k, v in st.items()}
        valid = valid[ok]
        tt, y = data.truth(var, level, str(valid[0]), str(valid[-1]), mu, sd)
        ti = np.searchsorted(tt, valid)
        y = y[ti].reshape(len(valid), -1)
        o_hi, o_lo = (y > data.THRESH).astype(np.float32), (y < -data.THRESH).astype(np.float32)
        hi = stats.binary_terms(st["pA_hi"], st["pB_hi"], o_hi, w)
        lo = stats.binary_terms(st["pA_lo"], st["pB_lo"], o_lo, w)
        pooled = {k: hi[k] + lo[k] for k in hi}
        cont = stats.continuous_terms(st["mA"], st["mB"], st["s2A"], st["s2B"], y, w)
        terms[kd.name] = dict(pooled=pooled, cont=cont, valid=valid)
        r = {k: stats.summarize(t) for k, t in (("pooled", pooled), ("cont", cont))}
        # skill: infinite-ensemble Brier (pooled events) and ensemble-mean MSE, leads 1-15
        out[kd.name] = dict(n_valid=int(len(valid)), K=int(K),
                            nem_bin=float(r["pooled"]["nem_int"]), nem_cont=float(r["cont"]["nem_int"]),
                            beta_cont=r["cont"]["beta"].tolist(),
                            brier=(pooled["BS"].sum(0) / pooled["N"].sum()).tolist(),
                            mse=(cont["BS"].sum(0) / cont["N"].sum()).tolist())
    # paired bootstrap over 14-day blocks of common valid days
    keys = list(terms)
    common = terms[keys[0]]["valid"]
    for k in keys[1:]:
        common = np.intersect1d(common, terms[k]["valid"])
    blocks = stats.blocks_from_valid(common, 14)
    rng = np.random.default_rng(0)
    ub = np.unique(blocks)
    mem = [np.where(blocks == b)[0] for b in ub]
    idx_of = {k: np.searchsorted(terms[k]["valid"], common) for k in keys}
    boots = {k: [] for k in keys}
    for _ in range(a.B):
        pick = np.concatenate([mem[i] for i in rng.integers(0, len(ub), len(ub))])
        for k in keys:
            t = terms[k]
            ii = idx_of[k][pick]
            boots[k].append([stats.summarize(t["pooled"], ii)["nem_int"], stats.summarize(t["cont"], ii)["nem_int"],
                             t["pooled"]["BS"][ii].sum() / t["pooled"]["N"][ii].sum(),
                             t["cont"]["BS"][ii].sum() / t["cont"]["N"][ii].sum()])
    base = keys[0]
    for k in keys:
        b = np.array(boots[k])
        out[k]["nem_bin_ci"] = np.percentile(b[:, 0], [2.5, 97.5]).tolist()
        out[k]["nem_cont_ci"] = np.percentile(b[:, 1], [2.5, 97.5]).tolist()
        if k != base:
            b0 = np.array(boots[base])
            out[k]["brier_change_vs_base"] = np.percentile(b[:, 2] / b0[:, 2] - 1, [2.5, 50, 97.5]).tolist()
            out[k]["mse_change_vs_base"] = np.percentile(b[:, 3] / b0[:, 3] - 1, [2.5, 50, 97.5]).tolist()
    for k, v in out.items():
        print(f"kappa {k}: NEM binary {v['nem_bin']:+.3f} {np.round(v['nem_bin_ci'], 3)}  continuous {v['nem_cont']:+.3f}"
              f" {np.round(v['nem_cont_ci'], 3)}  n={v['n_valid']}")
        if "brier_change_vs_base" in v:
            print(f"   Brier change vs kappa {base}: {np.round(np.array(v['brier_change_vs_base']) * 100, 2)} %;"
                  f" MSE change {np.round(np.array(v['mse_change_vs_base']) * 100, 2)} %")
    (ROOT / "results" / f"kappa_{a.var}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

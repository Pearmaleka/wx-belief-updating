"""Where does our kappa = 1 run lose short-lead skill against WeatherBench2's NeuralGCM ENS?

Both are NeuralGCM stochastic 1.4 deg ensembles started from ERA5 at 00z (ours from gpu/run_neuralgcm_kappa.py, 16
members; WB2's 50 members). Per lead, in the standardized anomalies of experiments/kappa_analysis.py (64x32 grid):
  - the MSE of each ensemble mean against ERA5, split-half (y - mA)(y - mB), so the ensemble size drops out;
  - the part of it that is a time-mean error map (bias), and the MSE by latitude band;
  - the squared distance between the two ensemble means, split-half (oA - wA)(oB - wB), and its time-mean part;
  - mean differences in physical units (K, m) over the globe and the tropics, and the ensemble spread.
A difference at lead 0 points at how the forecasts start (initial fields or their processing); one that appears only
after lead 0 points at the forecast itself (forcings, model code, numerics).

On the GPU cluster, where the run outputs are:
  python experiments/wb2_gap.py --runs ~/ngcm_kappa/1 --var geopotential500
WB2 side alone, in 12 h steps:
  python experiments/wb2_gap.py --wb2-only --var geopotential500
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wxb import data  # noqa: E402

# name -> (WB2 variable, level, index in the run files, divisor to physical units, unit)
VARS = {"temperature850": ("temperature", 850, 0, 1.0, "K"),
        "geopotential500": ("geopotential", 500, 1, 9.80665, "m")}
LAT = np.linspace(-87.1875, 87.1875, 32)
W2 = np.broadcast_to(np.cos(np.deg2rad(LAT)), (64, 32))
BANDS = {"tropics": np.abs(LAT) <= 20, "nh": LAT > 20, "sh": LAT < -20}
HOUR = np.timedelta64(1, "h")


def wmean(a: np.ndarray, band: str | None = None) -> np.ndarray:
    """Area-weighted mean over the trailing (lon, lat) axes, over the globe or one latitude band."""
    w = W2 if band is None else W2 * BANDS[band][None, :]
    return (a * w).sum((-2, -1)) / w.sum()


def halves(z: np.ndarray):
    """Means of the first and second half of the members, axis -3 of (..., K, 64, 32)."""
    k = z.shape[-3] // 2
    return z[..., :k, :, :].mean(-3), z[..., k:2 * k, :, :].mean(-3)


def load_ours(folder: Path, vi: int, inits: np.ndarray, L: int):
    """Leads 0..L of <folder>/<YYYYMMDD>.npz, (n_init, L + 1, K, 64, 32) in the file's units; missing inits dropped."""
    keep, xs = [], []
    for t in inits:
        f = folder / f"{str(t)[:10].replace('-', '')}.npz"
        if not f.exists():
            continue
        x = np.load(f)["x"]
        if x.shape[1] < L + 1:
            continue
        xs.append(np.moveaxis(x[:, :L + 1, vi].astype(np.float32), 1, 0))  # (lead, member, lon, lat)
        keep.append(t)
    if not xs:
        raise SystemExit(f"no run file with {L + 1} leads in {folder}")
    return np.array(keep, dtype="datetime64[ns]"), np.stack(xs)


def load_wb2(var: str, level: int, inits: np.ndarray, leads_h, members: slice, threads: int = 8) -> np.ndarray:
    """WB2 NeuralGCM ENS members at the given inits and lead hours, (n_init, n_lead, K, 64, 32) in physical units."""
    ds = data.open_store(data.SYSTEMS["ngcm_ens"]["path"])
    da = ds[var].sel(level=level)
    lh, it = data.lead_hours(ds), ds.time.values
    ti = np.searchsorted(it, inits)
    assert (ti < len(it)).all() and (it[np.minimum(ti, len(it) - 1)] == inits).all(), "WB2 store lacks some inits"
    li = [int(np.where(lh == h)[0][0]) for h in leads_h]

    def one(j):
        x = da.isel(time=ti, prediction_timedelta=li[j]).transpose("time", "realization", "longitude", "latitude")
        return j, x.values[:, members].astype(np.float32)

    with ThreadPoolExecutor(threads) as ex:
        parts = dict(ex.map(one, range(len(li))))
    return np.stack([parts[j] for j in range(len(li))], axis=1)


def lead_stats(y, zo, xo, zw, xw, scale) -> dict:
    """Statistics at one lead; y (n, 64, 32) truth anomalies, z* (n, K, 64, 32) anomalies, x* the same in raw units."""
    out = {}
    for name, z in (("ours", zo), ("wb2", zw)):
        if z is None:
            continue
        a, b = halves(z)
        m = 0.5 * (a + b)
        out[f"mse_{name}"] = float(wmean((y - a) * (y - b)).mean())
        out[f"bias2_{name}"] = float(wmean((m - y).mean(0) ** 2))
        for band in BANDS:
            out[f"mse_{name}_{band}"] = float(wmean((y - a) * (y - b), band).mean())
        out[f"spread_{name}"] = float(wmean(z.var(1, ddof=1)).mean())
    if zo is not None and zw is not None:
        oa, ob = halves(zo)
        wa, wb = halves(zw)
        d = 0.5 * (oa + ob) - 0.5 * (wa + wb)
        out["dist"] = float(wmean((oa - wa) * (ob - wb)).mean())
        out["dist_bias2"] = float(wmean(d.mean(0) ** 2))
        for band in BANDS:
            out[f"dist_{band}"] = float(wmean((oa - wa) * (ob - wb), band).mean())
        raw = (xo.mean(1) - xw.mean(1)) / scale  # (n, 64, 32), physical units
        out["diff_mean_global"] = float(wmean(raw).mean())
        out["diff_mean_tropics"] = float(wmean(raw, "tropics").mean())
        out["diff_rms_timemean_map"] = float(np.sqrt(wmean(raw.mean(0) ** 2)))
        out["diff_rms"] = float(np.sqrt(wmean(raw ** 2).mean()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=None, help="one run folder of <YYYYMMDD>.npz files, e.g. ~/ngcm_kappa/1")
    ap.add_argument("--var", default="geopotential500", choices=list(VARS))
    ap.add_argument("--wb2-only", action="store_true", help="WB2 alone, leads 0..--wb2-hours in 12 h steps")
    ap.add_argument("--wb2-hours", type=int, default=120)
    ap.add_argument("--wb2-members", default="0:50", help="members of WB2 to use, as start:stop")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="2020-03-31")
    ap.add_argument("--lead-days", type=int, default=5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    var, level, vi, scale, unit = VARS[a.var]
    mu, sd = data.climatology(var, level)
    inits = np.arange(np.datetime64(a.start), np.datetime64(a.end) + np.timedelta64(1, "D"),
                      np.timedelta64(1, "D")).astype("datetime64[ns]")
    lo, hi = (int(s) for s in a.wb2_members.split(":"))
    members = slice(lo, hi)
    if a.wb2_only:
        leads_h = list(range(0, a.wb2_hours + 1, 12))
        xo = None
    else:
        leads_h = [24 * k for k in range(a.lead_days + 1)]
        inits, xo = load_ours(Path(a.runs).expanduser(), vi, inits, a.lead_days)
    xw = load_wb2(var, level, inits, leads_h, members)
    valid_all = (inits[:, None] + np.array(leads_h) * HOUR).reshape(-1)
    tt, yy = data.truth(var, level, str(valid_all.min())[:13], str(valid_all.max())[:13], mu, sd)
    res = dict(var=a.var, unit=unit, inits=f"{str(inits[0])[:10]}..{str(inits[-1])[:10]}", n_init=int(len(inits)),
               wb2_members=a.wb2_members, K_ours=None if xo is None else int(xo.shape[2]), leads_h=leads_h, by_lead=[])
    print(f"{a.var}: {len(inits)} inits {res['inits']}, WB2 members {a.wb2_members}"
          + ("" if xo is None else f", ours K={xo.shape[2]} from {a.runs}"), flush=True)
    for j, h in enumerate(leads_h):
        v = inits + h * HOUR
        ti = np.searchsorted(tt, v)
        assert (tt[ti] == v).all()
        y = yy[ti]
        zw = data.standardize(xw[:, j], v, mu, sd)
        zo = None if xo is None else data.standardize(xo[:, j], v, mu, sd)
        s = lead_stats(y, zo, None if xo is None else xo[:, j], zw, xw[:, j], scale)
        s["lead_h"] = h
        res["by_lead"].append(s)
        line = f"  {h:4d}h  WB2 MSE {s['mse_wb2']:.4f} (bias2 {s['bias2_wb2']:.4f}, spread {s['spread_wb2']:.4f})"
        if zo is not None:
            line += (f" | ours {s['mse_ours']:.4f} (bias2 {s['bias2_ours']:.4f}, spread {s['spread_ours']:.4f})"
                     f" | ours-WB2 dist {s['dist']:.4f} (time-mean part {s['dist_bias2']:.4f};"
                     f" tropics {s['dist_tropics']:.4f}, NH {s['dist_nh']:.4f}, SH {s['dist_sh']:.4f})"
                     f" | mean diff {s['diff_mean_global']:+.3f} {unit} (tropics {s['diff_mean_tropics']:+.3f}),"
                     f" rms of time-mean diff {s['diff_rms_timemean_map']:.3f}, rms diff {s['diff_rms']:.3f}")
        print(line, flush=True)
    out = Path(a.out) if a.out else ROOT / "results" / f"wb2_gap_{a.var}{'_wb2only' if a.wb2_only else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()

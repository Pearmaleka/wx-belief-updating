"""Exploratory: revision tests for deterministic forecasts (T850 2020, 24 h steps, leads 1-10 days).

For a conditional-mean forecaster m_j (j = lead in days), revisions d_j = m_j - m_{j+1} are
martingale differences, so
  truth-free:  E[d_j^2] = E[m_j^2] - E[m_{j+1}^2]  (forecast variance grows by the squared revision)
               E[d_j d_{j+1}] = 0                   (revision autocorrelation rho)
  with truth:  E[(y - m_j) d_j] = 0                 (CG slope beta)
Excess revision = sum d^2 / sum(m_j^2 - m_{j+1}^2) - 1 is the deterministic analogue of NEM.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT", "false")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wxb import data, stats  # noqa: E402

R = data.ROOT
MODELS = {
    "hres": (R + "hres/2016-2022-0012-64x32_equiangular_conservative.zarr", "hres_t0"),
    "pangu": (R + "pangu/2018-2022_0012_64x32_equiangular_conservative.zarr", "era5"),
    "fuxi": (R + "fuxi/2020-64x32_equiangular_conservative.zarr", "era5"),
    "neuralgcm_det": (R + "neuralgcm_deterministic/2020-64x32_equiangular_conservative.zarr", "era5"),
    "keisler": (R + "keisler/2020-64x32_equiangular_conservative.zarr", "era5"),
}
NL = 10


def extract(path, var="temperature", level=850, year=2020):
    ds = data.open_store(path)
    da = ds[var].isel(level=int(np.where(ds["level"].values == level)[0][0]))
    times = ds.time.values
    hrs = (times - times.astype("datetime64[D]")).astype("timedelta64[h]").astype(int)
    sel = np.where((times >= np.datetime64(f"{year}-01-01")) & (times < np.datetime64(f"{year + 1}-01-01"))
                   & np.isin(hrs, [0, 12]))[0]
    lh = data.lead_hours(ds)
    li = [int(np.where(lh == 24 * (j + 1))[0][0]) for j in range(NL)]
    x = da.isel(time=slice(sel[0], sel[-1] + 1), prediction_timedelta=li).transpose(
        "time", "prediction_timedelta", "longitude", "latitude").values
    x = x[sel - sel[0]]
    return times[sel], x


def main():
    mu, sd = data.climatology("temperature", 850)
    lat = np.linspace(-87.1875, 87.1875, 32)
    w = np.cos(np.deg2rad(np.broadcast_to(lat, (64, 32)).reshape(-1)))
    res = {}
    for name, (path, truth_src) in MODELS.items():
        f = data.DATA / f"det_{name}_2020_temperature850.npz"
        if f.exists():
            zz = np.load(f)
            init, x = zz["init"], zz["x"]
        else:
            init, x = extract(path)
            np.savez(f, init=init, x=x)
        # complete 12-hourly init grid for 2020 (missing inits -> NaN)
        grid = np.arange(np.datetime64("2020-01-01T00"), np.datetime64("2021-01-01T00"), np.timedelta64(12, "h"))
        full = np.full((len(grid), NL, 64, 32), np.nan, np.float32)
        full[np.searchsorted(grid, init.astype("datetime64[h]"))] = x
        valid_lead = grid[:, None] + (np.arange(1, NL + 1) * np.timedelta64(24, "h"))[None]
        z = np.empty_like(full)
        for j in range(NL):
            z[:, j] = data.standardize(full[:, j], valid_lead[:, j].astype("datetime64[ns]"), mu, sd)
        m = stats.to_streams(z.reshape(len(grid), NL, -1), NL)
        valid = grid[2 * NL - 2:][: m.shape[0]] + np.timedelta64(24, "h")
        ok = np.isfinite(m).all(axis=(1, 2))
        m, valid = m[ok], valid[ok].astype("datetime64[ns]")
        tt, y = data.truth("temperature", 850, str(valid[0]), str(valid[-1]), mu, sd, truth_src)
        have = np.isin(valid, tt)
        m, valid = m[have], valid[have]
        y = y[np.searchsorted(tt, valid)].reshape(len(valid), -1)
        d = m[:, :-1] - m[:, 1:]
        move = (d * d) @ w
        grow = (m[:, :-1] ** 2 - m[:, 1:] ** 2) @ w
        cg = ((y[:, None, :] - m[:, :-1]) * d) @ w
        q = (d[:, :-1] * d[:, 1:]) @ w
        blocks = stats.blocks_from_valid(valid, 14)
        ub = np.unique(blocks)
        mem = [np.where(blocks == k)[0] for k in ub]
        rng = np.random.default_rng(0)
        bx, bb = [], []
        for _ in range(500):
            i = np.concatenate([mem[k] for k in rng.integers(0, len(ub), len(ub))])
            bx.append(move[i].sum() / grow[i].sum() - 1)
            bb.append(cg[i].sum() / move[i].sum())
        r = dict(n_valid=int(len(valid)), truth=truth_src,
                 excess_revision=float(move.sum() / grow.sum() - 1), excess_ci=np.percentile(bx, [2.5, 97.5]).tolist(),
                 excess_by_lead=(move.sum(0) / grow.sum(0) - 1).tolist(),
                 beta_pooled=float(cg.sum() / move.sum()), beta_ci=np.percentile(bb, [2.5, 97.5]).tolist(),
                 beta_by_lead=(cg.sum(0) / move.sum(0)).tolist(),
                 rho_by_lead=(q.sum(0) / np.sqrt(move.sum(0)[:-1] * move.sum(0)[1:])).tolist())
        res[name] = r
        np.set_printoptions(precision=3, suppress=True)
        print(f"{name:14s} n={r['n_valid']} excess revision {r['excess_revision']:+.3f} {np.round(r['excess_ci'], 3)}"
              f"  beta {r['beta_pooled']:+.3f} {np.round(r['beta_ci'], 3)}", flush=True)
        print("     beta by lead", np.array(r["beta_by_lead"]), " rho", np.array(r["rho_by_lead"]), flush=True)
    (ROOT / "results" / "deterministic_temperature850_2020.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

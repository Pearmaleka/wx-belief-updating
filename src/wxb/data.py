"""Reading WeatherBench2 ensemble forecasts and ERA5 at 64x32 (5.625 degrees).

Everything is reduced on the fly to per-member event indicators and
per-half ensemble moments, so the raw ensembles never sit on disk.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

os.environ.setdefault("GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT", "false")

import xarray as xr  # noqa: E402

SO = {"token": "anon"}
ROOT = "gs://weatherbench2/datasets/"
SYSTEMS = {
    "ifs_ens": dict(path=ROOT + "ifs_ens/2018-2022-64x32_equiangular_conservative.zarr", member="number"),
    "gencast": dict(path=ROOT + "gencast/2020-64x32_equiangular_conservative.zarr", member="sample"),
    "ngcm_ens": dict(path=ROOT + "neuralgcm_ens/2020-64x32_equiangular_conservative.zarr", member="realization"),
    # FGN: 4 models x 16 samples in store order; each half takes 8 samples from every model.
    "fgn": dict(path=ROOT + "fgn/2022-64x32_equiangular_conservative.zarr", member="sample", groups=16),
}
ERA5 = ROOT + "era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr"
HRES_T0 = ROOT + "hres_t0/2016-2022-6h-64x32_equiangular_conservative.zarr"
TRUTHS = {"era5": ERA5, "hres_t0": HRES_T0}
CLIM = ROOT + "era5-hourly-climatology/1990-2017_6h_64x32_equiangular_conservative.zarr"
DATA = Path(__file__).resolve().parents[2] / "data"
THRESH = 1.0  # events: standardized anomaly above +1 or below -1


def open_store(path: str) -> xr.Dataset:
    return xr.open_zarr(path, storage_options=SO, chunks=None)


def lead_hours(ds: xr.Dataset) -> np.ndarray:
    v = ds["prediction_timedelta"].values
    if np.issubdtype(v.dtype, np.timedelta64):
        return (v / np.timedelta64(1, "h")).astype(int)
    return v.astype(int)


def doy_hour(times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = xr.DataArray(times)
    return t.dt.dayofyear.values, t.dt.hour.values


def climatology(var: str, level: int | None, window: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """Mean from the WB2 1990-2017 climatology; std from ERA5 1990-2017 anomalies.

    Returns mu, sd with shape (366, 4, 64, 32): day of year, hour (0, 6, 12, 18).
    The std pools a +-`window` day circular window, separately per hour.
    """
    tag = f"{var}{level or ''}"
    f = DATA / f"clim_{tag}.npz"
    if f.exists():
        z = np.load(f)
        return z["mu"], z["sd"]
    clim = open_store(CLIM)[var]
    if level is not None:
        clim = clim.sel(level=level)
    mu = clim.transpose("dayofyear", "hour", "longitude", "latitude").values.astype(np.float64)
    era = open_store(ERA5)[var]
    if level is not None:
        era = era.sel(level=level)
    times = era.time.values
    idx = np.where((times >= np.datetime64("1990-01-01")) & (times < np.datetime64("2018-01-01")))[0]
    s = np.zeros_like(mu)
    n = np.zeros(mu.shape[:2])
    step = 400
    t0 = time.time()
    for k in range(idx[0], idx[-1] + 1, step):
        sl = slice(k, min(k + step, idx[-1] + 1))
        x = era.isel(time=sl).transpose("time", "longitude", "latitude").values.astype(np.float64)
        d, h = doy_hour(times[sl])
        hi = h // 6
        a = x - mu[d - 1, hi]
        np.add.at(s, (d - 1, hi), a**2)
        np.add.at(n, (d - 1, hi), 1)
        if (k - idx[0]) // step % 10 == 0:
            print(f"  clim {tag}: {times[sl][0]} ({time.time() - t0:.0f}s)", flush=True)
    sd = np.empty_like(mu)
    for d in range(366):
        w = [(d + j) % 366 for j in range(-window, window + 1)]
        sd[d] = np.sqrt(s[w].sum(0) / n[w].sum(0)[:, None, None])
    DATA.mkdir(exist_ok=True)
    np.savez(f, mu=mu.astype(np.float32), sd=sd.astype(np.float32))
    return mu.astype(np.float32), sd.astype(np.float32)


def standardize(x: np.ndarray, times: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """x has leading time axis matching `times` (valid times); trailing (64, 32)."""
    d, h = doy_hour(times)
    shape = (len(times),) + (1,) * (x.ndim - 3) + x.shape[-2:]
    m = mu[d - 1, h // 6].reshape(shape)
    s = sd[d - 1, h // 6].reshape(shape)
    return (x - m) / s


def truth(var: str, level: int | None, start: str, end: str, mu, sd, source: str = "era5"):
    """Standardized verifying analysis (ERA5 or HRES t0) at 00z and 12z between start and end (inclusive)."""
    era = open_store(TRUTHS[source])[var]
    if level is not None:
        era = era.sel(level=level)
    era = era.sel(time=slice(start, end))
    times = era.time.values
    keep = np.isin(xr.DataArray(times).dt.hour.values, [0, 12])
    x = era.transpose("time", "longitude", "latitude").values[keep]
    return times[keep], standardize(x, times[keep], mu, sd).astype(np.float32)


FIELDS = ["pA_hi", "pB_hi", "pA_lo", "pB_lo", "mA", "mB", "s2A", "s2B"]


def extract_members(system: str, var: str, level: int | None, year: int, leads_h, out: Path, threads: int = 6):
    """Standardized anomalies of every member, float16: (n_init, n_lead, K, 64, 32).

    Lets later analyses choose any event threshold or any split of the ensemble.
    """
    spec = SYSTEMS[system]
    ds = open_store(spec["path"])
    mem = spec["member"]
    da = ds[var]
    if level is not None:
        da = da.isel(level=int(np.where(ds["level"].values == level)[0][0]))
    times = ds.time.values
    hrs = xr.DataArray(times).dt.hour.values
    sel = np.where((times >= np.datetime64(f"{year}-01-01")) & (times < np.datetime64(f"{year + 1}-01-01"))
                   & np.isin(hrs, [0, 12]))[0]
    lh = lead_hours(ds)
    li = [int(np.where(lh == L)[0][0]) for L in leads_h]
    K = ds.sizes[mem]
    mu, sd = climatology(var, level)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "members.npy"
    arr = np.lib.format.open_memmap(f, mode="r+" if f.exists() else "w+", dtype=np.float16,
                                    shape=(len(sel), len(li), K, 64, 32))
    np.save(out / "init_times.npy", times[sel])
    np.save(out / "leads_h.npy", np.array(list(leads_h)))
    done_f = out / "done.txt"
    done = set(done_f.read_text().split()) if done_f.exists() else set()
    tchunk = da.encoding.get("chunks")
    tc = tchunk[da.dims.index("time")] if tchunk else 4
    sel_set = set(int(i) for i in sel)
    pos = {int(i): j for j, i in enumerate(sel)}
    groups = [[i for i in range(t0, min(t0 + tc, len(times))) if i in sel_set] for t0 in range(0, len(times), tc)]
    groups = [g for g in groups if g]
    t_start = time.time()

    def work(g, j, L):
        x = da.isel(time=slice(g[0], g[-1] + 1), prediction_timedelta=li[j])
        x = x.transpose("time", mem, "longitude", "latitude").values
        valid = times[g[0]:g[-1] + 1] + np.timedelta64(int(L), "h")
        return g, j, standardize(x, valid, mu, sd).astype(np.float16)

    for n, g in enumerate(groups):
        if str(g[0]) in done:
            continue
        with ThreadPoolExecutor(threads) as ex:
            for fu in [ex.submit(work, g, j, L) for j, L in enumerate(leads_h)]:
                gg, j, z = fu.result()
                rows = [pos[i] for i in range(gg[0], gg[-1] + 1) if i in pos]
                keep = [i - gg[0] for i in range(gg[0], gg[-1] + 1) if i in pos]
                arr[rows, j] = z[keep]
        arr.flush()
        done.add(str(g[0]))
        done_f.write_text("\n".join(sorted(done, key=int)))
        if n % 20 == 0:
            print(f"{system} members: group {n + 1}/{len(groups)} ({time.time() - t_start:.0f}s)", flush=True)
    (out / "COMPLETE").write_text(f"K={K}\n")


def fields_from_members(z: np.ndarray, ia, ib, thr: float = THRESH) -> dict:
    """Half-ensemble fields from member anomalies z (..., K, G) for a given split and threshold."""
    za = z[..., ia, :].astype(np.float32)
    zb = z[..., ib, :].astype(np.float32)
    ax = -2
    return dict(pA_hi=(za > thr).mean(ax), pB_hi=(zb > thr).mean(ax),
                pA_lo=(za < -thr).mean(ax), pB_lo=(zb < -thr).mean(ax),
                mA=za.mean(ax), mB=zb.mean(ax), s2A=za.var(ax), s2B=zb.var(ax))


def extract(system: str, var: str, level: int | None, year: int, leads_h, out: Path, threads: int = 6):
    """Per init (00z/12z of `year`) and lead: half-ensemble event frequencies and moments.

    Halves: members [0, K//2) and [K//2, K) in store order (members are exchangeable;
    see notes/preregistration.md for the structure check).
    """
    spec = SYSTEMS[system]
    ds = open_store(spec["path"])
    mem = spec["member"]
    da = ds[var]
    if level is not None:
        da = da.isel(level=int(np.where(ds["level"].values == level)[0][0]))
    times = ds.time.values
    hrs = xr.DataArray(times).dt.hour.values
    sel = np.where((times >= np.datetime64(f"{year}-01-01")) & (times < np.datetime64(f"{year + 1}-01-01"))
                   & np.isin(hrs, [0, 12]))[0]
    lh = lead_hours(ds)
    li = [int(np.where(lh == L)[0][0]) for L in leads_h]
    K = ds.sizes[mem]
    half = K // 2
    grp = spec.get("groups")
    if grp:
        ia = np.array([i for i in range(K) if i % grp < grp // 2])
        ib = np.array([i for i in range(K) if i % grp >= grp // 2])
    else:
        ia, ib = np.arange(half), np.arange(half, K)
    mu, sd = climatology(var, level)
    out.mkdir(parents=True, exist_ok=True)
    shape = (len(sel), len(li), 64, 32)
    arrs = {}
    for k in FIELDS:
        f = out / f"{k}.npy"
        arrs[k] = np.lib.format.open_memmap(f, mode="r+" if f.exists() else "w+", dtype=np.float32, shape=shape)
    done_f = out / "done.txt"
    done = set(done_f.read_text().split()) if done_f.exists() else set()
    np.save(out / "init_times.npy", times[sel])
    np.save(out / "leads_h.npy", np.array(list(leads_h)))
    tchunk = da.encoding.get("chunks")
    tc = tchunk[da.dims.index("time")] if tchunk else 4
    sel_set = set(int(i) for i in sel)
    groups = []
    for t0 in range(0, len(times), tc):
        g = [i for i in range(t0, min(t0 + tc, len(times))) if i in sel_set]
        if g:
            groups.append(g)
    pos = {int(i): j for j, i in enumerate(sel)}
    t_start = time.time()

    def work(g, j, L):
        x = da.isel(time=slice(g[0], g[-1] + 1), prediction_timedelta=li[j])
        x = x.transpose("time", mem, "longitude", "latitude").values  # (nt, K, 64, 32)
        valid = times[g[0]:g[-1] + 1] + np.timedelta64(int(L), "h")
        z = standardize(x, valid, mu, sd)
        za, zb = z[:, ia], z[:, ib]
        r = dict(pA_hi=(za > THRESH).mean(1), pB_hi=(zb > THRESH).mean(1),
                 pA_lo=(za < -THRESH).mean(1), pB_lo=(zb < -THRESH).mean(1),
                 mA=za.mean(1), mB=zb.mean(1), s2A=za.var(1), s2B=zb.var(1))
        return g, j, r

    for n, g in enumerate(groups):
        key = str(g[0])
        if key in done:
            continue
        with ThreadPoolExecutor(threads) as ex:
            futs = [ex.submit(work, g, j, L) for j, L in enumerate(leads_h)]
            for fu in futs:
                gg, j, r = fu.result()
                rows = [pos[i] for i in range(gg[0], gg[-1] + 1) if i in pos]
                keep = [i - gg[0] for i in range(gg[0], gg[-1] + 1) if i in pos]
                for k in FIELDS:
                    arrs[k][rows, j] = r[k][keep]
        for k in FIELDS:
            arrs[k].flush()
        done.add(key)
        done_f.write_text("\n".join(sorted(done, key=int)))
        if n % 10 == 0:
            el = time.time() - t_start
            print(f"{system}: group {n + 1}/{len(groups)} ({el:.0f}s)", flush=True)
    (out / "COMPLETE").write_text(f"K={K} A={ia.tolist()} B={ib.tolist()}\n")

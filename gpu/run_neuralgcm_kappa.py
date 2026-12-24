"""Mechanism experiment: does scaling the analysis increment remove NeuralGCM's stickiness?

For every init t (00z), the model's own 12 h forecast from t-12h is the background b_t, and the
ERA5 analysis a_t gives the increment d_t = a_t - b_t. The ensemble is started from
b_t + kappa * d_t (kappa = 1 reproduces the standard forecast). If NeuralGCM under-reacts because
it responds too weakly to new information, kappa > 1 should push excess movement towards 0.

Saves, per init and kappa, T850 and Z500 of every member, regridded to the WeatherBench2 64x32
grid, for leads 0..15 days: out/<kappa>/<YYYYMMDD>.npz with array `x` (member, lead, var, lon, lat).

Quick speed check:   python gpu/run_neuralgcm_kappa.py --bench
Full run (example):  python gpu/run_neuralgcm_kappa.py --start 2020-01-01 --end 2020-03-31 --members 24 --kappas 1.0 1.5
Needs: pip install neuralgcm gcsfs "zarr>=3" xarray ; a GPU with jax[cuda12] for real runs.
Tested on CPU up to `encode` (data loading, regridding, increments); the unroll needs more than
8 GB of host memory to compile, so it was not run here.
"""

import argparse
import os
import pickle
import time
from pathlib import Path

os.environ.setdefault("GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT", "false")

import gcsfs  # noqa: E402
import jax  # noqa: E402
import neuralgcm  # noqa: E402
import numpy as np  # noqa: E402
import xarray  # noqa: E402
from dinosaur import horizontal_interpolation, spherical_harmonic, xarray_utils  # noqa: E402

ERA5 = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
CKPT = "gs://neuralgcm/models/v1/stochastic_1_4_deg.pkl"
SAVE = [("temperature", 850), ("geopotential", 500)]


def load_model(gcs):
    with gcs.open(CKPT, "rb") as f:
        return neuralgcm.PressureLevelModel.from_checkpoint(pickle.load(f))


_RG = {}


def era5_on_model_grid(model, gcs, times):
    """ERA5 (0.25 deg, 37 levels) regridded to the model grid, one variable at a time to limit memory."""
    full = xarray.open_zarr(gcs.get_mapper(ERA5), chunks=None)
    if "rg" not in _RG:
        grid = spherical_harmonic.Grid(
            latitude_nodes=full.sizes["latitude"], longitude_nodes=full.sizes["longitude"],
            latitude_spacing=xarray_utils.infer_latitude_spacing(full.latitude),
            longitude_offset=xarray_utils.infer_longitude_offset(full.longitude))
        _RG["rg"] = horizontal_interpolation.ConservativeRegridder(grid, model.data_coords.horizontal, skipna=True)
    rg = _RG["rg"]
    times = np.array(times, dtype="datetime64[ns]")
    parts = []
    for v in model.input_variables + model.forcing_variables:
        # forcings are shifted by 24 h as in the NeuralGCM tutorial (they are known with a delay)
        tv = times - np.timedelta64(24, "h") if v in model.forcing_variables else times
        x = full[v].sel(time=tv).compute()
        x = x.assign_coords(time=times)
        parts.append(xarray_utils.regrid(x.to_dataset(), rg))
        del x
    return xarray_utils.fill_nan_with_nearest(xarray.merge(parts))


def wb2_regridder(model):
    """Model grid -> WeatherBench2 64x32 equiangular (conservative)."""
    lon = np.arange(64) * 5.625
    lat = np.linspace(-87.1875, 87.1875, 32)
    target = spherical_harmonic.Grid(latitude_nodes=32, longitude_nodes=64, latitude_spacing="equiangular",
                                     longitude_offset=0.0)
    return horizontal_interpolation.ConservativeRegridder(model.data_coords.horizontal, target, skipna=True), lon, lat


_JIT = {}


def _compiled(model, name, steps, hours, last_only):
    """One jitted, vmapped encode+unroll per configuration, reused for every init (compiles once)."""
    key = (name, steps, hours, last_only)
    if key not in _JIT:
        def one(inputs, forcings, all_forcings, rng):
            state = model.encode(inputs, forcings, rng)
            _, pred = model.unroll(state, all_forcings, steps=steps, timedelta=np.timedelta64(hours, "h"),
                                   start_with_input=True)
            return jax.tree_util.tree_map(lambda x: x[-1], pred) if last_only else pred

        _JIT[key] = jax.jit(jax.vmap(one, in_axes=(None, None, None, 0)))
    return _JIT[key]


def ensemble(model, inputs, forcings, all_forcings, keys, days, batch):
    """Members from one initial state, in chunks of `batch` (forcings persisted from the init)."""
    run = _compiled(model, "ens", days + 1, 24, False)
    parts = [jax.device_get(run(inputs, forcings, all_forcings, keys[i:i + batch]))
             for i in range(0, len(keys), batch)]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def pick(model, preds, rg):
    out = []
    times = np.arange(preds["temperature"].shape[1]) * 24
    for i in range(preds["temperature"].shape[0]):
        member = jax.tree_util.tree_map(lambda x, i=i: x[i], preds)
        ds = model.data_to_xarray(member, times=times)
        vs = [ds[v].sel(level=lev, drop=True) for v, lev in SAVE]
        arr = xarray.concat(vs, dim="var")
        tdim = [d for d in arr.dims if d not in ("var", "longitude", "latitude")][0]
        arr = arr.transpose(tdim, "var", "longitude", "latitude")
        out.append(xarray_utils.regrid(arr, rg).values if rg is not None else arr.values)
    return np.stack(out).astype(np.float16)  # (member, lead, var, lon, lat)


def background(model, gcs, t, n=4, seed=0):
    """Mean of n 12 h forecasts from ERA5 at t-12h, as model inputs at time t."""
    prev = np.datetime64(t) - np.timedelta64(12, "h")
    ds = era5_on_model_grid(model, gcs, [prev])
    inputs = model.inputs_from_xarray(ds.isel(time=0))
    forc = model.forcings_from_xarray(ds.isel(time=0))
    all_forc = model.forcings_from_xarray(ds.head(time=1))
    keys = jax.random.split(jax.random.key(10_000 + seed), n)
    preds = jax.device_get(_compiled(model, "bg", 2, 12, True)(inputs, forc, all_forc, keys))  # the 12 h state
    return {k: np.asarray(v).mean(0) for k, v in preds.items() if k in model.input_variables}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="2020-03-31")
    ap.add_argument("--members", type=int, default=24)
    ap.add_argument("--kappas", type=float, nargs="+", default=[1.0, 1.5])
    ap.add_argument("--days", type=int, default=15)
    ap.add_argument("--out", default="ngcm_kappa")
    ap.add_argument("--batch", type=int, default=8, help="members per GPU batch; lower it if GPU memory runs out")
    ap.add_argument("--bench", action="store_true", help="1 init, 2 members, 1 day; prints timings")
    a = ap.parse_args()
    if a.bench:
        a.start = a.end = "2020-02-14"
        a.members, a.days, a.kappas = 2, 1, [1.0, 1.5]
    gcs = gcsfs.GCSFileSystem(token="anon")
    model = load_model(gcs)
    rg, _, _ = wb2_regridder(model)
    inits = np.arange(np.datetime64(a.start), np.datetime64(a.end) + np.timedelta64(1, "D"), np.timedelta64(1, "D"))
    print(f"{len(inits)} inits x {len(a.kappas)} kappas x {a.members} members x {a.days} days", flush=True)
    for t in inits:
        t = np.datetime64(t, "h")
        todo = [k for k in a.kappas if not (Path(a.out) / f"{k:g}" / f"{str(t)[:10].replace('-', '')}.npz").exists()]
        if not todo:
            continue
        t0 = time.time()
        ds = era5_on_model_grid(model, gcs, [t])
        inputs = model.inputs_from_xarray(ds.isel(time=0))
        forc = model.forcings_from_xarray(ds.isel(time=0))
        all_forc = model.forcings_from_xarray(ds.head(time=1))
        bg = background(model, gcs, t)
        t1 = time.time()
        for k in todo:
            x0 = {v: (bg[v] + k * (np.asarray(inputs[v]) - bg[v])) if v in bg else inputs[v] for v in inputs}
            seed = int((t - np.datetime64("2000-01-01T00", "h")).astype(int))
            keys = jax.random.split(jax.random.key(seed), a.members)
            preds = ensemble(model, x0, forc, all_forc, keys, a.days, a.batch)
            x = pick(model, preds, rg)
            d = Path(a.out) / f"{k:g}"
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / f"{str(t)[:10].replace('-', '')}.npz", x=x, init=str(t), kappa=k,
                                vars=np.array([f"{v}{lev}" for v, lev in SAVE]))
            print(f"{t} kappa={k:g}: {x.shape} data {t1 - t0:.0f}s, run {time.time() - t1:.0f}s", flush=True)
            t1 = time.time()


if __name__ == "__main__":
    main()

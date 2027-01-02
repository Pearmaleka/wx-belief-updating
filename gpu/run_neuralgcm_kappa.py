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
Only T850 and Z500 leave the GPU (selected per step inside the unroll), the next init's ERA5 is
loaded while the GPU runs (the first one in the main thread), and --cache DIR keeps compiled code
across restarts (off by default: with it on, the run segfaulted on the PolyU RTX 5090 node).
Checked on CPU: the whole pipeline traces with jax.eval_shape (output shapes as expected), the
output path matches the earlier all-variable path, and the main loop (resume, bench) runs with the
model mocked. The unroll itself compiles only on a GPU (a 2-member bench ran on a Colab T4).
"""

import argparse
import os
import pickle
import subprocess
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT", "false")

import gcsfs  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import neuralgcm  # noqa: E402
import numpy as np  # noqa: E402
import xarray  # noqa: E402
from dinosaur import horizontal_interpolation, spherical_harmonic, xarray_utils  # noqa: E402

ERA5 = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
MODEL = "v1/stochastic_1_4_deg"  # under gs://neuralgcm/models/; v1_precip/stochastic_precip_2_8_deg also works
SAVE = [("temperature", 850), ("geopotential", 500)]


def load_model(gcs, name: str = MODEL):
    with gcs.open(f"gs://neuralgcm/models/{name}.pkl", "rb") as f:
        return neuralgcm.PressureLevelModel.from_checkpoint(pickle.load(f))


def set_numerics(fourier: str = "auto", precision: str = "default", dots: str = "auto") -> None:
    """Numerics switches for checks against WeatherBench2 (call before the model is built).

    precision: JAX's default float32 matmul precision; "default" is TF32 on recent NVIDIA GPUs.
    fourier: dinosaur's longitude Fourier transforms; "auto" is cuFFT on GPU since dinosaur 1.5, a matmul elsewhere.
    dots: the algorithm dinosaur asks for in its own float32 dots (spherical harmonics, regridding, vertical
      interpolation), which JAX's matmul precision does not override; "auto" is BF16_BF16_F32_X6 on GPUs of compute
      capability 8 or more since dinosaur 1.5, "f32" is plain float32 (Precision.HIGHEST).
    """
    if precision != "default":
        jax.config.update("jax_default_matmul_precision", precision)
    if dots != "auto":
        from dinosaur import jax_numpy_utils
        if not hasattr(jax_numpy_utils, "FLOAT32_DOT_ALGORITHM"):
            raise SystemExit("--dots needs a dinosaur version that picks its own float32 dot algorithm (1.5 or later)")
        jax_numpy_utils.FLOAT32_DOT_ALGORITHM = jax.lax.Precision.HIGHEST
    if fourier != "auto":
        from dinosaur import spherical_harmonic as sh
        if not hasattr(getattr(sh, "FastSphericalHarmonics", None), "resolved_fourier_method"):
            raise SystemExit("--fourier needs a dinosaur version with a Fourier-method switch (1.5 or later)")
        sh.FastSphericalHarmonics.resolved_fourier_method = property(lambda self: fourier)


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


def _keep(model):
    """Per-step output hook for unroll: decode, then keep only the SAVE fields as one (var, lon, lat) array.

    Selecting on the GPU keeps the output of a 24-member, 16-lead ensemble at ~100 MB instead of
    the ~13 GB that all variables on all 37 levels would take in host memory.
    """
    levels = np.asarray(model.data_coords.vertical.centers)
    idx = []
    for v, p in SAVE:
        j = int(np.argmin(np.abs(levels - p)))
        if not np.isclose(levels[j], p):
            raise ValueError(f"{v}: level {p} not among the model output levels {levels}")
        idx.append(j)

    def post(state, forcings):
        out = model.decode(state, forcings)
        return jnp.stack([out[v][j] for (v, _), j in zip(SAVE, idx, strict=True)])

    return post


def _compiled(model, name, steps, hours, last_only, keep=False):
    """One jitted, vmapped encode+unroll per configuration, reused for every init (compiles once)."""
    key = (name, steps, hours, last_only, keep)
    if key not in _JIT:
        post = _keep(model) if keep else None

        def one(inputs, forcings, all_forcings, rng):
            state = model.encode(inputs, forcings, rng)
            _, pred = model.unroll(state, all_forcings, steps=steps, timedelta=np.timedelta64(hours, "h"),
                                   start_with_input=True, post_process_fn=post)
            return jax.tree_util.tree_map(lambda x: x[-1], pred) if last_only else pred

        _JIT[key] = jax.jit(jax.vmap(one, in_axes=(None, None, None, 0)))
    return _JIT[key]


def ensemble(model, inputs, forcings, all_forcings, keys, days, batch):
    """SAVE fields of every member on the model grid, (member, lead, var, lon, lat), in chunks of `batch`.

    Forcings (SST, sea ice) are persisted from the init time.
    """
    run = _compiled(model, "ens", days + 1, 24, False, keep=True)
    return np.concatenate([np.asarray(jax.device_get(run(inputs, forcings, all_forcings, keys[i:i + batch])))
                           for i in range(0, len(keys), batch)])


def pick(preds, rg):
    """Model grid -> WeatherBench2 64x32 (conservative), float32 (member, lead, var, lon, lat)."""
    return np.asarray(rg(preds), dtype=np.float32)


def load_init(model, gcs, t):
    """ERA5 on the model grid at the init time t, and at t-12h where the background forecast starts."""
    return era5_on_model_grid(model, gcs, [t]), era5_on_model_grid(model, gcs, [t - np.timedelta64(12, "h")])


def background(model, prev, n=4, seed=0):
    """Mean of n 12 h forecasts started from ERA5 at t-12h (dataset `prev`), as model inputs at time t."""
    inputs = model.inputs_from_xarray(prev.isel(time=0))
    forc = model.forcings_from_xarray(prev.isel(time=0))
    all_forc = model.forcings_from_xarray(prev.head(time=1))
    keys = jax.random.split(jax.random.key(10_000 + seed), n)
    preds = jax.device_get(_compiled(model, "bg", 2, 12, True)(inputs, forc, all_forc, keys))  # the 12 h state
    return {k: np.asarray(v).mean(0) for k, v in preds.items() if k in model.input_variables}


def _tag(t):
    return str(t)[:10].replace("-", "")


def increment(model, pair):
    """Analysis minus the model's own 12 h background, per input variable, for one (ERA5 at t, ERA5 at t-12h)."""
    ds, prev = pair
    inputs = model.inputs_from_xarray(ds.isel(time=0))
    bg = background(model, prev)
    return {v: np.asarray(inputs[v]) - bg[v] for v in bg}


def placebo_x0(inputs, bg, other, k):
    """Placebo start: a + (k - 1) * the increment of another date, rescaled to today's increment size.

    The rescaling is per variable and per level (RMS over the grid), so the perturbation has the size and the
    structure of an analysis increment but carries none of today's news. Compare with the kappa = k arm.
    """
    x0 = {}
    for v in inputs:
        if v not in bg:
            x0[v] = inputs[v]
            continue
        a = np.asarray(inputs[v])
        inc, oth = a - bg[v], other[v]
        ax = tuple(range(1, inc.ndim)) if inc.ndim >= 3 else None
        ms_inc = np.mean(inc**2, axis=ax, keepdims=True)
        ms_oth = np.maximum(np.mean(oth**2, axis=ax, keepdims=True), 1e-30)
        scale = np.sqrt(ms_inc / ms_oth)
        x0[v] = a + (k - 1) * scale * oth
    return x0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="2020-03-31")
    ap.add_argument("--members", type=int, default=24)
    ap.add_argument("--kappas", type=float, nargs="+", default=[1.0, 1.5])
    ap.add_argument("--days", type=int, default=15)
    ap.add_argument("--out", default="ngcm_kappa")
    ap.add_argument("--batch", type=int, default=8, help="members per GPU batch; lower it if GPU memory runs out")
    ap.add_argument("--bench", action="store_true", help="1 init, one batch of members, 2 days; prints timings")
    ap.add_argument("--cache", default="", help="persistent JAX compilation cache directory (off by default)")
    ap.add_argument("--model", default=MODEL, help="stochastic NeuralGCM checkpoint under gs://neuralgcm/models/")
    ap.add_argument("--placebo", type=float, nargs="*", default=[],
                    help="placebo arms: start from a + (k-1) x the increment of the date --placebo-shift days away, "
                         "rescaled to today's increment size (folder p<k>); run after the kappas")
    ap.add_argument("--placebo-first", action="store_true",
                    help="run the placebo arms with the main kappas, init by init, instead of after all kappas")
    ap.add_argument("--placebo-shift", type=int, default=-365, help="days from the init to the placebo increment")
    ap.add_argument("--no-chain", action="store_true",
                    help="under SLURM, do not submit a follow-on job for the work this job may not finish")
    ap.add_argument("--fourier", choices=["auto", "matmul", "fft"], default="auto",
                    help="dinosaur's longitude Fourier transforms (auto: cuFFT on GPU); for numerics checks")
    ap.add_argument("--matmul-precision", choices=["default", "highest"], default="default",
                    help="JAX's default float32 matmul precision (default: TF32 on recent GPUs); for numerics checks")
    ap.add_argument("--dots", choices=["auto", "f32"], default="auto",
                    help="dinosaur's own float32 dots: auto (BF16_BF16_F32_X6 on recent GPUs) or plain float32")
    ap.add_argument("--no-background", action="store_true",
                    help="kappa = 1 alone: start from the analysis itself and skip the background forecasts (equal up "
                         "to rounding; saves a third of the work on CPU)")
    a = ap.parse_args()
    if a.no_background and (a.kappas != [1.0] or a.placebo):
        raise SystemExit("--no-background needs --kappas 1 and no placebo arm")
    numerics = f"{a.fourier},{a.matmul_precision}" + ("" if a.dots == "auto" else f",dots={a.dots}")
    set_numerics(a.fourier, a.matmul_precision, a.dots)
    if a.bench:
        a.start = a.end = "2020-02-14"
        a.members, a.days, a.kappas, a.placebo = a.batch, 2, [1.0, 1.5], []
    if a.cache:
        cache = Path(a.cache)
        cache.mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", str(cache))
    print(jax.devices(), flush=True)
    gcs = gcsfs.GCSFileSystem(token="anon")
    model = load_model(gcs, a.model)
    print(f"model {a.model}: grid {model.data_coords.horizontal.nodal_shape}, step {model.timestep}", flush=True)
    shi = getattr(model.model_coords.horizontal, "spherical_harmonics", None)
    print(f"numerics {numerics}: {type(shi).__name__}, Fourier {getattr(shi, 'resolved_fourier_method', 'matmul')}, "
          f"matmul precision {jax.config.jax_default_matmul_precision}", flush=True)
    rg, _, _ = wb2_regridder(model)
    inits = np.arange(np.datetime64(a.start), np.datetime64(a.end) + np.timedelta64(1, "D"), np.timedelta64(1, "D"))
    arms = [f"{k:g}" for k in a.kappas] + [f"p{k:g}" for k in a.placebo]
    print(f"{len(inits)} inits x arms {arms} x {a.members} members x {a.days} days", flush=True)
    shift = np.timedelta64(a.placebo_shift, "D")
    ts = [np.datetime64(t, "h") for t in inits]

    def missing(t, names):
        return [m for m in names if not (Path(a.out) / m / f"{_tag(t)}.npz").exists()]

    if not a.bench:  # never mix designs in one output folder (a follow-on job inherits this check)
        for m in arms:
            for f in sorted((Path(a.out) / m).glob("*.npz"))[:1]:
                with np.load(f) as z:
                    shape, mod = z["x"].shape, (str(z["model"]) if "model" in z.files else MODEL)
                    num = str(z["numerics"]) if "numerics" in z.files else "auto,default"
                if shape[:2] != (a.members, a.days + 1) or mod != a.model or num != numerics:
                    raise SystemExit(f"{f} holds {shape[0]} members x {shape[1] - 1} days of {mod} ({num}); this run "
                                     f"asks for {a.members} x {a.days} of {a.model} ({numerics}): use the same design "
                                     "or another --out")
    if a.bench:
        work = [(t, [f"{k:g}" for k in a.kappas]) for t in ts]
    else:
        # finish the main pair (kappa 1 and 1.5) first, then add one further kappa at a time, nearest 1 first
        main = [f"{k:g}" for k in a.kappas if k in (1.0, 1.5)] or [f"{k:g}" for k in a.kappas]
        extra = sorted((k for k in a.kappas if f"{k:g}" not in main), key=lambda k: (abs(k - 1), -k))
        if a.placebo_first:  # placebo arms with the main pair, so every arm covers the same first inits early
            main += [f"p{k:g}" for k in a.placebo]
        work = [(t, missing(t, main)) for t in ts if missing(t, main)]
        for k in extra:
            work += [(t, [f"{k:g}"]) for t in ts if missing(t, [f"{k:g}"])]
        for k in ([] if a.placebo_first else a.placebo):  # placebo arms last, but one step first as a smoke test
            todo = [(t, [f"p{k:g}"]) for t in ts if missing(t, [f"p{k:g}"])]
            work = todo[:1] + work + todo[1:]
    n_fc = sum(len(ks) for _, ks in work)
    print(f"{n_fc} forecasts to run in {len(work)} steps", flush=True)
    if work and not a.bench and not a.no_chain and os.environ.get("SLURM_JOB_ID"):
        # queue a successor now (it waits for this job to end, then skips what is done); limits allow 2 jobs
        part = [f"--partition={os.environ['SLURM_JOB_PARTITION']}"] if os.environ.get("SLURM_JOB_PARTITION") else []
        cmd = ["sbatch", "--parsable", f"--dependency=afterany:{os.environ['SLURM_JOB_ID']}", *part,
               str(Path(__file__).resolve().with_name("slurm_studenthpc.sh")), "--start", a.start, "--end", a.end,
               "--members", str(a.members), "--days", str(a.days), "--batch", str(a.batch),
               "--model", a.model, "--fourier", a.fourier, "--matmul-precision", a.matmul_precision, "--dots", a.dots,
               "--kappas", *[f"{k:g}" for k in a.kappas]]
        if a.placebo:
            cmd += ["--placebo", *[f"{k:g}" for k in a.placebo], "--placebo-shift", str(a.placebo_shift)]
        if a.placebo_first:
            cmd += ["--placebo-first"]
        if a.no_background:
            cmd += ["--no-background"]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
            print("follow-on job:", (r.stdout or r.stderr).strip(), flush=True)
        except OSError as e:
            print("follow-on job not submitted:", e, flush=True)
    def load_step(t, names):
        """ERA5 for the init, and for the placebo date when a placebo arm runs (None if that load fails)."""
        pair, other = load_init(model, gcs, t), None
        if any(m.startswith("p") for m in names):
            try:
                other = load_init(model, gcs, t + shift)
            except Exception:  # a placebo failure must not stop the kappa work
                traceback.print_exc()
        return pair, other

    pool = ThreadPoolExecutor(1)  # loads the next init's ERA5 while the GPU works on the current one
    nxt = None  # the first init loads in the main thread, so JAX starts there
    start = time.time()
    for n, (t, todo) in enumerate(work):
        t0 = time.time()
        (ds, prev), other = nxt.result() if nxt else load_step(t, todo)
        if n + 1 < len(work):
            nxt = pool.submit(load_step, *work[n + 1])
        inputs = model.inputs_from_xarray(ds.isel(time=0))
        forc = model.forcings_from_xarray(ds.isel(time=0))
        all_forc = model.forcings_from_xarray(ds.head(time=1))
        bg = {} if a.no_background else background(model, prev)  # empty: every arm starts from the analysis
        inc_other = None
        if other is not None:
            try:
                inc_other = increment(model, other)
            except Exception:
                traceback.print_exc()
        t1 = time.time()
        data = t1 - t0
        for m in todo:
            placebo = m.startswith("p")
            k = float(m[1:]) if placebo else float(m)
            try:
                if placebo:
                    if inc_other is None:
                        raise RuntimeError(f"no increment for the placebo date {t + shift}")
                    x0 = placebo_x0(inputs, bg, inc_other, k)
                else:
                    x0 = {v: (bg[v] + k * (np.asarray(inputs[v]) - bg[v])) if v in bg else inputs[v] for v in inputs}
                seed = int((t - np.datetime64("2000-01-01T00", "h")).astype(int))
                keys = jax.random.split(jax.random.key(seed), a.members)  # same keys for every arm (paired)
                preds = ensemble(model, x0, forc, all_forc, keys, a.days, a.batch)
                x = pick(preds, rg)
                d = Path(a.out) / m
                d.mkdir(parents=True, exist_ok=True)
                final = d / f"{_tag(t)}.npz"
                tmp = final.with_name(final.name + ".tmp")  # written whole, then renamed: a reader never sees half
                with open(tmp, "wb") as fh:
                    np.savez_compressed(fh, x=x, init=str(t), kappa=k, model=a.model, placebo=placebo,
                                        placebo_shift_days=a.placebo_shift if placebo else 0, numerics=numerics,
                                        backend=jax.default_backend(), background=not a.no_background,
                                        vars=np.array([f"{v}{lev}" for v, lev in SAVE]))
                os.replace(tmp, final)
            except Exception:
                if not placebo:
                    raise
                print(f"{t} placebo {m} FAILED, kappa work goes on:", flush=True)
                traceback.print_exc()
                continue
            run = time.time() - t1
            label = f"placebo={k:g} (increment of {str(t + shift)[:10]})" if placebo else f"kappa={k:g}"
            print(f"{t} {label}: {x.shape} data+background {data:.0f}s, run {run:.0f}s", flush=True)
            t1 = time.time()
        left = (time.time() - start) / (n + 1) * (len(work) - n - 1) / 3600
        print(f"[{n + 1}/{len(work)}] done, about {left:.1f} h left", flush=True)
    if a.bench:
        # kappa=1 includes compilation; kappa=1.5 reuses it, so its time is the steady-state cost
        per = run / (a.members * a.days)
        print(f"steady state: {per:.2f} s per member-day at batch {a.batch}; "
              f"91 inits x 2 kappas x 24 members x 15 days ~ {per * 91 * 2 * 24 * 15 / 3600:.1f} h of model time "
              f"(plus the background run, at most {data:.0f}s per init)", flush=True)


if __name__ == "__main__":
    main()

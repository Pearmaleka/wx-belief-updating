"""Where does the RTX 5090 leave WeatherBench2? The lead-0 pipeline of one init, stage by stage, on any device.

On the RTX 5090 the 1.4 degree model decodes an initial state about 5 m (Z500) from WeatherBench2's at lead 0, at
any matmul precision (notes/deviations.md, entry 6); on the RTX 3080 Ti and on CPU it does not. This saves, for
2020-01-11 00z and kappa = 1:
  in_*   ERA5 regridded to the model grid (the regridder runs on JAX's default device),
  st_*   the encoded state with a fixed random key,
  out_*  the decoded lead-0 T850 and Z500,
and, when a GPU is present, the same decoded fields with the regridding done on the CPU (cpu_rg_out_*).

    JAX_PLATFORMS=cpu python gpu/bisect_devices.py run ~/bisect/cpu.npz        # on a CPU node
    python gpu/bisect_devices.py run ~/bisect/gpu.npz                          # in a GPU job (gpu/slurm_bisect.sh)
    python gpu/bisect_devices.py compare ~/bisect/cpu.npz ~/bisect/gpu.npz     # relative RMS difference per stage
"""

import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT", "false")


def run(out):
    import gcsfs
    import jax

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_neuralgcm_kappa as rk

    rk.set_numerics("auto", "highest")
    gcs = gcsfs.GCSFileSystem(token="anon")
    model = rk.load_model(gcs)
    t = np.datetime64("2020-01-11T00", "ns")
    print("devices", jax.devices(), flush=True)

    def pipeline(ds, tag):
        inputs = model.inputs_from_xarray(ds.isel(time=0))
        forcings = model.forcings_from_xarray(ds.isel(time=0))
        state = jax.jit(model.encode)(inputs, forcings, jax.random.key(0))
        dec = jax.jit(model.decode)(state, forcings)
        res = {f"{tag}in_{k}": np.asarray(v) for k, v in inputs.items()}
        for i, leaf in enumerate(jax.tree_util.tree_leaves(state)):
            if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key):  # the stochastic model's key: its raw bits
                leaf = jax.random.key_data(leaf)
            res[f"{tag}st_{i}"] = np.asarray(leaf)
        levels = np.asarray(model.data_coords.vertical.centers)
        for v, p in rk.SAVE:
            res[f"{tag}out_{v}{p}"] = np.asarray(dec[v])[int(np.argmin(np.abs(levels - p)))]
        return res

    save = pipeline(rk.era5_on_model_grid(model, gcs, [t]), "")
    print("default-device pipeline done", flush=True)
    if jax.devices()[0].platform == "gpu":
        rk._RG.clear()  # rebuild the regridder, and regrid, on the CPU; the model stays on the GPU
        with jax.default_device(jax.devices("cpu")[0]):
            ds = rk.era5_on_model_grid(model, gcs, [t])
        save.update(pipeline(ds, "cpu_rg_"))
        print("CPU-regridding pipeline done", flush=True)
    out = Path(out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **save)
    print("wrote", out, len(save), "arrays")


def compare(a, b):
    za, zb = np.load(Path(a).expanduser()), np.load(Path(b).expanduser())
    for k in za.files:
        for kb in (k, f"cpu_rg_{k}"):
            if kb not in zb.files:
                continue
            x, y = za[k].astype(np.float64), zb[kb].astype(np.float64)
            if x.shape != y.shape:
                print(f"{kb:40s} shape {x.shape} vs {y.shape}")
                continue
            rms = np.sqrt(np.mean(x**2)) + 1e-30
            d = np.sqrt(np.mean((x - y) ** 2))
            print(f"{kb:40s} rel rms diff {d / rms:.2e}   max abs diff {np.max(np.abs(x - y)):.3e}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        compare(sys.argv[2], sys.argv[3])

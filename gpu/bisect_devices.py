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

The first bisect (2027-01-02) found the regridded inputs equal to float32 rounding on the RTX 5090 and the encoded
state already off, with or without CPU regridding. Since dinosaur 1.5, float32 dots on GPUs of compute capability 8
or more default to the BF16_BF16_F32_X6 algorithm, which JAX's matmul-precision setting does not override. So:

    python gpu/bisect_devices.py micro                      # the model's transforms and a few dots, X6 against float32
    python gpu/bisect_devices.py run ~/bisect/gpu_f32.npz --dots f32   # the pipeline with float32 dots
"""

import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT", "false")


def run(out, dots="auto"):
    import gcsfs
    import jax

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_neuralgcm_kappa as rk

    rk.set_numerics("auto", "highest", dots)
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


def _rel(x, ref):
    return float(np.sqrt(np.mean(np.abs(x - ref) ** 2)) / (np.sqrt(np.mean(np.abs(ref) ** 2)) + 1e-30))


def micro(grid=None):
    """Dinosaur's default float32 dot algorithm against plain float32 (Precision.HIGHEST) on the current device."""
    import jax
    import jax.numpy as jnp
    from dinosaur import jax_numpy_utils as jnu

    if grid is None:
        import gcsfs

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import run_neuralgcm_kappa as rk

        rk.set_numerics("auto", "highest")
        grid = rk.load_model(gcsfs.GCSFileSystem(token="anon")).model_coords.horizontal
    dev = jax.devices()[0]
    default = jnu.resolve_dot_precision(None, np.zeros(2, np.float32))
    print("device", dev, getattr(dev, "compute_capability", ""), "| dinosaur's float32 dots:", default, flush=True)
    rng = np.random.default_rng(0)

    # 1. the model's own transforms: modal coefficients the grid represents -> nodal -> modal (exact up to rounding)
    def round_trip(z):
        jax.clear_caches()
        n = jax.jit(grid.to_nodal)(z)
        return np.asarray(n, np.float64), np.asarray(jax.jit(grid.to_modal)(n), np.float64)

    y = (rng.standard_normal((32, *grid.modal_shape)) * grid.mask).astype(np.float32)
    y[..., -1] = 0  # the highest total wavenumber is kept for derivatives and is not recovered exactly on this grid
    saved = jnu.FLOAT32_DOT_ALGORITHM
    jnu.FLOAT32_DOT_ALGORITHM = jax.lax.Precision.HIGHEST
    n_f32, m_f32 = round_trip(y)
    jnu.FLOAT32_DOT_ALGORITHM = saved
    n_def, m_def = round_trip(y)
    jax.clear_caches()
    yy = y[..., :-1].astype(np.float64)
    gap = np.max(np.abs(n_def - n_f32))
    print(f"to_nodal, default vs float32 dots: rel rms {_rel(n_def, n_f32):.2e}, max abs {gap:.2e}")
    e_def, e_f32 = _rel(m_def[..., :-1], yy), _rel(m_f32[..., :-1], yy)
    print(f"round-trip error: default dots {e_def:.2e}, float32 dots {e_f32:.2e}", flush=True)

    # 2. dots alone against float64: the Legendre transform's batched einsum with random operands, and a plain matmul
    p = grid.spherical_harmonics.basis.p
    a = rng.standard_normal(p.shape).astype(np.float32)
    b = rng.standard_normal((32, 2, p.shape[0], p.shape[2])).astype(np.float32)
    c = rng.standard_normal((1024, 1024)).astype(np.float32)
    cases = {"batched mjl,ksml->ksmj": ("mjl,ksml->ksmj", a, b), "matmul 1024": ("ij,jk->ik", c, c)}
    algs = [jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6, jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3,
            jax.lax.DotAlgorithmPreset.BF16_BF16_F32, jax.lax.Precision.HIGHEST]
    for name, (sub, u, v) in cases.items():
        ref = np.einsum(sub, u.astype(np.float64), v.astype(np.float64))
        for alg in algs:
            try:
                out = jax.jit(lambda s, t, alg=alg, sub=sub: jnp.einsum(sub, s, t, precision=alg))(u, v)
                print(f"{name:24s} {str(alg):34s} rel rms vs float64 {_rel(np.asarray(out, np.float64), ref):.2e}")
            except Exception as e:  # an algorithm the backend does not support
                print(f"{name:24s} {str(alg):34s} {type(e).__name__}: {str(e)[:60]}")

    # 3. the longitude FFT (cuFFT on GPU) against numpy
    x = rng.standard_normal((32, *grid.nodal_shape)).astype(np.float32)
    f = np.asarray(jax.jit(lambda s: jnp.fft.rfft(s, axis=-2))(x))
    e_fft = _rel(f, np.fft.rfft(x.astype(np.float64), axis=-2))
    print(f"rfft along longitude: rel rms vs numpy {e_fft:.2e}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[4] if len(sys.argv) > 4 and sys.argv[3] == "--dots" else "auto")
    elif sys.argv[1] == "micro":
        micro()
    else:
        compare(sys.argv[2], sys.argv[3])

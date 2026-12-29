"""Step-by-step check of the GPU pipeline; the last 'ok' line printed before a crash shows where it broke.

python -X faulthandler gpu/diagnose.py
"""
import faulthandler
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT", "false")
faulthandler.enable(all_threads=True)
T0 = time.time()


def ok(msg):
    print(f"ok  {time.time() - T0:6.1f}s  {msg}", flush=True)


import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

ok(f"jax {jax.__version__}, devices {jax.devices()}")
x = jnp.ones((2048, 2048))
float((x @ x).block_until_ready()[0, 0])
ok("matmul")
float(jnp.abs(jax.jit(jnp.fft.rfft)(jnp.ones((64, 256)))).sum())
ok("fft")
float(jnp.einsum("ij,jk->ik", x, x, precision="highest").sum())
ok("einsum highest")
float(jax.jit(lambda v: jax.lax.scan(lambda c, _: (jnp.sin(c) + 1.0, None), v, None, length=50)[0])(x).sum())
ok("jit scan")
float(jax.random.normal(jax.random.key(0), (1000,)).sum())
ok("random")

sys.path.insert(0, str(Path(__file__).parent))
import gcsfs  # noqa: E402

import run_neuralgcm_kappa as rk  # noqa: E402

gcs = gcsfs.GCSFileSystem(token="anon")
model = rk.load_model(gcs)
ok(f"model loaded, timestep {model.timestep}")
rg, _, _ = rk.wb2_regridder(model)
ok("regridder")
t = np.datetime64("2020-02-14T00", "h")
ds = rk.era5_on_model_grid(model, gcs, [t])
ok("era5 (main thread)")
with ThreadPoolExecutor(1) as pool:
    ds2, prev = pool.submit(rk.load_init, model, gcs, t).result()
ok("era5 (worker thread)")
inputs = model.inputs_from_xarray(ds.isel(time=0))
forc = model.forcings_from_xarray(ds.isel(time=0))
all_forc = model.forcings_from_xarray(ds.head(time=1))
ok("inputs and forcings")
state = jax.jit(model.encode)(inputs, forc, jax.random.key(1))
jax.block_until_ready(state)
ok("encode (one member)")
_, pred = model.unroll(state, all_forc, steps=2, timedelta=np.timedelta64(1, "h"), start_with_input=True)
jax.block_until_ready(pred)
ok("unroll, 2 x 1 h (one member)")
bg = rk.background(model, prev)
ok("background (4 members x 12 h)")
preds = rk.ensemble(model, inputs, forc, all_forc, jax.random.split(jax.random.key(2), 2), 1, 2)
ok(f"ensemble 2 members x 1 day {preds.shape}")
x = rk.pick(preds, rg)
ok(f"pick {x.shape}, finite {bool(np.isfinite(x).all())}")

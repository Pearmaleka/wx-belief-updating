"""Does this GPU honour JAX's float32 matmul precision? Relative error of float32 products against float64.

Full float32 gives about 1e-6; TF32 (10-bit mantissa) gives about 1e-3.
    python gpu/precision_micro.py
"""

import os

import jax
import jax.numpy as jnp
import numpy as np

print("jax", jax.__version__, jax.devices(), "| NVIDIA_TF32_OVERRIDE =", os.environ.get("NVIDIA_TF32_OVERRIDE"),
      "| XLA_FLAGS =", os.environ.get("XLA_FLAGS"), flush=True)
rng = np.random.default_rng(0)
A = rng.standard_normal((1024, 1024)).astype(np.float32)
B = rng.standard_normal((1024, 1024)).astype(np.float32)
ref = A.astype(np.float64) @ B.astype(np.float64)


def err(x, r):
    return float(np.abs(np.asarray(x, dtype=np.float64) - r).max() / np.abs(r).max())


for prec in ("default", "high", "highest"):
    out = jax.jit(lambda a, b, p=prec: jnp.dot(a, b, precision=p))(A, B)
    print(f"  dot precision={prec:8s} rel err {err(out, ref):.1e}")
with jax.default_matmul_precision("highest"):
    print(f"  config highest, a @ b      rel err {err(jax.jit(lambda a, b: a @ b)(A, B), ref):.1e}")
    C = rng.standard_normal((32, 256, 128)).astype(np.float32)
    D = rng.standard_normal((128, 96)).astype(np.float32)
    refe = np.einsum("abc,cd->abd", C.astype(np.float64), D.astype(np.float64))
    fused = jax.jit(lambda c, d: jnp.tanh(jnp.einsum("abc,cd->abd", c, d)) * 2.0 + 1.0)
    plain = jax.jit(lambda c, d: jnp.einsum("abc,cd->abd", c, d))
    print(f"  config highest, einsum     rel err {err(plain(C, D), refe):.1e}")
    print(f"  config highest, fused dot  rel err {err(fused(C, D), np.tanh(refe) * 2.0 + 1.0):.1e}")

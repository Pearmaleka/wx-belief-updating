"""Which primitive of the model gives a different answer on this GPU than on the CPU, from the same inputs?

The first two bisects (notes/deviations.md, entry 6) found the regridded inputs, dinosaur's dot algorithm, its
spherical-harmonic transforms and the FFT all equal to float32 rounding on the RTX 5090, and the encoded state off.
This walks the jaxpr of model.encode, then of model.decode, one equation at a time: each equation runs on the default
device, its inputs are copied to the CPU and the equation runs again there, and the two outputs are compared. The
walk carries the GPU's values forward, so every equation is tested on the same inputs on both devices and a flagged
equation is wrong by itself, not by inheritance. Calls (jit, custom_jvp, custom_vjp, remat) are entered; other
higher-order primitives (scan, while, cond) are compared whole.

    python gpu/bisect_ops.py            # GPU job: the 1.4 degree model at 2020-01-11 00z, as gpu/bisect_devices.py
    python gpu/bisect_ops.py --demo     # neuralgcm's small demo model and data (tests the script on any machine)
"""

import collections
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT", "false")

CALLS = {"pjit": "jaxpr", "jit": "jaxpr", "closed_call": "call_jaxpr", "core_call": "call_jaxpr",
         "custom_jvp_call": "call_jaxpr", "custom_vjp_call": "call_jaxpr", "custom_vjp_call_jaxpr": "fun_jaxpr",
         "checkpoint": "jaxpr", "remat": "jaxpr"}
REL_TOL = 1e-4  # relative to the output's rms; float32 primitives agree to about 1e-6
IN_TOL = 1e-6  # relative to the largest input's rms, so that reductions with cancellation are not flagged


def _np(x):
    import jax

    if isinstance(x, jax.Array) and jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
        x = jax.random.key_data(x)
    return np.asarray(x)


def _rms(x):
    """Root mean square over the finite entries (masked fields carry NaN)."""
    x = np.abs(x.astype(np.float64))
    return float(np.sqrt(np.mean(np.where(np.isfinite(x), x, 0.0) ** 2))) if x.size else 0.0


class Walker:
    def __init__(self):
        import jax

        self.cpu = jax.devices("cpu")[0]
        self.n = 0
        self.flagged = []
        self.worst = collections.defaultdict(lambda: [0.0, 0, 0])  # primitive -> [max rel, equations, flagged]
        self.failed = collections.Counter()

    def where(self, eqn):
        try:
            from jax._src import source_info_util

            return source_info_util.summarize(eqn.source_info)
        except Exception:
            return "?"

    def compare(self, eqn, invals, outs, stage):
        import jax

        self.n += 1
        try:
            cin = [jax.device_put(x, self.cpu) if isinstance(x, jax.Array) else x for x in invals]
            with jax.default_device(self.cpu):
                couts = eqn.primitive.bind(*cin, **eqn.params)
            couts = couts if eqn.primitive.multiple_results else [couts]
        except Exception as e:
            self.failed[f"{eqn.primitive.name}: {type(e).__name__}"] += 1
            return
        scale_in = max([_rms(_np(x)) for x in invals if hasattr(x, "shape") and np.size(x)] or [0.0])
        for g, c in zip(outs, couts, strict=True):
            g, c = _np(g), _np(c)
            if g.shape != c.shape or not g.size:
                continue
            if g.dtype.kind in "biu":
                bad = int(np.sum(g != c))
                rel, rel_in, amax = (1.0 if bad else 0.0), (1.0 if bad else 0.0), float(bad)
            else:
                d = g.astype(np.float64) - c.astype(np.float64)
                if not np.all(np.isfinite(d)):
                    fin_g, fin_c = np.isfinite(g), np.isfinite(c)
                    if np.array_equal(fin_g, fin_c) and np.array_equal(g[~fin_g], c[~fin_c], equal_nan=True):
                        d = np.where(fin_g, d, 0.0)
                    else:
                        rel = rel_in = amax = float("inf")
                        self.record(eqn, g, rel, rel_in, amax, stage)
                        continue
                rms_d = _rms(d)
                rel, rel_in, amax = rms_d / (_rms(c) + 1e-30), rms_d / (scale_in + 1e-30), float(np.max(np.abs(d)))
            self.record(eqn, g, rel, rel_in, amax, stage)

    def record(self, eqn, g, rel, rel_in, amax, stage):
        w = self.worst[eqn.primitive.name]
        w[0] = max(w[0], rel if np.isfinite(rel) else 1e30)
        w[1] += 1
        if rel > REL_TOL and rel_in > IN_TOL:
            w[2] += 1
            self.flagged.append((stage, self.n, eqn.primitive.name, g.shape, str(g.dtype), rel, rel_in, amax,
                                 self.where(eqn)))
            if len(self.flagged) <= 40:
                f = self.flagged[-1]
                print(f"FLAG {f[0]} #{f[1]} {f[2]} {f[3]} {f[4]} rel {f[5]:.2e} rel_in {f[6]:.2e} max {f[7]:.2e}"
                      f" | {f[8]}", flush=True)

    def run(self, jaxpr, consts, args, stage):
        from jax.extend import core

        env = {}

        def read(v):
            return v.val if isinstance(v, core.Literal) else env[v]

        last = {}  # a value is dropped after its last use, so that the walk holds no more than the model would
        for i, eqn in enumerate(jaxpr.eqns):
            for v in eqn.invars:
                if not isinstance(v, core.Literal):
                    last[v] = i
        for v in jaxpr.outvars:
            if not isinstance(v, core.Literal):
                last[v] = len(jaxpr.eqns)
        for v, c in zip(jaxpr.constvars, consts, strict=True):
            env[v] = c
        for v, a in zip(jaxpr.invars, args, strict=True):
            env[v] = a
        for i, eqn in enumerate(jaxpr.eqns):
            invals = [read(v) for v in eqn.invars]
            for v in eqn.invars:
                if not isinstance(v, core.Literal) and last.get(v) == i:
                    env.pop(v, None)
            key = CALLS.get(eqn.primitive.name)
            sub = eqn.params.get(key) if key else None
            if sub is not None:
                closed = isinstance(sub, core.ClosedJaxpr)
                inner, inner_consts = (sub.jaxpr, sub.consts) if closed else (sub, [])
                if len(inner.invars) == len(invals):
                    outs = self.run(inner, inner_consts, invals, stage)
                    del invals
                    for v, o in zip(eqn.outvars, outs, strict=True):
                        if v in last:
                            env[v] = o
                    continue
            outs = eqn.primitive.bind(*invals, **eqn.params)
            outs = outs if eqn.primitive.multiple_results else [outs]
            self.compare(eqn, invals, outs, stage)
            del invals
            for v, o in zip(eqn.outvars, outs, strict=True):
                if v in last:
                    env[v] = o
        return [read(v) for v in jaxpr.outvars]

    def walk(self, fn, args, stage):
        import jax

        closed = jax.make_jaxpr(fn)(*args)
        t0 = time.time()
        outs = self.run(closed.jaxpr, closed.consts, jax.tree_util.tree_leaves(args), stage)
        print(f"{stage}: {self.n} primitive equations so far, {time.time() - t0:.0f} s", flush=True)
        return jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(jax.eval_shape(fn, *args)), outs)

    def summary(self):
        print(f"\n{self.n} equations compared, {len(self.flagged)} flagged (rel > {REL_TOL:g} of the output and "
              f"> {IN_TOL:g} of the largest input)")
        for name, (mx, n, nf) in sorted(self.worst.items(), key=lambda kv: -kv[1][0])[:15]:
            print(f"  {name:28s} {n:6d} equations, {nf:4d} flagged, worst rel {mx:.2e}")
        for k, v in self.failed.items():
            print(f"  not rerun on the CPU: {k} x{v}")
        for f in sorted(self.flagged, key=lambda f: -f[5])[:20]:
            print(f"  worst: {f[0]} #{f[1]} {f[2]} {f[3]} rel {f[5]:.2e} max {f[7]:.2e} | {f[8]}")


def main():
    import jax

    if "--demo" in sys.argv:
        import neuralgcm
        from neuralgcm import demo

        model = neuralgcm.PressureLevelModel.from_checkpoint(demo.load_checkpoint_tl63_stochastic())
        ds = demo.load_data(model.data_coords).isel(time=0)
    else:
        import gcsfs

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import run_neuralgcm_kappa as rk

        rk.set_numerics("auto", "highest")
        gcs = gcsfs.GCSFileSystem(token="anon")
        model = rk.load_model(gcs)
        ds = rk.era5_on_model_grid(model, gcs, [np.datetime64("2020-01-11T00", "ns")]).isel(time=0)
    print("devices", jax.devices(), flush=True)
    inputs, forcings = model.inputs_from_xarray(ds), model.forcings_from_xarray(ds)
    w = Walker()
    state = w.walk(model.encode, (inputs, forcings, jax.random.key(0)), "encode")
    w.walk(model.decode, (state, forcings), "decode")
    w.summary()


if __name__ == "__main__":
    main()

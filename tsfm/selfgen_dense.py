"""Exploratory arm of tsfm/PLAN-selfgen.md: how much does the tail rule matter?

Chronos-3-small is run with its 103 native quantile levels (0.001-0.999), where only 0.2% of the mass lies in the
extrapolated tails, and with the nine levels of the main study. Chronos-2, one of the five models of the main study,
is run the same way with its 21 native levels (0.01-0.99, 2% of the mass beyond them). Each set of levels gets a
real stream (the next real point is appended) and self-generated streams (a draw from the model's one-step predictive
is appended). Beliefs and draws use the same CDF as tsfm/selfgen.py, generalized to any set of levels. The design is
otherwise that of tsfm/selfgen.py, with the same windows, event, seed and uniforms.

    python3 tsfm/selfgen_dense.py --levels native|nine [--model chronos-3-small|chronos-2] [--real] [--paths 4]
        [--every 1] [--seed 0]
writes results/selfgen/<model>-<levels>[_every<k>]_<real|M4>.npz
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import selfgen as G  # noqa: E402

S = G.S


def cdf(q, c, zl):
    """P(Y <= c): probit-linear between the quantiles, linear probit tails, tied quantiles as a point mass."""
    if q[-1] - q[0] <= 0:
        return 1.0 if c >= q[0] else 0.0
    v, first = np.unique(q, return_index=True)
    last = np.r_[first[1:] - 1, len(q) - 1]
    zf, zz = zl[first], zl[last]
    if c < v[0]:
        return float(norm.cdf(zf[0] - (zf[1] - zz[0]) / (v[1] - v[0]) * (v[0] - c)))
    if c >= v[-1]:
        return float(norm.cdf(zz[-1] + (zf[-1] - zz[-2]) / (v[-1] - v[-2]) * (c - v[-1])))
    k = np.searchsorted(v, c, side="right") - 1
    if c == v[k]:
        return float(norm.cdf(zz[k]))
    w = (c - v[k]) / (v[k + 1] - v[k])
    return float(norm.cdf(zz[k] + w * (zf[k + 1] - zz[k])))


def sample(q, u, zl):
    """Inverse-CDF draw from the same CDF; tied lowest quantiles are a lower bound."""
    if q[-1] - q[0] <= 0:
        return float(q[0])
    v, first = np.unique(q, return_index=True)
    last = np.r_[first[1:] - 1, len(q) - 1]
    zf, zz = zl[first], zl[last]
    z = norm.ppf(u)
    if z < zf[0]:
        if first[0] != last[0]:
            return float(v[0])
        return float(v[0] - (zf[0] - z) * (v[1] - v[0]) / (zf[1] - zz[0]))
    if z > zz[-1]:
        return float(v[-1] + (z - zz[-1]) * (v[-1] - v[-2]) / (zf[-1] - zz[-2]))
    k = int(np.searchsorted(zz, z, side="left"))
    if z >= zf[k]:
        return float(v[k])
    w = (z - zz[k - 1]) / (zf[k] - zz[k - 1])
    return float(v[k - 1] + w * (v[k] - v[k - 1]))


def load(model):
    import torch
    from chronos import BaseChronosPipeline

    torch.set_num_threads(2)
    return BaseChronosPipeline.from_pretrained(f"amazon/{model}", device_map="cpu", dtype=torch.float32)


def runner(pipe, levels):
    import torch

    def f(ctxs):
        out = []
        for k in range(0, len(ctxs), 64):
            # cross_learning=False: by default Chronos-3 forecasts all series of a batch jointly, so a forecast would
            # depend on the other windows and paths in its batch (checked: up to 45% of the scale for one window);
            # Chronos-2's default is already False, as in the main study
            q, _ = pipe.predict_quantiles([torch.tensor(x) for x in ctxs[k:k + 64]], prediction_length=S,
                                          quantile_levels=levels, cross_learning=False)
            if isinstance(q, list):
                q = torch.stack([x[0] for x in q])
            out.append(q.float().numpy())
        return np.sort(np.concatenate(out).astype(np.float64), axis=-1)

    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", choices=["native", "nine"], required=True)
    ap.add_argument("--model", choices=["chronos-3-small", "chronos-2"], default="chronos-3-small")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--paths", type=int, default=4)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    pipe = load(a.model)
    if a.levels == "native":
        levels = [float(x) for x in pipe.model.config.chronos_config["quantiles"]]
    else:
        levels = [round(float(x), 1) for x in G.LEVELS]
    f = runner(pipe, levels)
    zl = norm.ppf(np.asarray(levels))
    ws = G.windows(a.every)
    n = len(ws)
    M = 1 if a.real else a.paths
    u = np.random.default_rng(a.seed).uniform(size=(n * a.every, a.paths, S))[:: a.every]
    u = np.clip(u, 1e-9, 1 - 1e-9)

    ctx = [np.asarray(w["context"][: len(w["context"]) - (S - 1)], dtype=np.float64) for w in ws for _ in range(M)]
    c = np.repeat([w["c"] for w in ws], M)
    p = np.full((n * M, S), np.nan)
    nxt = np.full((n * M, S), np.nan)
    t0 = time.time()
    for k in range(S):
        q = f(ctx)
        if k == 0:
            q_first = q[:, S - 1].copy()  # each window's predictive of the target at the first origin
        for r in range(n * M):
            p[r, k] = 1 - cdf(q[r, S - 1 - k], c[r], zl)
            if a.real:
                w = ws[r]
                x = np.asarray(w["context"], dtype=np.float64)
                nxt[r, k] = x[len(x) - (S - 1) + k] if k < S - 1 else w["y"]
            else:
                nxt[r, k] = sample(q[r, 0], u[r // M, r % M, k], zl)
        if k < S - 1:
            ctx = [np.append(x, d) for x, d in zip(ctx, nxt[:, k], strict=True)]
        print(f"{a.model} {a.levels} {'real' if a.real else 'self'}: origin {k + 1}/{S}, "
              f"{time.time() - t0:.0f} s", flush=True)

    out = HERE.parent / "results" / "selfgen"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.model}-{a.levels}{f'_every{a.every}' if a.every > 1 else ''}_{'real' if a.real else f'M{M}'}"
    np.savez_compressed(out / f"{tag}.npz", p=p.reshape(n, M, S), draws=nxt.reshape(n, M, S),
                        o=(nxt[:, -1] > c).astype(float).reshape(n, M), c=c.reshape(n, M)[:, 0],
                        config=np.array([w["config"] for w in ws]), series=np.array([str(w["series"]) for w in ws]),
                        seconds=time.time() - t0, seed=a.seed, below=0, levels=np.asarray(levels),
                        q_first=q_first.reshape(n, M, -1)[:, 0])
    print(f"wrote {out / tag}.npz ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

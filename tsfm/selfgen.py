"""Self-generated coherence test for the TSFMs (NEM_Q; tsfm/PLAN-selfgen.md).

Each window starts from its real context at the earliest origin, with the real event (target above the last value
seen there). At each of the 8 origins the model forecasts 8 steps from the current context, exactly as in the real
analysis, and p_k = P(y_T > c) is read at the lead that reaches the fixed target. Instead of the next real point, a
draw from the model's own one-step predictive is appended, so every later origin sees one more self-generated point.
Under the model's own measure Q a coherent forecaster's p_k is a martingale, and NEM on these streams has
expectation 0 whether or not the model is right about the real series.

The predictive of a quantile model is the CDF that the beliefs use (analyze.cdf_from_quantiles: probit-linear between
quantiles, linear probit tails, tied quantiles as a point mass), with one addition for sampling: when the lowest
quantiles tie (TimesFM-2.5 clips non-negative series at zero) no mass goes below them. For every threshold at or
above the lowest quantile this is the same CDF, so beliefs and draws come from one distribution.

The uniforms that drive the draws depend only on (window, path, step) and the seed, not on the model, so all models
see common random numbers.

    python3 tsfm/selfgen.py MODEL [--paths 4] [--every 1] [--seed 0]
    /home/claude/venvs/moirai/bin/python tsfm/selfgen.py moirai-2 ...

MODEL: chronos-bolt-small, chronos-2, chronos-3-small, tirex, timesfm-2.5 (main environment), moirai-2 (its own
environment), or the controls rw-frozen (Gaussian random walk with its step sd fixed at the first origin: exactly
coherent) and rw (step sd re-estimated at every origin, as in the real analysis).
Writes results/selfgen/<MODEL>[_every<k>]_M<paths>.npz.
"""

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402

MONO = Path("/home/claude/monoculture/experiments")
S = 8  # origins; the target is S steps after the last point seen at the first origin
LEVELS = np.arange(1, 10) / 10
ZL = norm.ppf(LEVELS)
HALVES = [("tsfm_items.pkl", "ar-"), ("tsfm_items_odd.pkl", "ar2-")]


def windows(every=1):
    """One record per base window (pilot half, then replication half), in the order of the real analysis."""
    out = []
    for fname, _ in HALVES:
        with open(A.ROOT / "data" / fname, "rb") as f:
            items = pickle.load(f)
        base = {it["base"]: it for it in items if it["shift"] == 0}
        out += [base[b] for b in sorted(base)]
    return out[::every]


def sample(q, u):
    """Inverse-CDF draw from the predictive defined by nine sorted quantiles q (see the module docstring)."""
    q = np.sort(q)
    if q[-1] - q[0] <= 0:
        return float(q[0])
    v, first = np.unique(q, return_index=True)
    last = np.r_[first[1:] - 1, len(q) - 1]
    zf, zl = ZL[first], ZL[last]
    z = norm.ppf(u)
    if z < zf[0]:
        if first[0] != last[0]:  # tied lowest quantiles: a lower bound, no mass below
            return float(v[0])
        return float(v[0] - (zf[0] - z) * (v[1] - v[0]) / (zf[1] - zl[0]))
    if z > zl[-1]:
        return float(v[-1] + (z - zl[-1]) * (v[-1] - v[-2]) / (zf[-1] - zl[-2]))
    k = int(np.searchsorted(zl, z, side="left"))  # first knot whose top level reaches z
    if z >= zf[k]:
        return float(v[k])  # inside the atom (or exactly on an untied knot)
    w = (z - zl[k - 1]) / (zf[k] - zl[k - 1])
    return float(v[k - 1] + w * (v[k] - v[k - 1]))


def gaussian_rw(frozen):
    """Control forecasters: mean = last value, sd = sigma * sqrt(h), sigma from the last 1000 steps."""
    sig0 = {}

    def f(ctxs, ids):
        out = np.empty((len(ctxs), S, 9))
        for r, (x, i) in enumerate(zip(ctxs, ids, strict=True)):
            if frozen:
                if i not in sig0:
                    sig0[i] = np.std(np.diff(x[-1000:])) + 1e-9
                sig = sig0[i]
            else:
                sig = np.std(np.diff(x[-1000:])) + 1e-9
            out[r] = x[-1] + sig * np.sqrt(np.arange(1, S + 1))[:, None] * ZL[None, :]
        return out

    return f


def model_runner(name, ws=None):
    """f(contexts, ids) -> (n, 8, 9) sorted quantiles, with the same code as the real forecasts."""
    if name in ("rw-frozen", "rw"):
        return gaussian_rw(name == "rw-frozen")
    sys.path.insert(0, str(MONO))
    if name == "auto-ets":  # exploratory yardstick (PLAN-selfgen.md): refitted at every origin on the last 1024 points
        from forecast_venv import stats

        def f_ets(ctxs, ids):
            items = [{"context": np.asarray(x, dtype=np.float64), "future": np.zeros(S), "season": ws[i]["season"]}
                     for x, i in zip(ctxs, ids, strict=True)]
            q = stats(items, only=["auto-ets"])["auto-ets"]
            return np.sort(np.asarray(q, dtype=np.float64).reshape(len(ctxs), S, 9), axis=-1)

        return f_ets
    if name == "moirai-2":
        from forecast_venv import moirai2 as run
    else:
        from forecast_main import MODELS

        run = MODELS[name]

    def f(ctxs, ids):
        q = run([{"context": np.asarray(x, dtype=np.float64), "future": np.zeros(S)} for x in ctxs])
        return np.sort(np.asarray(q, dtype=np.float64).reshape(len(ctxs), S, 9), axis=-1)

    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--paths", type=int, default=4)
    ap.add_argument("--every", type=int, default=1, help="use every k-th window (pilots)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    ws = windows(a.every)
    n, M = len(ws), a.paths
    rng = np.random.default_rng(a.seed)
    u = rng.uniform(size=(n * a.every, M, S))[:: a.every]  # the same uniforms for a window at any --every
    u = np.clip(u, 1e-9, 1 - 1e-9)
    f = model_runner(a.model, ws)

    ctx = [np.asarray(w["context"][: len(w["context"]) - (S - 1)], dtype=np.float64) for w in ws for _ in range(M)]
    ids = [i for i in range(n) for _ in range(M)]
    c = np.repeat([w["c"] for w in ws], M)
    p = np.full((n * M, S), np.nan)
    draws = np.full((n * M, S), np.nan)  # column k: the point appended after origin k; column 7: the target
    below = 0  # thresholds below a tied lowest quantile (where beliefs and draws would use different tails)
    t0 = time.time()
    for k in range(S):
        q = f(ctx, ids)
        for r in range(n * M):
            qt = q[r, S - 1 - k]
            below += int(c[r] < qt[0] and qt[1] == qt[0])
            p[r, k] = 1 - A.cdf_from_quantiles(qt, c[r])
            draws[r, k] = sample(q[r, 0], u[r // M, r % M, k])
        if k < S - 1:
            ctx = [np.append(x, d) for x, d in zip(ctx, draws[:, k], strict=True)]
        print(f"{a.model}: origin {k + 1}/{S} done, {time.time() - t0:.0f} s", flush=True)

    out = HERE.parent / "results" / "selfgen"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.model}{f'_every{a.every}' if a.every > 1 else ''}{f'_seed{a.seed}' if a.seed else ''}_M{M}"
    np.savez_compressed(out / f"{tag}.npz", p=p.reshape(n, M, S), draws=draws.reshape(n, M, S),
                        o=(draws[:, -1] > c).astype(float).reshape(n, M), c=c.reshape(n, M)[:, 0],
                        config=np.array([w["config"] for w in ws]), series=np.array([str(w["series"]) for w in ws]),
                        seconds=time.time() - t0, seed=a.seed, below=below)
    print(f"wrote {out / tag}.npz ({time.time() - t0:.0f} s); thresholds below a tied lowest quantile: {below}")


if __name__ == "__main__":
    main()

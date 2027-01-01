"""Robustness checks of the TSFM result (exploratory, added 2027-01-01 after an outside review).

1. Nested information sets: a context capped at 2048 points at every origin would drop its oldest point at each
   new origin; a context with a fixed first point gains one point per origin, so the information sets are nested.
   NEM on each subset.
2. Event thresholds: besides "above the last value seen at the earliest origin", thresholds centred on the
   context's own 8-step changes, c = x_last + mean + z * sd with z in {-0.67, 0, +0.67}, so beliefs start away
   from 0 and 1 on trending series.
3. A continuous version: predictive mean and variance from the nine quantiles (mean of the quantiles; variance
   from q90 - q10 as for a normal), in units of each series' scale; NEM_c = sum d^2 / sum (v_old - v_new) - 1.
4. Which series carry the excess: the 5% of series with the largest contributions to sum X.
5. Paired differences from AutoETS (same bootstrap draws of series for both models) for every event and NEM_c.

TSFM_HALF=both python tsfm/robustness.py      # pilot + replication, as in the paper
"""

import collections
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze as A  # noqa: E402

MODELS = ["chronos-bolt-small", "chronos-2", "tirex", "timesfm-2.5", "moirai-2", "auto-ets", "random-walk"]
ZS = {"centre-0.67sd": -0.67, "centre": 0.0, "centre+0.67sd": 0.67}
S = A.S
B = 1000


def item_sets():
    for fname, prefix in A.SETS[A.HALF]:
        with open(A.ROOT / "data" / fname, "rb") as f:
            yield pickle.load(f), prefix


def base_table(items):
    """Per base, in the row order of analyze.beliefs: config, freq, context lengths, scale, thresholds."""
    nb = max(it["base"] for it in items) + 1
    by = {(it["base"], it["shift"]): it for it in items}
    rows = []
    for b in range(nb):
        late, early = by[(b, 0)], by[(b, S - 1)]
        xe = np.asarray(early["context"], float)[-1000:]
        ch = xe[8:] - xe[:-8] if len(xe) > 8 else np.diff(xe)
        mu8, sd8 = (float(np.mean(ch)), float(np.std(ch)) + 1e-9) if len(ch) else (0.0, 1e-9)
        rows.append(dict(config=late["config"], freq=late["freq"], n_late=len(late["context"]),
                         n_early=len(early["context"]), scale=float(late["scale"]) or 1.0, c=float(late["c"]),
                         y=float(late["y"]), last=float(xe[-1]), mu8=mu8, sd8=sd8))
    return rows


def model_beliefs(items, model, prefix, thresholds):
    """Beliefs p[b, s] (old -> new) for each threshold vector, plus continuous means and variances in scale units."""
    nb = max(it["base"] for it in items) + 1
    out = {k: np.full((nb, S), np.nan) for k in thresholds}
    m, v = np.full((nb, S), np.nan), np.full((nb, S), np.nan)
    if model == "random-walk":
        for it in items:
            if it["shift"] != 0:
                continue
            b, x = it["base"], np.asarray(it["context"], float)
            n = len(x)
            for s in range(S):
                xs, h = x[: n - s], s + 1
                sig = np.std(np.diff(xs[-1000:])) + 1e-9
                mu, sd = xs[-1], sig * np.sqrt(h)
                for k, c in thresholds.items():
                    out[k][b, s] = 1 - norm.cdf((c[b] - mu) / sd)
                m[b, s], v[b, s] = mu, sd ** 2
    else:
        q = np.load(A.FC / f"{prefix}{model}.npz")["q"].reshape(-1, S, 9)
        assert len(q) == len(items)
        for it, qi in zip(items, q, strict=True):
            b, s = it["base"], it["shift"]
            for k, c in thresholds.items():
                out[k][b, s] = 1 - A.cdf_from_quantiles(qi[s], c[b])
            qs = np.sort(qi[s])
            m[b, s] = qs.mean()
            v[b, s] = ((qs[-1] - qs[0]) / (2 * norm.ppf(0.9))) ** 2
    rev = lambda a: a[:, ::-1]  # noqa: E731  columns old (s = 7) -> new (s = 0)
    return {k: rev(p) for k, p in out.items()}, rev(m), rev(v)


def nem_bin(p, idx=None):
    if idx is not None:
        p = p[idx]
    old, new = p[:, :-1], p[:, 1:]
    d = new - old
    return float((d * (1 - 2 * old)).sum() / (old * (1 - old) - new * (1 - new)).sum())


def nem_cont(m, v, idx=None):
    if idx is not None:
        m, v = m[idx], v[idx]
    d = m[:, 1:] - m[:, :-1]
    return float((d ** 2).sum() / (v[:, :-1] - v[:, 1:]).sum() - 1)


def ci(fn, n, rng):
    return np.percentile([fn(rng.integers(0, n, n)) for _ in range(B)], [2.5, 97.5]).round(3).tolist()


def paired_minus(a, b, fn, n, rng):
    """fn(model a) - fn(model b) on the same resampled series, with a percentile interval."""
    draws = [rng.integers(0, n, n) for _ in range(B)]
    diff = [fn(a, i) - fn(b, i) for i in draws]
    return [round(fn(a, None) - fn(b, None), 3), np.percentile(diff, [2.5, 97.5]).round(3).tolist()]


def main():
    rng = np.random.default_rng(0)
    sets = list(item_sets())
    table = [r for items, _ in sets for r in base_table(items)]
    n = len(table)
    capped = np.array([r["n_early"] == r["n_late"] == 2048 for r in table])
    nested = np.array([r["n_late"] - r["n_early"] == S - 1 for r in table])
    print(f"{A.HALF}: {n} series; context capped at 2048 (oldest point dropped at each origin): {capped.sum()}; "
          f"fixed first point, nested: {nested.sum()}; other: {n - capped.sum() - nested.sum()}", flush=True)
    res = dict(n=n, n_capped=int(capped.sum()), n_nested=int(nested.sum()), models={})
    keep = {}
    for model in MODELS:
        ps, ms, vs, offs = collections.defaultdict(list), [], [], 0
        for items, prefix in sets:
            rows = table[offs: offs + max(it["base"] for it in items) + 1]
            offs += len(rows)
            thr = {"last value": np.array([r["c"] for r in rows])}
            for k, z in ZS.items():
                thr[k] = np.array([r["last"] + r["mu8"] + z * r["sd8"] for r in rows])
            p, m, v = model_beliefs(items, model, prefix, thr)
            sc = np.array([r["scale"] for r in rows])[:, None]
            for k in p:
                ps[k].append(p[k])
            ms.append(m / sc)
            vs.append(v / sc ** 2)
        p = {k: np.concatenate(x) for k, x in ps.items()}
        m, v = np.concatenate(ms), np.concatenate(vs)
        keep[model] = (p, m, v)
        r = {}
        for k, pk in p.items():
            r[f"nem {k}"] = [round(nem_bin(pk), 3), ci(lambda i, pk=pk: nem_bin(pk, i), n, rng)]
            r[f"extreme share {k}"] = round(float(np.mean((pk < 0.05) | (pk > 0.95))), 3)
        base = p["last value"]
        for name, mask in (("capped", capped), ("nested", nested)):
            idx = np.where(mask)[0]
            r[f"nem last value, {name}"] = [round(nem_bin(base, idx), 3),
                                            ci(lambda i, idx=idx, base=base: nem_bin(base, idx[i]), len(idx), rng)]
        r["nem_c"] = [round(nem_cont(m, v), 3), ci(lambda i, m=m, v=v: nem_cont(m, v, i), n, rng)]
        old = base[:, :-1]
        xb = ((base[:, 1:] - old) * (1 - 2 * old)).sum(1)
        top = np.argsort(xb)[::-1][: max(1, n // 20)]
        r["top5 share of sum X"] = round(float(xb[top].sum() / xb.sum()), 3)
        r["top5 nem without them"] = round(nem_bin(np.delete(base, top, 0)), 3)
        r["top5 freq"] = dict(collections.Counter(table[i]["freq"] for i in top).most_common())
        r["top5 configs"] = dict(collections.Counter(table[i]["config"] for i in top).most_common(6))
        r["top5 capped share"] = round(float(capped[top].mean()), 3)
        r["top5 median |p_old - 0.5| at earliest"] = round(float(np.median(np.abs(base[top, 0] - 0.5))), 3)
        r["all median |p_old - 0.5| at earliest"] = round(float(np.median(np.abs(base[:, 0] - 0.5))), 3)
        res["models"][model] = r
        print(f"{model:19s} " + "; ".join(f"{k}: {val}" for k, val in r.items() if k.startswith("nem")), flush=True)
        print(f"{'':19s} top 5%: share {r['top5 share of sum X']}, NEM without {r['top5 nem without them']}, "
              f"freq {r['top5 freq']}, capped {r['top5 capped share']}, configs {r['top5 configs']}", flush=True)
    ref = keep["auto-ets"]
    for model in MODELS:
        if model == "auto-ets":
            continue
        p, m, v = keep[model]
        r = res["models"][model]
        for k in p:
            r[f"minus auto-ets {k}"] = paired_minus(p[k], ref[0][k], nem_bin, n, rng)
        r["minus auto-ets nem_c"] = paired_minus((m, v), (ref[1], ref[2]), lambda mv, i: nem_cont(*mv, i), n, rng)
        print(f"{model:19s} " + "; ".join(f"{k}: {val}" for k, val in r.items() if k.startswith("minus")), flush=True)
    res["freq_all"] = dict(collections.Counter(t["freq"] for t in table).most_common())
    out = A.ROOT / "results" / f"tsfm_robustness_{A.HALF}.json"
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()

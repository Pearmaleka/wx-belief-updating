"""Exploratory: is the violation static miscalibration or time-inconsistent updating?

Extends the pre-registered mechanism analysis (bias, spread) with per-lead amplitude
(Mincer-Zarnowitz) recalibration of the mean and per-lead linear recalibration of event
probabilities. All maps are linear, fitted on the first half-year and applied to the
second, so the split-half estimators stay unbiased. Also fits the scaled-update model
NEMc = gamma^2 - 1, beta = (1 - gamma) / gamma.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from pilot import complete_streams, load_system  # noqa: E402
from wxb import data, stats  # noqa: E402


def nem_cont(mA, mB, v, idx, w):
    dA = mA[idx, :-1] - mA[idx, 1:]
    dB = mB[idx, :-1] - mB[idx, 1:]
    M = (dA * dB) @ w
    R = (v[idx, 1:] - v[idx, :-1]) @ w
    return M, R


def nem_bin(a, b, idx, w):
    dA = a[idx, :-1] - a[idx, 1:]
    dB = b[idx, :-1] - b[idx, 1:]
    U = 0.5 * (a[idx] * (1 - b[idx]) + b[idx] * (1 - a[idx]))
    return (dA * dB) @ w, (U[:, 1:] - U[:, :-1]) @ w


def ratio(M, R, rng=None, blocks=None, B=0):
    est = float((M - R).sum() / R.sum())
    if not B:
        return est, None
    ub = np.unique(blocks)
    mem = [np.where(blocks == k)[0] for k in ub]
    bs = []
    for _ in range(B):
        idx = np.concatenate([mem[i] for i in rng.integers(0, len(ub), len(ub))])
        bs.append((M[idx] - R[idx]).sum() / R[idx].sum())
    return est, [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def run(system, tag, year, keep, z, valid, w, B, rng):
    f, v_ = load_system(system, tag, year, keep=keep)
    split = np.datetime64(f"{year}-07-01")
    tr, te = np.where(valid < split)[0], np.where(valid >= split)[0]
    blocks = stats.blocks_from_valid(valid[te], 14)
    y = z[:, None, :]
    mA, mB = f["mA"], f["mB"]
    v = 0.5 * (f["s2A"] + f["s2B"] + (mA - mB) ** 2)
    out = {}
    # continuous
    b = (0.5 * (mA[tr] + mB[tr]) - y[tr]).mean(0)
    mA1, mB1 = mA - b, mB - b
    num = (y[tr] * 0.5 * (mA1[tr] + mB1[tr])) @ w
    den = (mA1[tr] * mB1[tr]) @ w
    c = num.sum(0) / den.sum(0)  # per-lead MZ slope of y on the (infinite-ensemble) mean
    mA2, mB2 = mA1 * c[None, :, None], mB1 * c[None, :, None]
    err = ((y[tr] - mA2[tr]) * (y[tr] - mB2[tr])) @ w
    alpha = err.sum(0) / (v[tr] @ w).sum(0)
    v2 = v * alpha[None, :, None]
    for name, (A, B_, V) in dict(raw=(mA, mB, v), bias=(mA1, mB1, v), bias_amp=(mA2, mB2, v),
                                 bias_amp_spread=(mA2, mB2, v2)).items():
        M, R = nem_cont(A, B_, V, te, w)
        est, ci = ratio(M, R, rng, blocks, B)
        out[f"cont_{name}"] = dict(nem=est, ci=ci, nem_lead=((M - R).sum(0) / R.sum(0)).tolist())
    out["mz_slope"] = c.tolist()
    out["alpha_after_amp"] = alpha.tolist()
    # binary, linear recalibration per lead: p' = q + r p (least squares of o on p, split-half)
    for ev, sgn in (("hi", 1), ("lo", -1)):
        o = (sgn * z > data.THRESH).astype(np.float32)
        a, bb = f[f"pA_{ev}"], f[f"pB_{ev}"]
        oo = o[tr][:, None, :]
        sw = w.sum()
        mo = (oo * np.ones_like(a[tr])) @ w
        mp = (0.5 * (a[tr] + bb[tr])) @ w
        cop = (oo * 0.5 * (a[tr] + bb[tr])) @ w
        cpp = (a[tr] * bb[tr]) @ w
        n = len(tr) * sw
        Eo, Ep = mo.sum(0) / n, mp.sum(0) / n
        r = (cop.sum(0) / n - Eo * Ep) / (cpp.sum(0) / n - Ep**2)
        q = Eo - r * Ep
        a2 = q[None, :, None] + r[None, :, None] * a
        b2 = q[None, :, None] + r[None, :, None] * bb
        for name, (A, B_) in dict(raw=(a, bb), recal=(a2, b2)).items():
            M, R = nem_bin(A, B_, te, w)
            out.setdefault(f"bin_{name}_M", 0)
            out[f"bin_{name}_M"] = out[f"bin_{name}_M"] + M
            out.setdefault(f"bin_{name}_R", 0)
            out[f"bin_{name}_R"] = out[f"bin_{name}_R"] + R
        out[f"recal_slope_{ev}"] = r.tolist()
    for name in ("raw", "recal"):
        M, R = out.pop(f"bin_{name}_M"), out.pop(f"bin_{name}_R")
        est, ci = ratio(M, R, rng, blocks, B)
        out[f"bin_{name}"] = dict(nem=est, ci=ci, nem_lead=((M - R).sum(0) / R.sum(0)).tolist())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--var", default="temperature")
    ap.add_argument("--level", type=int, default=850)
    ap.add_argument("--year", type=int, default=2020)
    ap.add_argument("--systems", nargs="+", default=["ifs_ens", "gencast", "ngcm_ens"])
    ap.add_argument("--truth", default="era5", choices=["era5", "hres_t0"])
    ap.add_argument("--B", type=int, default=500)
    a = ap.parse_args()
    level = a.level if a.level > 0 else None
    tag = f"{a.var}{level or ''}"
    mu, sd = data.climatology(a.var, level)
    lat = np.linspace(-87.1875, 87.1875, 32)
    w = np.broadcast_to(np.cos(np.deg2rad(lat)), (64, 32)).reshape(-1).astype(np.float64)
    keep = None
    for s in a.systems:
        ok, v_all = complete_streams(s, tag, a.year)
        keep = ok if keep is None else keep & ok
    valid = v_all[keep]
    tt, z = data.truth(a.var, level, str(valid[0]), str(valid[-1]), mu, sd, a.truth)
    have = np.isin(valid, tt)
    if not have.all():
        keep[np.where(keep)[0][~have]] = False
        valid = v_all[keep]
    ti = np.searchsorted(tt, valid)
    assert np.array_equal(tt[ti], valid)
    z = z[ti].reshape(len(valid), -1)
    rng = np.random.default_rng(1)
    suffix = "" if a.truth == "era5" else f"_{a.truth}"
    pil = json.loads((ROOT / "results" / f"pilot_{tag}_{a.year}{suffix}.json").read_text())
    res = {}
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    for s in a.systems:
        r = run(s, tag, a.year, keep, z, valid, w, a.B, rng)
        nemc = pil["systems"][s]["cont"]["nem_int"]
        gamma = float(np.sqrt(1 + nemc))
        C = np.array(pil["systems"][s]["cont"]["beta"])
        r["scaled_update_model"] = dict(gamma=gamma, beta_pred=(1 - gamma) / gamma,
                                        beta_obs_median=float(np.median(C)), beta_obs=C.tolist())
        res[s] = r
        print(f"\n== {s}  (test dates, second half of {a.year})")
        for k in ("cont_raw", "cont_bias", "cont_bias_amp", "cont_bias_amp_spread", "bin_raw", "bin_recal"):
            x = r[k]
            print(f"  {k:22s} {x['nem']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]")
        print("  MZ slope by lead (1..15 d):", np.array(r["mz_slope"]))
        print("  spread factor after amplitude fix:", np.array(r["alpha_after_amp"]))
        print("  recal slope hi:", np.array(r["recal_slope_hi"]))
        sm = r["scaled_update_model"]
        print(f"  scaled-update model: gamma {sm['gamma']:.3f}, predicted beta {sm['beta_pred']:+.3f},"
              f" observed continuous beta median {sm['beta_obs_median']:+.3f}")
    (ROOT / "results" / f"mechanism_{tag}_{a.year}{suffix}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

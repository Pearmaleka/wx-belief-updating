"""Pilot analysis: belief-movement tests for IFS ENS, GenCast and NeuralGCM ENS (T850, 2020).

Implements notes/preregistration.md. Writes results/pilot_<tag>.json and prints the decision.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wxb import data, stats  # noqa: E402

AI = ["gencast", "ngcm_ens", "fgn"]
PHYS = "ifs_ens"


def load_system(name, tag, year, fields=data.FIELDS, keep=None):
    d = data.DATA / f"{name}_{year}_{tag}"
    assert (d / "COMPLETE").exists(), f"{d} incomplete"
    init = np.load(d / "init_times.npy")
    out = {}
    for k in fields:
        a = np.load(d / f"{k}.npy", mmap_mode="r")
        n_init, n_lead = a.shape[:2]
        out[k] = stats.to_streams(np.asarray(a).reshape(n_init, n_lead, -1), n_lead)
        if keep is not None:
            out[k] = out[k][keep]
    vs = np.arange(2 * n_lead, n_init + 2)
    valid = init[vs - 2] + np.timedelta64(24, "h")
    return out, (valid if keep is None else valid[keep])


def complete_streams(name, tag, year):
    """Valid times whose 15 forecasts are all present (some stores have missing (init, lead) cells)."""
    f, valid = load_system(name, tag, year, fields=("mA", "mB"))
    ok = np.isfinite(f["mA"]).all(axis=(1, 2)) & np.isfinite(f["mB"]).all(axis=(1, 2))
    return ok, valid


def centred_cg(a, b, o, w):
    """CG slope with residual and revision centred per grid point and lead (drift-robust)."""
    dA = stats.center(a[:, :-1] - a[:, 1:])
    dB = stats.center(b[:, :-1] - b[:, 1:])
    oa = stats.center(o[:, None, :] - a[:, :-1])
    ob = stats.center(o[:, None, :] - b[:, :-1])
    return dict(C=(0.5 * (ob * dA + oa * dB)) @ w, M=(dA * dB) @ w)


def mechanism(f, z, w, train, test):
    """Continuous NEM on test dates: raw, after bias-drift removal, after bias + spread calibration.

    Returns per-test-date weighted sums of movement M and reduction R for each variant.
    """
    mA, mB, s2A, s2B = (np.asarray(f[k], dtype=np.float32) for k in ("mA", "mB", "s2A", "s2B"))
    v = 0.5 * (s2A + s2B + (mA - mB) ** 2)
    y = z[:, None, :]
    b = (0.5 * (mA[train] + mB[train]) - y[train]).mean(0)  # (J, G)
    mA1, mB1 = mA - b, mB - b
    err = ((y[train] - mA1[train]) * (y[train] - mB1[train])) @ w  # (n_train, J)
    alpha = err.sum(0) / (v[train] @ w).sum(0)
    v2 = v * alpha[None, :, None].astype(np.float32)

    def terms(A, B_, V):
        dA = A[test, :-1] - A[test, 1:]
        dB = B_[test, :-1] - B_[test, 1:]
        return dict(M=(dA * dB) @ w, R=(V[test, 1:] - V[test, :-1]) @ w)

    return dict(raw=terms(mA, mB, v), bias=terms(mA1, mB1, v), bias_spread=terms(mA1, mB1, v2), alpha=alpha)


def add(t1, t2):
    return {k: t1[k] + t2[k] for k in t1 if k in t2}


def summ(t, idx=None):
    r = stats.summarize(t, idx)
    if "Cc" in t:
        s = {k: (t[k] if idx is None else t[k][idx]).sum(0) for k in ("Cc", "Mc")}
        r["beta_c"] = s["Cc"] / s["Mc"]
    return r


def ci(samples, key):
    x = np.array([s[key] for s in samples], dtype=float)
    return np.nanpercentile(x, 2.5, axis=0), np.nanpercentile(x, 97.5, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--var", default="temperature")
    ap.add_argument("--level", type=int, default=850)
    ap.add_argument("--year", type=int, default=2020)
    ap.add_argument("--truth", default="era5", choices=["era5", "hres_t0"])
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--systems", nargs="+", default=None, help="default: every extracted system")
    a = ap.parse_args()
    global SPLIT
    SPLIT = np.datetime64(f"{a.year}-07-01")
    level = a.level if a.level > 0 else None
    tag = f"{a.var}{level or ''}"
    if a.systems is None:
        a.systems = [s for s in [PHYS] + AI if (data.DATA / f"{s}_{a.year}_{tag}" / "COMPLETE").exists()]
    mu, sd = data.climatology(a.var, level)
    lat = np.linspace(-87.1875, 87.1875, 32)
    w = np.broadcast_to(np.cos(np.deg2rad(lat)), (64, 32)).reshape(-1).astype(np.float64)
    terms, valid, mech = {}, None, {}
    t0 = time.time()
    keep, dropped = None, {}
    for s in a.systems:
        ok, v_all = complete_streams(s, tag, a.year)
        dropped[s] = [str(x) for x in v_all[~ok]]
        keep = ok if keep is None else keep & ok
    print("dropped valid times (missing forecasts):", {k: len(x) for k, x in dropped.items()}, flush=True)
    vk = v_all[keep]
    tt, z = data.truth(a.var, level, str(vk[0]), str(vk[-1]), mu, sd, a.truth)
    have = np.isin(vk, tt)
    if not have.all():
        print(f"dropped {int((~have).sum())} valid times without {a.truth} analysis", flush=True)
        keep[np.where(keep)[0][~have]] = False
        vk = v_all[keep]
    ti = np.searchsorted(tt, vk)
    assert np.array_equal(tt[ti], vk), "truth/valid misalignment"
    z = z[ti].reshape(len(vk), -1)
    o_hi, o_lo = (z > data.THRESH).astype(np.float32), (z < -data.THRESH).astype(np.float32)
    for s in a.systems:
        f, v = load_system(s, tag, a.year, keep=keep)
        if valid is None:
            valid = v
        assert np.array_equal(v, valid) and np.array_equal(v, vk)
        hi = stats.binary_terms(f["pA_hi"], f["pB_hi"], o_hi, w)
        lo = stats.binary_terms(f["pA_lo"], f["pB_lo"], o_lo, w)
        chi, clo = centred_cg(f["pA_hi"], f["pB_hi"], o_hi, w), centred_cg(f["pA_lo"], f["pB_lo"], o_lo, w)
        hi.update(Cc=chi["C"], Mc=chi["M"])
        lo.update(Cc=clo["C"], Mc=clo["M"])
        cont = stats.continuous_terms(f["mA"], f["mB"], f["s2A"], f["s2B"], z, w)
        terms[s] = dict(pooled=add(hi, lo), hi=hi, lo=lo, cont=cont)
        tr_i, te_i = np.where(valid < SPLIT)[0], np.where(valid >= SPLIT)[0]
        mech[s] = mechanism(f, z, w, tr_i, te_i)
        print(f"{s}: terms ready ({time.time() - t0:.0f}s)", flush=True)
        del f
    blocks = stats.blocks_from_valid(valid, 14)
    train, test = np.where(valid < SPLIT)[0], np.where(valid >= SPLIT)[0]
    point = {s: {k: summ(t) for k, t in d.items()} for s, d in terms.items()}
    gain = {s: stats.correction_gain(d["pooled"], train, test) for s, d in terms.items()}

    rng = np.random.default_rng(0)
    ub = np.unique(blocks)
    members = [np.where(blocks == k)[0] for k in ub]
    boot = {s: {k: [] for k in ("pooled", "hi", "lo", "cont")} for s in terms}
    bgain = {s: [] for s in terms}
    for _ in range(a.B):
        pick = rng.integers(0, len(ub), len(ub))
        idx = np.concatenate([members[k] for k in pick])
        tr, te = idx[valid[idx] < SPLIT], idx[valid[idx] >= SPLIT]
        for s, d in terms.items():
            for k in boot[s]:
                boot[s][k].append(summ(d[k], idx))
            bgain[s].append(stats.correction_gain(d["pooled"], tr, te)["gain"])

    res = dict(tag=tag, year=a.year, n_valid=len(valid), B=a.B, dropped=dropped, systems={})
    for s in terms:
        r = {}
        for k in boot[s]:
            pk = point[s][k]
            lo_, hi_ = ci(boot[s][k], "nem_int")
            r[k] = dict(
                nem_int=float(pk["nem_int"]), nem_int_ci=[float(lo_), float(hi_)],
                nem_final=pk["nem_final"], nem_final_ci=[float(x) for x in ci(boot[s][k], "nem_final")],
                nem_lead=pk["nem_lead"].tolist(), nem_lead_ci=[x.tolist() for x in ci(boot[s][k], "nem_lead")],
                beta=pk["beta"].tolist(), beta_ci=[x.tolist() for x in ci(boot[s][k], "beta")],
                rho=pk["rho"].tolist(), rho_ci=[x.tolist() for x in ci(boot[s][k], "rho")],
                drift=pk["drift"].tolist(),
            )
            if "beta_c" in pk:
                r[k]["beta_c"] = pk["beta_c"].tolist()
                r[k]["beta_c_ci"] = [x.tolist() for x in ci(boot[s][k], "beta_c")]
        g = np.array(bgain[s])
        r["correction"] = dict(lam=gain[s]["lam"].tolist(), gain=float(gain[s]["gain"]),
                               gain_ci=[float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))],
                               gain_lead=gain[s]["gain_lead"].tolist())
        res["systems"][s] = r
    diffs = {}
    if PHYS in terms:
        for s in terms:
            if s == PHYS:
                continue
            d = np.array([x["nem_int"] for x in boot[s]["pooled"]]) - np.array(
                [x["nem_int"] for x in boot[PHYS]["pooled"]])
            diffs[s] = dict(diff=float(point[s]["pooled"]["nem_int"] - point[PHYS]["pooled"]["nem_int"]),
                            ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
    res["diff_vs_ifs"] = diffs

    # mechanism (continuous, test dates); bootstrap over test blocks with fits fixed
    tblocks = blocks[valid >= SPLIT]
    tub = np.unique(tblocks)
    tmem = [np.where(tblocks == k)[0] for k in tub]
    mres = {}
    for s, m in mech.items():
        r = {"alpha": m["alpha"].tolist()}
        for k in ("raw", "bias", "bias_spread"):
            M, R = m[k]["M"], m[k]["R"]
            est = float((M - R).sum() / R.sum())
            bs = []
            for _ in range(a.B):
                idx = np.concatenate([tmem[i] for i in rng.integers(0, len(tub), len(tub))])
                bs.append((M[idx] - R[idx]).sum() / R[idx].sum())
            r[k] = dict(nem=est, ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                        nem_lead=((M - R).sum(0) / R.sum(0)).tolist())
        mres[s] = r
    res["mechanism_cont_test"] = mres

    # decision per pre-registration
    def excl0(c):
        return c[0] > 0 or c[1] < 0

    dec = {}
    p1 = [s for s in terms if abs(res["systems"][s]["pooled"]["nem_int"]) >= 0.10
          and excl0(res["systems"][s]["pooled"]["nem_int_ci"])]
    p2 = [s for s, d in diffs.items() if abs(d["diff"]) >= 0.10 and excl0(d["ci"])]
    p3, p4, signs = {}, {}, {}
    for s in p1:
        r = res["systems"][s]
        sgn = np.sign(r["pooled"]["nem_int"])
        lo_c, hi_c = np.array(r["pooled"]["beta_c_ci"][0]), np.array(r["pooled"]["beta_c_ci"][1])
        agree = (hi_c < 0) if sgn > 0 else (lo_c > 0)
        p3[s] = int(agree.sum())
        p4[s] = r["correction"]["gain"] >= 0.01 and r["correction"]["gain_ci"][0] > 0
        signs[s] = dict(hi=float(np.sign(r["hi"]["nem_int"])), lo=float(np.sign(r["lo"]["nem_int"])),
                        cont=float(np.sign(r["cont"]["nem_int"])), pooled=float(sgn))
    dec = dict(P1=p1, P2=p2, P3_steps=p3, P3=[s for s, n in p3.items() if n >= 3], P4=[s for s, ok in p4.items() if ok],
               signs=signs)
    # GO needs an AI system that violates (P1), differs from IFS ENS (P2) and passes P3 or P4.
    cand = [s for s in AI if s in terms and s in p1 and s in p2 and (s in dec["P3"] or s in dec["P4"])]
    consistent = [s for s in cand if len(set(signs[s].values())) == 1]
    dec["GO_candidates"] = cand
    dec["sign_consistent"] = consistent
    dec["GO"] = bool(consistent)
    dec["EXTEND_TO_Z500"] = bool(cand) and not consistent
    res["decision"] = dec
    suffix = "" if a.truth == "era5" else f"_{a.truth}"
    out = ROOT / "results" / f"pilot_{tag}_{a.year}{suffix}.json"
    out.write_text(json.dumps(res, indent=1))

    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    for s in terms:
        r = res["systems"][s]
        print(f"\n== {s}")
        for k in ("pooled", "hi", "lo", "cont"):
            x = r[k]
            print(f"  {k:6s} NEM_int {x['nem_int']:+.3f} [{x['nem_int_ci'][0]:+.3f}, {x['nem_int_ci'][1]:+.3f}]"
                  f"   final {x['nem_final']:+.3f} [{x['nem_final_ci'][0]:+.3f}, {x['nem_final_ci'][1]:+.3f}]")
        print("  NEM by step (15->14 ... 2->1 d reversed: index 0 = 2d->1d):", np.array(r["pooled"]["nem_lead"]))
        print("  beta (raw):     ", np.array(r["pooled"]["beta"]))
        print("  beta (centred): ", np.array(r["pooled"]["beta_c"]))
        print("  rho:            ", np.array(r["pooled"]["rho"]))
        print("  cont NEM by step:", np.array(r["cont"]["nem_lead"]))
        print("  cont drift (z/step):", np.array(r["cont"]["drift"]))
        c = r["correction"]
        print(f"  correction gain (1-7 d) {c['gain']:+.4f} [{c['gain_ci'][0]:+.4f}, {c['gain_ci'][1]:+.4f}]"
              f"  lam {np.array(c['lam'][:7])}")
    print("\nmechanism (continuous NEM, test dates Jul-Dec):")
    for s, r in mres.items():
        print(f"  {s:9s} " + "  ".join(f"{k} {r[k]['nem']:+.3f} [{r[k]['ci'][0]:+.3f}, {r[k]['ci'][1]:+.3f}]"
                                       for k in ("raw", "bias", "bias_spread")))
        print("            alpha by lead:", np.array(r["alpha"]))
    print("\ndiff vs IFS:", json.dumps(diffs))
    print("decision:", json.dumps(dec))


if __name__ == "__main__":
    main()

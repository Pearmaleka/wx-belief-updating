"""Exact split of excess movement into calibration drift and error-predictable revisions (exploratory).

Sums run over valid times and lead steps (older lead j+1 -> newer lead j) of the split-half estimators of
src/wxb/stats.py. A step's realized score gain G_j = BS_{j+1} - BS_j equals M_j + 2 C_j exactly (M the movement,
C the revision-error product, BS the infinite-ensemble Brier score or squared error), so

    1 + NEM = sum M / sum R = (sum G / sum R) * (sum M / sum G) = F_cal / (1 + 2 beta_bar),

with R the claimed uncertainty reduction and beta_bar = sum C / sum M the movement-weighted CG slope. sum G
telescopes to BS(longest lead) - BS(shortest lead) and sum R to U(longest) - U(shortest), where U is the
forecaster's own expected score (p(1 - p) for events, the ensemble variance for the continuous version). F_cal
compares the realized with the claimed gain in skill between the two ends of the stream: 1 for a forecaster
calibrated at both ends, and for the continuous version a spread-skill ratio in differences. beta_bar is 0 when
revisions are orthogonal to the later error. Both parts are ratios of unbiased sums; a rational forecaster has
F_cal = 1 and beta_bar = 0.

python experiments/decompose.py --var temperature --level 850 --year 2020        # WB2 systems of one year
python experiments/decompose.py --kappa-var temperature850                        # saved WB2 NeuralGCM terms
python experiments/decompose.py --kappa-var temperature850 --runs ~/ngcm_kappa    # GPU kappa runs (+ WB2 terms)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from wxb import data, stats  # noqa: E402

KEYS = ("M", "R", "C", "BS", "Uf", "V")


def parts(t: dict, idx=None) -> dict:
    """Decomposition from per-valid-time sums (n_valid, n_lead or n_lead - 1), optionally on a resampled index."""
    s = {k: (v if idx is None else v[idx]).sum(0) for k, v in t.items() if k in KEYS}
    M, R, C, BS = s["M"], s["R"], s["C"], s["BS"]
    U = s["V"] if "V" in s else s["Uf"][0] + np.concatenate([[0.0], np.cumsum(R)])
    G = BS[1:] - BS[:-1]
    beta = C.sum() / M.sum()
    return dict(nem=M.sum() / R.sum() - 1, f_cal=G.sum() / R.sum(), beta_bar=beta, f_upd=1 / (1 + 2 * beta),
                identity_gap=float(G.sum() - M.sum() - 2 * C.sum()) / float(G.sum()),
                score_short=BS[0] / U[0], score_long=BS[-1] / U[-1], ratio_lead=BS / U,
                gain_realized=float(BS[-1] - BS[0]), gain_claimed=float(U[-1] - U[0]))


def boot(terms: dict, valid: np.ndarray, B: int, block: int, seed: int = 0):
    """Paired block bootstrap over valid days: {name: {kind: array (B, 4)}} of nem, f_cal, beta_bar, f_upd."""
    blocks = stats.blocks_from_valid(valid, block)
    ub = np.unique(blocks)
    mem = [np.where(blocks == b)[0] for b in ub]
    rng = np.random.default_rng(seed)
    out = {n: {k: [] for k in d} for n, d in terms.items()}
    for _ in range(B):
        idx = np.concatenate([mem[i] for i in rng.integers(0, len(ub), len(ub))])
        for n, d in terms.items():
            for k, t in d.items():
                p = parts(t, idx)
                out[n][k].append([p["nem"], p["f_cal"], p["beta_bar"], p["f_upd"]])
    return {n: {k: np.array(v) for k, v in d.items()} for n, d in out.items()}, len(ub)


def report(terms: dict, valid: np.ndarray, B: int, block: int, base: str | None = None) -> dict:
    bs, n_blocks = boot(terms, valid, B, block)
    res = {}
    for n, d in terms.items():
        res[n] = {}
        for k, t in d.items():
            p = parts(t)
            b = bs[n][k]
            r = {key: float(p[key]) for key in ("nem", "f_cal", "beta_bar", "f_upd", "identity_gap", "score_short",
                                                "score_long", "gain_realized", "gain_claimed")}
            r["ratio_lead"] = np.round(p["ratio_lead"], 4).tolist()
            for j, key in enumerate(("nem", "f_cal", "beta_bar", "f_upd")):
                r[f"{key}_ci"] = np.percentile(b[:, j], [2.5, 97.5]).tolist()
            if base and n != base and base in bs:
                b0 = bs[base][k]
                r[f"minus_{base}"] = {key: [float(p[key] - parts(terms[base][k])[key])]
                                      + np.percentile(b[:, j] - b0[:, j], [2.5, 97.5]).tolist()
                                      for j, key in enumerate(("nem", "f_cal", "beta_bar"))}
            res[n][k] = r
    return dict(n_valid=int(len(valid)), valid=f"{str(valid[0])[:10]}..{str(valid[-1])[:10]}", n_blocks=int(n_blocks),
                block_days=block, B=B, systems=res)


def show(out: dict) -> None:
    def f3(x):
        return f"{x:+.3f}"

    def ci(x):
        return f"[{x[0]:+.3f}, {x[1]:+.3f}]"

    print(f"{out['n_valid']} valid days {out['valid']}, {out['n_blocks']} blocks of {out['block_days']} days")
    for n, d in out["systems"].items():
        for k, r in d.items():
            print(f"  {n:14s} {k:6s} NEM {f3(r['nem'])} {ci(r['nem_ci'])} = F_cal {r['f_cal']:.3f} {ci(r['f_cal_ci'])}"
                  f" / (1 + 2 beta_bar), beta_bar {f3(r['beta_bar'])} {ci(r['beta_bar_ci'])};"
                  f" score/claimed at shortest {r['score_short']:.3f}, longest {r['score_long']:.3f};"
                  f" identity gap {r['identity_gap']:.1e}")
            for base_key, m in ((kk, vv) for kk, vv in r.items() if kk.startswith("minus_")):
                print(f"  {'':14s} {'':6s}   {base_key}: NEM {f3(m['nem'][0])} {ci(m['nem'][1:])}, "
                      f"F_cal {f3(m['f_cal'][0])} {ci(m['f_cal'][1:])}, "
                      f"beta_bar {f3(m['beta_bar'][0])} {ci(m['beta_bar'][1:])}")


def wb2_systems(a):
    """Terms of the WB2 systems of one year, on the valid times every system covers (as experiments/pilot.py)."""
    import pilot

    level = a.level if a.level > 0 else None
    tag = f"{a.var}{level or ''}"
    systems = a.systems or [s for s in ["ifs_ens", "gencast", "ngcm_ens", "fgn"]
                            if (data.DATA / f"{s}_{a.year}_{tag}" / "COMPLETE").exists()]
    mu, sd = data.climatology(a.var, level)
    lat = np.linspace(-87.1875, 87.1875, 32)
    w = np.broadcast_to(np.cos(np.deg2rad(lat)), (64, 32)).reshape(-1).astype(np.float64)
    keep = None
    for s in systems:
        ok, v_all = pilot.complete_streams(s, tag, a.year)
        keep = ok if keep is None else keep & ok
    vk = v_all[keep]
    tt, z = data.truth(a.var, level, str(vk[0]), str(vk[-1]), mu, sd)
    have = np.isin(vk, tt)
    if not have.all():
        keep[np.where(keep)[0][~have]] = False
        vk = v_all[keep]
    ti = np.searchsorted(tt, vk)
    assert np.array_equal(tt[ti], vk)
    z = z[ti].reshape(len(vk), -1)
    o_hi, o_lo = (z > data.THRESH).astype(np.float32), (z < -data.THRESH).astype(np.float32)
    terms = {}
    for s in systems:
        t0 = time.time()
        f, v = pilot.load_system(s, tag, a.year, keep=keep)
        assert np.array_equal(v, vk)
        hi = stats.binary_terms(f["pA_hi"], f["pB_hi"], o_hi, w)
        lo = stats.binary_terms(f["pA_lo"], f["pB_lo"], o_lo, w)
        terms[s] = dict(binary={k: hi[k] + lo[k] for k in hi},
                        cont=stats.continuous_terms(f["mA"], f["mB"], f["s2A"], f["s2B"], z, w))
        del f
        print(f"{s}: terms ready ({time.time() - t0:.0f}s)", flush=True)
    return terms, vk, f"{tag}_{a.year}"


def kappa_runs(a):
    """Terms of the GPU kappa arms (if --runs) and the saved WB2 NeuralGCM terms, on their common valid days."""
    import kappa_analysis as K

    terms, common = {}, None
    if a.runs:
        var, level, vi = K.VARS[a.kappa_var]
        mu, sd = data.climatology(var, level)

        def truth_fn(valid):
            tt, y = data.truth(var, level, str(valid[0])[:13], str(valid[-1])[:13], mu, sd)
            ti = np.searchsorted(tt, valid)
            assert (tt[ti] == valid).all()
            return tt[ti], y[ti].reshape(len(valid), -1)

        for kd in K.kappa_dirs(Path(a.runs).expanduser()):
            if a.arms and kd.name not in a.arms:
                continue
            inits, x = K.load_run(kd, vi)
            L, n_mem = x.shape[1], x.shape[2]
            z = K.standardize_run(x, inits, mu, sd).reshape(len(inits), L, n_mem, -1)
            f = data.fields_from_members(z, np.arange(n_mem // 2), np.arange(n_mem // 2, n_mem))
            t = K.terms_from_fields(f, inits, L, truth_fn)
            if not len(t["valid"]):
                print(f"  {kd.name}: no complete valid day yet; left out")
                continue
            terms[K.arm_key(kd.name)] = dict(binary=t["pooled"], cont=t["cont"], valid=t["valid"])
            common = t["valid"] if common is None else np.intersect1d(common, t["valid"])
            print(f"  {kd.name}: {len(t['valid'])} valid days, K={n_mem}, leads 1-{L}", flush=True)
    saved = ROOT / "results" / f"wb2_terms_{a.kappa_var}.npz"
    if saved.exists() and not a.no_wb2:
        for name, t in K.load_terms(saved).items():
            if a.runs and terms:
                L = next(iter(terms.values()))["cont"]["V"].shape[1]
                if t["cont"]["V"].shape[1] != L:
                    continue
            terms[name] = dict(binary=t["pooled"], cont=t["cont"], valid=t["valid"])
            common = t["valid"] if common is None else np.intersect1d(common, t["valid"])
    if not terms:
        raise SystemExit("nothing to decompose")
    out = {}
    for n, d in terms.items():
        ii = np.searchsorted(d["valid"], common)
        out[n] = {k: {kk: vv[ii] for kk, vv in d[k].items()} for k in ("binary", "cont")}
    return out, common, a.kappa_var + ("_kappa" if a.runs else "_wb2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--var", default="temperature")
    ap.add_argument("--level", type=int, default=850)
    ap.add_argument("--year", type=int, default=2020)
    ap.add_argument("--systems", nargs="+", default=None)
    ap.add_argument("--kappa-var", default=None, choices=["temperature850", "geopotential500"],
                    help="kappa design: saved WB2 NeuralGCM terms, plus the GPU arms with --runs")
    ap.add_argument("--runs", default=None, help="kappa run root with one folder per arm")
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--no-wb2", action="store_true", help="kappa design: leave out the saved WB2 NeuralGCM terms")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--block", type=int, default=14)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.kappa_var:
        terms, valid, tag = kappa_runs(a)
        base = "kappa_1" if "kappa_1" in terms else None
    else:
        terms, valid, tag = wb2_systems(a)
        base = None
    out = report(terms, valid, a.B, a.block, base)
    show(out)
    dest = Path(a.out) if a.out else ROOT / "results" / f"decompose_{tag}.json"
    dest.write_text(json.dumps(out, indent=1))
    print("wrote", dest)


if __name__ == "__main__":
    main()

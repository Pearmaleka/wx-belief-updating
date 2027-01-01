"""Paired comparison of two run roots arm by arm, e.g. the TF32 runs (~/ngcm_kappa) and the full-precision rerun.

python experiments/numerics_compare.py --a ~/ngcm_kappa --b ~/ngcm_fp32 --arms 1 1.5 p1.5 --var temperature850

For every arm in both roots: binary and continuous normalized excess movement (NEM) in each root and b minus a, and
the MSE of the ensemble mean, b over a. For every arm other than kappa = 1: its effect (arm minus kappa 1) in each
root and the change of that effect, b minus a. With --wb2-terms (default results/wb2_terms_<var>.npz when it
exists), kappa 1 of each root is also set against WeatherBench2's NeuralGCM ENS with 16 and 50 members. Everything
is computed on the valid days that every series covers, in one paired bootstrap over 14-day blocks; 95% intervals.
Runs may be partial: only valid days with all leads present in every arm of both roots enter.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import kappa_analysis as ka  # noqa: E402
from wxb import data, stats  # noqa: E402


def arm_terms(folder: Path, vi: int, mu, sd, truth_fn):
    inits, x = ka.load_run(folder, vi)
    L, K = x.shape[1], x.shape[2]
    z = ka.standardize_run(x, inits, mu, sd).reshape(len(inits), L, K, -1)
    f = data.fields_from_members(z, np.arange(K // 2), np.arange(K // 2, K))
    return ka.terms_from_fields(f, inits, L, truth_fn), L, K


def draw(t: dict, ii: np.ndarray) -> np.ndarray:
    """NEM of events, NEM of the continuous version and MSE of the mean on the valid days ii."""
    return np.array([stats.summarize(t["pooled"], ii)["nem_int"], stats.summarize(t["cont"], ii)["nem_int"],
                     t["cont"]["BS"][ii].sum() / t["cont"]["N"][ii].sum()])


def ci(x) -> list:
    return [float(v) for v in np.percentile(x, [2.5, 50, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="first run root, e.g. ~/ngcm_kappa (TF32)")
    ap.add_argument("--b", required=True, help="second run root, e.g. ~/ngcm_fp32 (full precision)")
    ap.add_argument("--arms", nargs="+", default=["1", "1.5", "p1.5"], help="arm folders; 1 is the reference")
    ap.add_argument("--var", default="temperature850", choices=list(ka.VARS))
    ap.add_argument("--wb2-terms", default=None, help="saved WB2 per-day terms (default results/wb2_terms_<var>.npz)")
    ap.add_argument("--block", type=int, default=14)
    ap.add_argument("--B", type=int, default=500)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    var, level, vi = ka.VARS[a.var]
    mu, sd = data.climatology(var, level)
    cache = {}

    def truth_fn(valid):
        key = (str(valid[0]), str(valid[-1]))
        if key not in cache:
            cache[key] = data.truth(var, level, str(valid[0])[:13], str(valid[-1])[:13], mu, sd)
        tt, y = cache[key]
        ti = np.searchsorted(tt, valid)
        assert (tt[ti] == valid).all()
        return tt[ti], y[ti].reshape(len(valid), -1)

    terms, design = {}, set()
    for tag, root in (("a", a.a), ("b", a.b)):
        for arm in a.arms:
            folder = Path(root).expanduser() / arm
            if not any(folder.glob("*.npz")):
                raise SystemExit(f"no run files in {folder}")
            t, L, K = arm_terms(folder, vi, mu, sd, truth_fn)
            terms[(tag, arm)] = t
            design.add((L, K))
    if len(design) != 1:
        raise SystemExit(f"the roots differ in design (leads, members): {sorted(design)}")
    (L, K), = design
    saved = Path(a.wb2_terms) if a.wb2_terms else ROOT / "results" / f"wb2_terms_{a.var}.npz"
    if saved.exists():
        for name, t in ka.load_terms(saved).items():
            if int(name.split("K")[1]) in (K, 50) and t["cont"]["V"].shape[1] == L:
                terms[("wb2", name)] = t
    common = None
    for t in terms.values():
        common = t["valid"] if common is None else np.intersect1d(common, t["valid"])
    if common is None or not len(common):
        raise SystemExit("no valid day that every series covers")
    idx = {k: np.searchsorted(t["valid"], common) for k, t in terms.items()}
    blocks = stats.blocks_from_valid(common, a.block)
    ub = np.unique(blocks)
    mem = [np.where(blocks == u)[0] for u in ub]
    rng = np.random.default_rng(0)
    est = {k: draw(t, idx[k]) for k, t in terms.items()}
    boot = {k: [] for k in terms}
    for _ in range(a.B):
        pick = np.concatenate([mem[i] for i in rng.integers(0, len(ub), len(ub))])
        for k, t in terms.items():
            boot[k].append(draw(t, idx[k][pick]))
    boot = {k: np.array(v) for k, v in boot.items()}
    res = dict(var=a.var, a=a.a, b=a.b, arms=a.arms, L=L, K=K, n_valid=int(len(common)),
               valid=f"{str(common[0])[:10]}..{str(common[-1])[:10]}", n_blocks=int(len(ub)), arm={}, effect={},
               wb2={})
    print(f"{a.var}: {len(common)} valid days {res['valid']} ({len(ub)} blocks of {a.block} d), K={K}, L={L}")
    print("  arm      NEM a            NEM b            b - a                       MSE b/a (cont)")
    for arm in a.arms:
        ea, eb, ba, bb = est[("a", arm)], est[("b", arm)], boot[("a", arm)], boot[("b", arm)]
        r = dict(nem_bin_a=float(ea[0]), nem_bin_b=float(eb[0]), nem_bin_a_ci=ci(ba[:, 0]), nem_bin_b_ci=ci(bb[:, 0]),
                 nem_bin_b_minus_a=float(eb[0] - ea[0]), nem_bin_b_minus_a_ci=ci(bb[:, 0] - ba[:, 0]),
                 nem_cont_a=float(ea[1]), nem_cont_b=float(eb[1]), nem_cont_b_minus_a_ci=ci(bb[:, 1] - ba[:, 1]),
                 mse_a=float(ea[2]), mse_b=float(eb[2]), mse_ratio_b_a=float(eb[2] / ea[2]),
                 mse_ratio_b_a_ci=ci(bb[:, 2] / ba[:, 2]))
        res["arm"][arm] = r
        q = r["nem_bin_b_minus_a_ci"]
        print(f"  {arm:6s} {ea[0]:+.3f}           {eb[0]:+.3f}           {eb[0] - ea[0]:+.3f} "
              f"[{q[0]:+.3f}, {q[2]:+.3f}]   {eb[2] / ea[2]:.3f} [{r['mse_ratio_b_a_ci'][0]:.3f}, "
              f"{r['mse_ratio_b_a_ci'][2]:.3f}]")
    if "1" in a.arms:
        print("  effect (arm - kappa 1)      in a                       in b                       change b - a")
        for arm in a.arms:
            if arm == "1":
                continue
            fa = boot[("a", arm)][:, 0] - boot[("a", "1")][:, 0]
            fb = boot[("b", arm)][:, 0] - boot[("b", "1")][:, 0]
            xa = est[("a", arm)][0] - est[("a", "1")][0]
            xb = est[("b", arm)][0] - est[("b", "1")][0]
            res["effect"][arm] = dict(a=float(xa), a_ci=ci(fa), b=float(xb), b_ci=ci(fb), change=float(xb - xa),
                                      change_ci=ci(fb - fa))
            qa, qb, qc = ci(fa), ci(fb), ci(fb - fa)
            print(f"  {arm:6s} binary              {xa:+.3f} [{qa[0]:+.3f}, {qa[2]:+.3f}]   {xb:+.3f} [{qb[0]:+.3f}, "
                  f"{qb[2]:+.3f}]   {xb - xa:+.3f} [{qc[0]:+.3f}, {qc[2]:+.3f}]")
        if {"1.5", "p1.5"} <= set(a.arms):  # the news part: kappa 1.5 minus the placebo of the same size
            fa = boot[("a", "1.5")][:, 0] - boot[("a", "p1.5")][:, 0]
            fb = boot[("b", "1.5")][:, 0] - boot[("b", "p1.5")][:, 0]
            xa = est[("a", "1.5")][0] - est[("a", "p1.5")][0]
            xb = est[("b", "1.5")][0] - est[("b", "p1.5")][0]
            res["effect"]["1.5_minus_p1.5"] = dict(a=float(xa), a_ci=ci(fa), b=float(xb), b_ci=ci(fb),
                                                   change=float(xb - xa), change_ci=ci(fb - fa))
            qa, qb, qc = ci(fa), ci(fb), ci(fb - fa)
            print(f"  1.5 - p1.5 binary          {xa:+.3f} [{qa[0]:+.3f}, {qa[2]:+.3f}]   {xb:+.3f} [{qb[0]:+.3f}, "
                  f"{qb[2]:+.3f}]   {xb - xa:+.3f} [{qc[0]:+.3f}, {qc[2]:+.3f}]")
        for k in [k for k in terms if k[0] == "wb2"]:
            w, bw = est[k], boot[k]
            for tag in ("a", "b"):
                d = bw[:, 0] - boot[(tag, "1")][:, 0]
                res["wb2"][f"{k[1]}_minus_{tag}_kappa1"] = dict(nem_bin=float(w[0] - est[(tag, '1')][0]), ci=ci(d),
                                                                mse_ratio=float(w[2] / est[(tag, "1")][2]))
                q = ci(d)
                print(f"  {k[1]} minus kappa 1 of {tag}: NEM {w[0] - est[(tag, '1')][0]:+.3f} [{q[0]:+.3f}, "
                      f"{q[2]:+.3f}], MSE ratio {w[2] / est[(tag, '1')][2]:.3f}")
    out = Path(a.out) if a.out else ROOT / "results" / f"numerics_compare_{a.var}.json"
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()

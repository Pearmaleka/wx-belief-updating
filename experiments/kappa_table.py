"""LaTeX rows of the initialization-experiment table from experiments/kappa_analysis.py output (no hand-typed numbers).

    python experiments/kappa_table.py results/kappa28_fp32_temperature850.json "2.8$^\\circ$ T850"

One row per arm in the file's order, kappa arms by kappa, then the placebo and kappa minus placebo: binary NEM with
its 95% interval, its change from kappa = 1 (bootstrap median and interval), and the MSE of the ensemble mean
relative to kappa = 1 (all leads; median and interval). Prints a compact check line per arm to stderr as well.
"""

import json
import sys


def f(x, nd=3, sign=True):
    return f"${x:+.{nd}f}$" if sign else f"{x:.{nd}f}"


def ci(est, lo, hi, nd=3, sign=True):
    return f"{f(est, nd, sign)} [{f(lo, nd, sign)}, {f(hi, nd, sign)}]"


def main():
    path, label = sys.argv[1], sys.argv[2]
    out = json.loads(open(path).read())
    arms = [k for k in out if k.startswith("kappa_")]
    arms.sort(key=lambda k: float(k.split("_")[1]))
    placebo = [k for k in out if k.startswith("placebo_")]
    first = True
    for k in arms + placebo:
        v = out[k]
        name = f"$\\kappa={k.split('_')[1]}$" if k.startswith("kappa_") else "placebo"
        nem = ci(v["nem_bin"], *v["nem_bin_ci"])
        if "nem_bin_minus_kappa_1_ci" in v:
            lo, med, hi = v["nem_bin_minus_kappa_1_ci"]
            change = ci(med, lo, hi)
            lo, med, hi = v["mse_ratio_kappa_1_ci"]
            mse = ci(med, lo, hi, sign=False)
        else:
            change = mse = "--"
        print(f"{label if first else ''} & {name} & {nem} & {change} & {mse} \\\\")
        first = False
        print(f"{k}: n_valid {v.get('n_valid')} NEM {v['nem_bin']:+.3f}", file=sys.stderr)
        for kk, cc in v.items():
            if kk.endswith("_minus_placebo_ci"):
                twin = kk[: -len("_minus_placebo_ci")].split("_")[1]
                lo, med, hi = cc["nem_bin"]
                mlo, mmed, mhi = cc["mse_ratio"]
                mse = ci(mmed, mlo, mhi, sign=False)
                print(f" & $\\kappa={twin}$ minus placebo & & {ci(med, lo, hi)} & {mse} \\\\")


if __name__ == "__main__":
    main()

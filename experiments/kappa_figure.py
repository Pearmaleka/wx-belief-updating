"""Figure of the initialization experiment split by 1 + NEM = F_cal / (1 + 2 beta_bar).

Reads results/decompose_kappa_runs.txt (the log of experiments/decompose.py on the kappa runs, binary events) and
writes results/figures/kappa_mechanism.png at the width of one column of a two-column page (about 3.1 in).

python experiments/kappa_figure.py
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NUM = r"([+-]?\d+\.\d+)"
PAT = re.compile(rf"^\s+(kappa_[\d.]+|placebo_[\d.]+)\s+binary\s+NEM {NUM} \[{NUM}, {NUM}\]"
                 rf" = F_cal {NUM} \[{NUM}, {NUM}\] / \(1 \+ 2 beta_bar\), beta_bar {NUM} \[{NUM}, {NUM}\]")


def read(path: Path) -> dict:
    data, root, var = {}, None, None
    for ln in path.read_text().splitlines():
        m = re.match(r"== \S*/(ngcm(?:28)?_kappa) (\w+)", ln)
        if m:
            root, var = ("2.8" if "28" in m.group(1) else "1.4"), m.group(2)
            continue
        m = PAT.match(ln)
        if m:
            v = list(map(float, m.groups()[1:]))
            data[(root, var, m.group(1))] = dict(nem=v[0:3], fcal=v[3:6], beta=v[6:9])
    return data


def main():
    data = read(ROOT / "results" / "decompose_kappa_runs.txt")
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight", "xtick.direction": "out", "ytick.direction": "out"})
    fig, axes = plt.subplots(3, 2, figsize=(3.0, 4.5), sharex=True, sharey="row", layout="constrained")
    style = {"1.4": dict(color="#0072B2", marker="o", dx=-0.018, px=1.61, label="1.4° (sticky)"),
             "2.8": dict(color="#D55E00", marker="s", dx=0.018, px=1.68, label="2.8° (jumpy)")}
    rows = [("nem", "Excess movement", 0.0), ("beta", r"Error slope $\bar\beta$", 0.0),
            ("fcal", r"Calibration $F_{\mathrm{cal}}$", 1.0)]
    cols = [("temperature850", "T850"), ("geopotential500", "Z500")]
    for j, (var, vname) in enumerate(cols):
        for i, (q, ylab, ref) in enumerate(rows):
            ax = axes[i, j]
            ax.axhline(ref, color="#9A9A9A", lw=0.6, ls="--", zorder=0)
            for r, st in style.items():
                ks = sorted(float(k.split("_")[1]) for (rr, vv, k) in data
                            if rr == r and vv == var and k.startswith("kappa"))
                y = np.array([data[(r, var, f"kappa_{k:g}")][q] for k in ks])
                ax.errorbar(np.array(ks) + st["dx"], y[:, 0], yerr=[y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]],
                            color=st["color"], marker=st["marker"], ms=3.5, lw=1.0, elinewidth=0.8, capsize=0, zorder=3)
                p = data[(r, var, "placebo_1.5")][q]
                ax.errorbar([st["px"]], [p[0]], yerr=[[p[0] - p[1]], [p[2] - p[0]]], color=st["color"],
                            marker=st["marker"], mfc="white", ms=3.5, lw=0, elinewidth=0.8, capsize=0, zorder=3)
            if i == 0:
                ax.set_title(vname, loc="center")
            if j == 0:
                ax.set_ylabel(ylab)
            ax.set_xticks([0.5, 1.0, 1.5])
            ax.set_xticklabels(["0.5", "1", "1.5"])
            ax.margins(x=0.06, y=0.08)
    for ax, letter in zip(axes.flat, "abcdef", strict=True):
        ax.text(-0.02, 1.03, letter, transform=ax.transAxes, fontweight="bold", fontsize=9, ha="right", va="bottom")
    fig.supxlabel(r"Weight on the analysis increment $\kappa$", fontsize=8)
    handles = [Line2D([], [], color=st["color"], marker=st["marker"], ms=3.5, lw=1.0, label=st["label"])
               for st in style.values()]
    handles.append(Line2D([], [], color="#555555", marker="o", mfc="white", ms=3.5, lw=0, label="placebo"))
    fig.legend(handles=handles, loc="outside upper center", ncols=3, columnspacing=0.8, handletextpad=0.3,
               handlelength=1.4)
    out = ROOT / "results" / "figures" / "kappa_mechanism.png"
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()

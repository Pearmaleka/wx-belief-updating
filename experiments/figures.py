"""Figures for the README and paper draft (results/figures/*.png)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = R / "figures"
OUT.mkdir(exist_ok=True)

COL = {"ifs_ens": "#4D4D4D", "gencast": "#0072B2", "ngcm_ens": "#D55E00", "fgn": "#009E73"}
NAME = {"ifs_ens": "IFS ENS (physics)", "gencast": "GenCast", "ngcm_ens": "NeuralGCM ENS", "fgn": "FGN"}
# the verifying analysis matching each system's initial conditions
TRUTH = {"ifs_ens": "_hres_t0", "fgn": "_hres_t0", "gencast": "", "ngcm_ens": ""}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.6, "axes.axisbelow": True})


def load(name):
    return json.loads((R / name).read_text())


def fig_nem_by_lead():
    panels = [("temperature850", 2020, "T850, 2020"), ("geopotential500", 2020, "Z500, 2020"),
              ("temperature850", 2022, "T850, 2022")]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
    for ax, (tag, year, title) in zip(axes, panels, strict=True):
        r = load(f"pilot_{tag}_{year}.json")["systems"]
        for s in ("ifs_ens", "gencast", "ngcm_ens", "fgn"):
            if s not in r:
                continue
            y = np.array(r[s]["pooled"]["nem_lead"])
            lo, hi = (np.array(x) for x in r[s]["pooled"]["nem_lead_ci"])
            x = np.arange(1, len(y) + 1)
            ax.fill_between(x, lo, hi, color=COL[s], alpha=0.15, lw=0)
            ax.plot(x, y, color=COL[s], lw=2, label=NAME[s])
            ax.text(x[-1] + 0.3, y[-1], NAME[s].split(" (")[0], color="#333333", fontsize=7.5, va="center")
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.set_xlabel("step: lead (L+1) -> L days, L =")
        ax.set_xlim(0.5, 17.5)
        ax.set_xticks([1, 4, 7, 10, 14])
    axes[0].set_ylabel("normalized excess movement")
    handles = [plt.Line2D([], [], color=COL[s], lw=2) for s in COL]
    fig.legend(handles, [NAME[s] for s in COL], loc="upper right", ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(0.995, 0.995))
    fig.suptitle("Belief movement relative to uncertainty reduction (0 = rational; 95% bands)",
                 x=0.01, y=0.985, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "nem_by_lead.png", dpi=160)
    plt.close(fig)


def fig_static_dynamic():
    rows = []
    m20 = load("mechanism_temperature850_2020.json")
    m20h = load("mechanism_temperature850_2020_hres_t0.json")
    m22h = load("mechanism_temperature850_2022_hres_t0.json")
    src = {"ifs_ens": (m20h, "2020"), "gencast": (m20, "2020"), "ngcm_ens": (m20, "2020"), "fgn": (m22h, "2022")}
    for s, (m, yr) in src.items():
        rows.append((s, yr, m[s]))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), sharey=True)
    for ax, (keys, title) in zip(axes, [(("cont_raw", "cont_bias_amp_spread"), "Continuous (mean and spread)"),
                                       (("bin_raw", "bin_recal"), "Events (|anomaly| > 1 sd)")], strict=True):
        for i, (s, _yr, m) in enumerate(rows):
            for j, k in enumerate(keys):
                v, ci = m[k]["nem"], m[k]["ci"]
                xpos = i + (j - 0.5) * 0.36
                ax.bar(xpos, v, width=0.34, color=COL[s], alpha=1.0 if j else 0.45, edgecolor="white", lw=1)
                ax.plot([xpos, xpos], ci, color="#333333", lw=1)
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels([f"{NAME[s].split(' (')[0]}\n{yr}" for s, yr, _ in rows], fontsize=8)
        ax.set_title(title, loc="left", fontsize=9.5)
    axes[0].set_ylabel("normalized excess movement (test half-year)")
    axes[1].text(0.99, 0.02, "light: raw   dark: after per-lead recalibration", transform=axes[1].transAxes,
                 ha="right", fontsize=7.5, color="#555555")
    fig.tight_layout()
    fig.savefig(OUT / "static_vs_dynamic.png", dpi=160)
    plt.close(fig)


def fig_beta():
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), sharey=True)
    for ax, (year, systems) in zip(axes, [(2020, ("ifs_ens", "gencast", "ngcm_ens")), (2022, ("ifs_ens", "fgn"))],
                                   strict=True):
        for s in systems:
            r = load(f"pilot_temperature850_{year}{TRUTH[s]}.json")["systems"][s]["cont"]
            y = np.array(r["beta"])
            lo, hi = (np.array(x) for x in r["beta_ci"])
            x = np.arange(1, len(y) + 1)
            ax.fill_between(x, lo, hi, color=COL[s], alpha=0.15, lw=0)
            ax.plot(x, y, color=COL[s], lw=2, label=NAME[s])
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_title(f"T850, {year}", loc="left", fontsize=9.5)
        ax.set_xlabel("lead of the newer forecast (days)")
        ax.legend(frameon=False, fontsize=7.5)
    axes[0].set_ylabel("CG slope: error on latest revision")
    fig.suptitle("Revisions predict errors: > 0 under-reaction, < 0 over-reaction (verified against the"
                 " analysis each system starts from)", x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "cg_beta.png", dpi=160)
    plt.close(fig)


def fig_naive():
    n20, n22 = load("naive_temperature850_2020.json"), load("naive_temperature850_2022.json")
    rows = [(s, "2020", n20[s]) for s in ("ifs_ens", "gencast", "ngcm_ens")] + [("fgn", "2022", n22["fgn"])]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for i, (s, _yr, v) in enumerate(rows):
        ax.bar(i - 0.18, v["naive"]["binary"], width=0.34, color=COL[s], alpha=0.45, edgecolor="white")
        ax.bar(i + 0.18, v["corrected"]["binary"], width=0.34, color=COL[s], edgecolor="white")
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([f"{NAME[s].split(' (')[0]}\n{yr}" for s, yr, _ in rows], fontsize=8)
    ax.set_ylabel("normalized excess movement")
    ax.set_title("Naive full-ensemble estimate (light) vs split-half (dark)", loc="left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "naive_vs_corrected.png", dpi=160)
    plt.close(fig)


def fig_ensemble_size():
    r = load("ensemble_size_temperature850_2020.json")
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    for s in ("ifs_ens", "gencast", "ngcm_ens"):
        ks = sorted(int(k) for k in r[s])
        ax.plot(ks, [r[s][str(k)]["naive"] for k in ks], color=COL[s], lw=1.5, ls="--", marker="o", ms=4)
        ax.plot(ks, [r[s][str(k)]["split_half"] for k in ks], color=COL[s], lw=2, marker="o", ms=4,
                label=NAME[s])
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_yscale("symlog", linthresh=0.3)
    ticks = [-0.2, -0.1, 0, 0.1, 0.3, 1, 3]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.set_xlabel("members used (random subset)")
    ax.set_ylabel("normalized excess movement")
    ax.set_title("Naive (dashed) vs split-half (solid), T850 2020", loc="left", fontsize=9.5)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "ensemble_size.png", dpi=160)
    plt.close(fig)


def fig_fingerprint():
    runs = [("temperature850", 2020, "T850 2020"), ("geopotential500", 2020, "Z500 2020"),
            ("wind_speed850", 2020, "WS850 2020"), ("specific_humidity700", 2020, "Q700 2020"),
            ("2m_temperature", 2020, "T2m 2020"), ("temperature850", 2022, "T850 2022"),
            ("2m_temperature", 2022, "T2m 2022")]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    off = {"ifs_ens": -0.21, "gencast": -0.07, "ngcm_ens": 0.07, "fgn": 0.21}
    for i, (tag, yr, _label) in enumerate(runs):
        f = R / f"pilot_{tag}_{yr}.json"
        if not f.exists():
            continue
        r = load(f.name)["systems"]
        for s, v in r.items():
            lo, hi = v["pooled"]["nem_int_ci"]
            ax.plot([i + off[s]] * 2, [lo, hi], color=COL[s], lw=1.5)
            ax.plot(i + off[s], v["pooled"]["nem_int"], "o", color=COL[s], ms=5,
                    label=NAME[s] if i == 0 or (s == "fgn" and yr == 2022 and tag == "temperature850") else None)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels([r[2] for r in runs], fontsize=8)
    ax.set_ylabel("normalized excess movement")
    ax.set_title("Every variable, every year: the same ordering (95% intervals)", loc="left", fontsize=9.5)
    ax.set_ylim(-0.33, 0.19)
    h, lab = ax.get_legend_handles_labels()
    keep = dict(zip(lab, h, strict=True))
    ax.legend(keep.values(), keep.keys(), frameon=False, fontsize=7.5, ncol=4, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "fingerprint.png", dpi=160)
    plt.close(fig)


def fig_tsfm():
    r = load("tsfm_pooled.json")
    halves = [load("tsfm_pilot.json"), load("tsfm_replication.json")]
    order = ["auto-ets", "random-walk", "chronos-bolt-small", "chronos-2", "tirex", "timesfm-2.5", "moirai-2"]
    label = {"auto-ets": "AutoETS", "random-walk": "random walk", "chronos-bolt-small": "Chronos-Bolt",
             "chronos-2": "Chronos-2", "tirex": "TiRex", "timesfm-2.5": "TimesFM-2.5", "moirai-2": "Moirai-2"}
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    for i, m in enumerate(order):
        v = r[m]
        tsfm = m not in ("auto-ets", "random-walk")
        col = "#7A4FB0" if tsfm else "#8C8C8C"
        ax.plot(v["ci"]["nem_int"], [i, i], color=col, lw=1.5)
        ax.plot(v["est"]["nem_int"], i, "o", color=col, ms=6)
        for h, mk in zip(halves, ("^", "v"), strict=True):
            ax.plot(h[m]["est"]["nem_int"], i + 0.25, mk, color=col, ms=4, mfc="none", mew=1)
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([label[m] for m in order], fontsize=8.5)
    ax.set_xlabel("normalized excess movement (0 = rational)")
    ax.set_title("TSFMs (purple) vs references (grey); 1264 series, halves as triangles", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "tsfm.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    fig_tsfm()
    fig_fingerprint()
    fig_ensemble_size()
    fig_nem_by_lead()
    fig_static_dynamic()
    fig_beta()
    fig_naive()
    print("figures in", OUT)

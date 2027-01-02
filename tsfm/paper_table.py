"""LaTeX rows of the write-up's TSFM table, from the result files (so that no number is typed by hand).

    python3 -I tsfm/paper_table.py

Columns: real-series NEM with a bootstrap-over-series 95% interval (results/tsfm_clustered.json); on the model's own
draws, NEM_Q and NEM_Q on beliefs in [0.1, 0.9] with their intervals over series (results/selfgen_summary.json, as in
the appendix table), NEM_Q minus AutoETS's from a paired bootstrap over series (results/selfgen_vs_ets.json), and the
share of the model's own targets outside its first-origin 10-90% interval (results/selfgen_summary.json).
"""

import json
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"
ROWS = [("Chronos-Bolt", "chronos-bolt-small", "chronos-bolt-small_M4"), ("Chronos-2", "chronos-2", "chronos-2_M4"),
        ("TiRex", "tirex", "tirex_M4"), ("TimesFM-2.5", "timesfm-2.5", "timesfm-2.5_M4"),
        ("Moirai-2", "moirai-2", "moirai-2_M4"), None, ("AutoETS", "auto-ets", "auto-ets_M4"),
        ("Random walk", "random-walk", "rw_M4")]


def f(x):
    return f"${x:+.2f}$".replace("+0.00", "0.00").replace("-0.00", "0.00")


def ci(est, lo_hi):
    return f"{f(est)} [{f(lo_hi[0])}, {f(lo_hi[1])}]"


def main():
    real = json.loads((RES / "tsfm_clustered.json").read_text())["models"]
    vs = json.loads((RES / "selfgen_vs_ets.json").read_text())
    summ = json.loads((RES / "selfgen_summary.json").read_text())
    for row in ROWS:
        if row is None:
            print("\\midrule")
            continue
        name, rkey, tag = row
        r, q, x = real[rkey], summ[tag], summ[tag]["exploratory"]
        mid, out = x["mid_0.1_0.9"], x["pit_self"]["outside_10_90"]
        v = vs[tag] if rkey != "auto-ets" else None
        minus = "--" if v is None else ci(v["minus_ets"], v["minus_ets_ci"])
        cells = [ci(r["nem"], r["ci_series"]), ci(q["est"]["nem_q"], q["ci_series"]["nem_q"]), minus,
                 ci(mid["nem_q"], mid["nem_q_ci"]), f"{100 * out:.0f}\\%"]
        print(f"{name} & " + " & ".join(cells) + " \\\\")


if __name__ == "__main__":
    main()

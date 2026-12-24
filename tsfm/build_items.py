"""Rolling-origin items for the TSFM belief-updating pilot (tsfm/PLAN.md)."""

import pickle
import sys
from pathlib import Path

import numpy as np

MONO = Path("/home/claude/monoculture")
HALF = sys.argv[1] if len(sys.argv) > 1 else "even"  # "even" = pre-registered sample, "odd" = replication
OUT = Path(__file__).resolve().parents[1] / "data" / ("tsfm_items.pkl" if HALF == "even" else "tsfm_items_odd.pkl")
S = 8
KEEP = ("config", "series", "window", "freq", "season", "scale")


def main():
    with open(MONO / "results" / "items.pkl", "rb") as f:
        items = pickle.load(f)
    base = [it for it in items if len(it["future"]) >= S and np.any(np.asarray(it["context"]) != 0)]
    base = base[::2] if HALF == "even" else base[1::2]
    out = []
    for b, it in enumerate(base):
        x = np.asarray(it["context"], dtype=np.float64)
        full = np.r_[x, np.asarray(it["future"], dtype=np.float64)]
        n = len(x)
        for s in range(S):
            out.append({**{k: it[k] for k in KEEP}, "context": x[: n - s], "future": full[n - s: n - s + S],
                        "base": b, "shift": s, "c": x[n - S], "y": full[n]})
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "wb") as f:
        pickle.dump(out, f)
    print(f"{len(base)} base items, {len(out)} rolling-origin items -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())

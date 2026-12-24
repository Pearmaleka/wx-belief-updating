"""Extract half-ensemble event frequencies and moments for one or more systems.

python experiments/extract.py --systems ifs_ens gencast ngcm_ens --var temperature --level 850 --year 2020
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wxb import data  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=["ifs_ens", "gencast", "ngcm_ens"])
    ap.add_argument("--var", default="temperature")
    ap.add_argument("--level", type=int, default=850)
    ap.add_argument("--year", type=int, default=2020)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--members", action="store_true", help="store every member (float16) instead of halves")
    a = ap.parse_args()
    level = a.level if a.level > 0 else None
    tag = f"{a.var}{level or ''}"
    data.climatology(a.var, level)
    print("climatology ready", flush=True)
    for s in a.systems:
        if a.members:
            out = data.DATA / f"members_{s}_{a.year}_{tag}"
            if not (out / "COMPLETE").exists():
                data.extract_members(s, a.var, level, a.year, range(24, 361, 24), out, threads=a.threads)
            print(s, "members complete", flush=True)
            continue
        out = data.DATA / f"{s}_{a.year}_{tag}"
        if (out / "COMPLETE").exists():
            print(s, "already complete", flush=True)
            continue
        data.extract(s, a.var, level, a.year, range(24, 361, 24), out, threads=a.threads)
        print(s, "complete", flush=True)


if __name__ == "__main__":
    main()

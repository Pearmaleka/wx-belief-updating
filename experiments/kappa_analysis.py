"""Analyse the GPU runs of gpu/run_neuralgcm_kappa.py: excess movement, CG slope and skill per kappa.

python experiments/kappa_analysis.py --runs path/to/ngcm_kappa --var temperature850
python experiments/kappa_analysis.py --wb2-only --var temperature850     # WeatherBench2 baseline alone

Each run directory holds <kappa>/<YYYYMMDD>.npz with x of shape (member, lead 0..L, var, 64, 32), one file per
00z init. Runs may be partial: missing inits are skipped and only valid days with every lead present are used.

The WeatherBench2 NeuralGCM ENS forecasts are cut to the same design (00z inits, leads 1..L days, the same valid
days) as a baseline for kappa = 1: with the first K members (the GPU run's ensemble size, split K/2 + K/2), and with
all 50 members where the member extract exists (T850); for Z500 only the 25 + 25 half-ensemble fields exist.

The WB2 extracts are gigabytes and stay where they were made. `--wb2-only` on the full design also saves the
baseline's per-valid-day sums to results/wb2_terms_<var>.npz (kilobytes). A run on a machine without the extracts
(the GPU cluster) reads that file instead, so kappa = 1 and WB2 are compared on the same days in one paired
bootstrap. Differences are against kappa = 1: NEM differences, and MSE and Brier ratios (also MSE by lead).
Placebo folders p<k> (see gpu/README.md) enter as placebo_<k>, with kappa_<k> minus placebo_<k> reported.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wxb import data, stats  # noqa: E402

VARS = {"temperature850": ("temperature", 850, 0), "geopotential500": ("geopotential", 500, 1)}
DAY = np.timedelta64(1, "D")
LAT = np.linspace(-87.1875, 87.1875, 32)
W = np.cos(np.deg2rad(np.broadcast_to(LAT, (64, 32)).reshape(-1)))


def kappa_dirs(root: Path) -> list:
    """Run folders in order: kappas (named by the number), then placebo arms (p<number>); others are ignored."""
    found = []
    for p in root.iterdir():
        placebo = p.name.startswith("p")
        try:
            k = float(p.name[1:] if placebo else p.name)
        except ValueError:
            continue
        if p.is_dir() and any(p.glob("*.npz")):
            found.append((placebo, k, p))
    return [p for _, _, p in sorted(found)]


def arm_key(name: str) -> str:
    return f"placebo_{name[1:]}" if name.startswith("p") else f"kappa_{name}"


def load_run(d: Path, vi: int):
    """Raw forecasts of one kappa: daily 00z inits (first..last file), (n_init, L, K, 64, 32), NaN where missing."""
    files = sorted(d.glob("*.npz"))
    inits = np.array([np.datetime64(f"{f.stem[:4]}-{f.stem[4:6]}-{f.stem[6:]}T00", "ns") for f in files])
    full = np.arange(inits[0], inits[-1] + DAY, DAY).astype("datetime64[ns]")
    x0 = np.load(files[0])["x"]
    K, L = x0.shape[0], x0.shape[1] - 1
    arr = np.full((len(full), L, K, 64, 32), np.nan, np.float32)
    pos = {t: i for i, t in enumerate(full)}
    for f, t in zip(files, inits, strict=True):
        arr[pos[t]] = np.moveaxis(np.load(f)["x"][:, 1:, vi].astype(np.float32), 1, 0)  # (lead, member, lon, lat)
    return full, arr


def standardize_run(x, inits, mu, sd):
    z = np.empty_like(x)
    for j in range(x.shape[1]):
        z[:, j] = data.standardize(x[:, j], inits + (j + 1) * DAY, mu, sd)
    return z


def terms_from_fields(f: dict, inits: np.ndarray, L: int, truth_fn, keep_valid=None):
    """Half-ensemble fields (n_init, L, G) on daily 00z inits -> per-valid-day sums for NEM, CG and skill."""
    st = {k: stats.to_streams(np.asarray(v, dtype=np.float32), L, per_day=1) for k, v in f.items()}
    valid = inits[L - 1:] + DAY
    ok = np.isfinite(st["mA"]).all(axis=(1, 2)) & np.isfinite(st["mB"]).all(axis=(1, 2))
    if keep_valid is not None:
        ok &= np.isin(valid, keep_valid)
    st = {k: v[ok] for k, v in st.items()}
    valid = valid[ok]
    tt, y = truth_fn(valid)
    o_hi, o_lo = (y > data.THRESH).astype(np.float32), (y < -data.THRESH).astype(np.float32)
    hi = stats.binary_terms(st["pA_hi"], st["pB_hi"], o_hi, W)
    lo = stats.binary_terms(st["pA_lo"], st["pB_lo"], o_lo, W)
    pooled = {k: hi[k] + lo[k] for k in hi}
    cont = stats.continuous_terms(st["mA"], st["mB"], st["s2A"], st["s2B"], y, W)
    return dict(pooled=pooled, cont=cont, valid=valid)


def wb2_baseline(tag: str, var_idx_K: int, inits_wanted: np.ndarray, L: int):
    """WeatherBench2 NeuralGCM ENS cut to the run design. Returns {name: half-ensemble fields (n_init, L, G)}."""
    out = {}
    md = data.DATA / f"members_ngcm_ens_2020_{tag}"
    fd = data.DATA / f"ngcm_ens_2020_{tag}"
    if (md / "COMPLETE").exists():
        it = np.load(md / "init_times.npy")
        rows = np.searchsorted(it, inits_wanted)
        assert (it[rows] == inits_wanted).all(), "WB2 extract lacks some inits"
        z = np.load(md / "members.npy", mmap_mode="r")
        sub = np.asarray(z[rows, :L]).astype(np.float32).reshape(len(rows), L, z.shape[2], -1)
        K = var_idx_K
        out[f"wb2_K{K}"] = data.fields_from_members(sub[:, :, :K], np.arange(K // 2), np.arange(K // 2, K))
        out["wb2_K50"] = data.fields_from_members(sub, np.arange(25), np.arange(25, 50))
    elif (fd / "COMPLETE").exists():
        it = np.load(fd / "init_times.npy")
        rows = np.searchsorted(it, inits_wanted)
        assert (it[rows] == inits_wanted).all(), "WB2 extract lacks some inits"
        out["wb2_K50"] = {k: np.asarray(np.load(fd / f"{k}.npy", mmap_mode="r")[rows, :L]).reshape(len(rows), L, -1)
                          for k in data.FIELDS}
    return out


def save_terms(path: Path, terms: dict, names) -> None:
    """Per-valid-day sums of the named systems, so a run on another machine can be paired with them day by day."""
    out = {}
    for n in names:
        out[f"{n}__valid"] = terms[n]["valid"].astype("datetime64[ns]").astype(np.int64)
        for kind in ("pooled", "cont"):
            for k, v in terms[n][kind].items():
                out[f"{n}__{kind}__{k}"] = np.asarray(v, np.float64)
    np.savez_compressed(path, **out)


def load_terms(path: Path) -> dict:
    z = np.load(path)
    terms = {}
    for key in z.files:
        n, *rest = key.split("__")
        t = terms.setdefault(n, dict(pooled={}, cont={}))
        if rest == ["valid"]:
            t["valid"] = z[key].astype("datetime64[ns]")
        else:
            t[rest[0]][rest[1]] = z[key]
    return terms


def restrict(t: dict, keep: np.ndarray) -> dict:
    ok = np.isin(t["valid"], keep)
    return dict(pooled={k: v[ok] for k, v in t["pooled"].items()},
                cont={k: v[ok] for k, v in t["cont"].items()}, valid=t["valid"][ok])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=None, help="run directory with one sub-folder per kappa")
    ap.add_argument("--var", default="temperature850", choices=list(VARS))
    ap.add_argument("--wb2-only", action="store_true", help="baseline only, on the planned design")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="2020-03-31")
    ap.add_argument("--lead-days", type=int, default=10)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--block", type=int, default=14, help="bootstrap block length in days")
    ap.add_argument("--B", type=int, default=500)
    ap.add_argument("--wb2-terms", default=None, help="saved WB2 per-day terms to pair with, in place of the "
                    "extracts (default: results/wb2_terms_<var>.npz, used where the extracts are missing)")
    ap.add_argument("--out", default=None, help="output JSON (default results/<kappa|wb2_baseline>_<var>.json)")
    ap.add_argument("--arms", nargs="+", default=None,
                    help="run folders to use, e.g. 1 1.5 (default all). Only valid days every arm covers enter, so "
                         "leave out arms that are still being computed")
    a = ap.parse_args()
    var, level, vi = VARS[a.var]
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

    terms, meta = {}, {}
    common = None
    if not a.wb2_only:
        for kd in kappa_dirs(Path(a.runs)):
            if a.arms and kd.name not in a.arms:
                continue
            inits, x = load_run(kd, vi)
            L, K = x.shape[1], x.shape[2]
            have = set(inits.astype("datetime64[D]").tolist())
            day = np.timedelta64(1, "D")
            if not any(all(v - j * day in have for j in range(1, L + 1)) for v in {u + day for u in have}):
                print(f"  {kd.name}: no valid day with all {L} leads yet ({len(inits)} inits); left out")
                continue
            z = standardize_run(x, inits, mu, sd).reshape(len(inits), L, K, -1)
            f = data.fields_from_members(z, np.arange(K // 2), np.arange(K // 2, K))
            t = terms_from_fields(f, inits, L, truth_fn)
            name = arm_key(kd.name)
            terms[name], meta[name] = t, dict(K=int(K), L=int(L), inits=f"{inits[0]}..{inits[-1]}")
            common = t["valid"] if common is None else np.intersect1d(common, t["valid"])
        a.lead_days, a.K = L, K
    L = a.lead_days
    if common is None:
        inits_w = np.arange(np.datetime64(a.start), np.datetime64(a.end) + DAY, DAY).astype("datetime64[ns]")
    else:
        inits_w = np.arange(common[0] - L * DAY, common[-1], DAY).astype("datetime64[ns]")
    saved = Path(a.wb2_terms) if a.wb2_terms else ROOT / "results" / f"wb2_terms_{a.var}.npz"
    wb2 = {} if a.wb2_terms else wb2_baseline(a.var, a.K, inits_w, L)
    for name, f in wb2.items():
        terms[name] = terms_from_fields(f, inits_w, L, truth_fn, keep_valid=common)
        meta[name] = dict(K=int(name.split("K")[1]), L=int(L), inits=f"{inits_w[0]}..{inits_w[-1]}")
    if a.wb2_only and wb2 and (a.start, a.end) == ("2020-01-01", "2020-03-31"):
        save_terms(saved, terms, list(wb2))
    elif not wb2 and common is not None and saved.exists():
        for name, t in load_terms(saved).items():
            K = int(name.split("K")[1])
            if K in (a.K, 50) and t["cont"]["V"].shape[1] == L:
                terms[name] = restrict(t, common)
                meta[name] = dict(K=K, L=int(L), inits=f"saved per-day terms ({saved.name})")
    if not terms:
        raise SystemExit("nothing to analyse: no runs, no WB2 extract and no saved WB2 terms")
    for t in terms.values():
        common = t["valid"] if common is None else np.intersect1d(common, t["valid"])
    keys = list(terms)
    idx_of = {k: np.searchsorted(terms[k]["valid"], common) for k in keys}
    out = {}
    for k in keys:
        t = terms[k]
        ii = idx_of[k]
        r = {n: stats.summarize(t[n], ii) for n in ("pooled", "cont")}
        out[k] = dict(meta[k], n_valid=int(len(common)), valid=f"{common[0]}..{common[-1]}",
                      nem_bin=float(r["pooled"]["nem_int"]), nem_cont=float(r["cont"]["nem_int"]),
                      nem_bin_lead=r["pooled"]["nem_lead"].tolist(), beta_cont=r["cont"]["beta"].tolist(),
                      brier=float(t["pooled"]["BS"][ii].sum() / t["pooled"]["N"][ii].sum()),
                      mse=float(t["cont"]["BS"][ii].sum() / t["cont"]["N"][ii].sum()))
    # paired block bootstrap over common valid days
    blocks = stats.blocks_from_valid(common, a.block)
    ub = np.unique(blocks)
    mem = [np.where(blocks == b)[0] for b in ub]
    rng = np.random.default_rng(0)
    boots = {k: [] for k in keys}
    boots_lead = {k: [] for k in keys}
    for _ in range(a.B):
        pick = np.concatenate([mem[i] for i in rng.integers(0, len(ub), len(ub))])
        for k in keys:
            t, ii = terms[k], idx_of[k][pick]
            boots[k].append([stats.summarize(t["pooled"], ii)["nem_int"], stats.summarize(t["cont"], ii)["nem_int"],
                             t["pooled"]["BS"][ii].sum() / t["pooled"]["N"][ii].sum(),
                             t["cont"]["BS"][ii].sum() / t["cont"]["N"][ii].sum()])
            boots_lead[k].append(t["cont"]["BS"][ii].sum(0) / t["cont"]["N"][ii].sum())
    base = "kappa_1" if "kappa_1" in keys else keys[0]  # differences are against kappa = 1 when it ran
    b0, l0 = np.array(boots[base]), np.array(boots_lead[base])
    for k in keys:
        b = np.array(boots[k])
        out[k]["n_blocks"] = int(len(ub))
        t, ii = terms[k], idx_of[k]
        out[k]["mse_lead"] = (t["cont"]["BS"][ii].sum(0) / t["cont"]["N"][ii].sum()).tolist()
        out[k]["nem_bin_ci"] = np.percentile(b[:, 0], [2.5, 97.5]).tolist()
        out[k]["nem_cont_ci"] = np.percentile(b[:, 1], [2.5, 97.5]).tolist()
        if k != base:
            out[k][f"nem_bin_minus_{base}_ci"] = np.percentile(b[:, 0] - b0[:, 0], [2.5, 50, 97.5]).tolist()
            out[k][f"nem_cont_minus_{base}_ci"] = np.percentile(b[:, 1] - b0[:, 1], [2.5, 50, 97.5]).tolist()
            out[k][f"brier_ratio_{base}_ci"] = np.percentile(b[:, 2] / b0[:, 2], [2.5, 50, 97.5]).tolist()
            out[k][f"mse_ratio_{base}_ci"] = np.percentile(b[:, 3] / b0[:, 3], [2.5, 50, 97.5]).tolist()
            out[k][f"mse_lead_ratio_{base}_ci"] = np.percentile(np.array(boots_lead[k]) / l0, [2.5, 50, 97.5],
                                                                axis=0).tolist()
    # each placebo arm against the kappa arm of the same size: is the effect the news, or any perturbation of that size?
    for k in keys:
        twin = k.replace("placebo_", "kappa_")
        if k.startswith("placebo_") and twin in keys:
            b, bt = np.array(boots[k]), np.array(boots[twin])
            out[k][f"{twin}_minus_placebo_ci"] = dict(
                nem_bin=np.percentile(bt[:, 0] - b[:, 0], [2.5, 50, 97.5]).tolist(),
                nem_cont=np.percentile(bt[:, 1] - b[:, 1], [2.5, 50, 97.5]).tolist(),
                mse_ratio=np.percentile(bt[:, 3] / b[:, 3], [2.5, 50, 97.5]).tolist())
    print(f"{a.var}: {len(common)} valid days {str(common[0])[:10]}..{str(common[-1])[:10]}, leads 1-{L}, "
          f"{len(ub)} blocks of {a.block} days")

    def r3(x):
        return np.round(x, 3)

    for k, v in out.items():
        line = (f"  {k:12s} K={v['K']:2d}  NEM binary {v['nem_bin']:+.3f} {r3(v['nem_bin_ci'])}"
                f"  continuous {v['nem_cont']:+.3f} {r3(v['nem_cont_ci'])}  MSE {v['mse']:.3f}")
        if f"nem_bin_minus_{base}_ci" in v:
            line += (f"\n      minus {base}: binary {r3(v[f'nem_bin_minus_{base}_ci'])}"
                     f"  continuous {r3(v[f'nem_cont_minus_{base}_ci'])}  MSE ratio {r3(v[f'mse_ratio_{base}_ci'])}"
                     f"\n      MSE ratio by lead 1-{L}: {r3(v[f'mse_lead_ratio_{base}_ci'][1])}")
        for kk, cc in v.items():
            if kk.endswith("_minus_placebo_ci"):
                line += (f"\n      {kk[:-3]}: binary {r3(cc['nem_bin'])}  continuous {r3(cc['nem_cont'])}"
                         f"  MSE ratio {r3(cc['mse_ratio'])}")
        print(line)
    tag = "wb2_baseline" if a.wb2_only else "kappa"
    if a.wb2_only and (a.start, a.end) != ("2020-01-01", "2020-03-31"):
        tag += f"_{a.start}_{a.end}"
    dest = Path(a.out) if a.out else ROOT / "results" / f"{tag}_{a.var}.json"
    dest.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

"""Statistics pass: formalize measured ink geometry of the canonical logograms
and compare the synthetic corpus renders against them (Track C in RESEARCH_NOTES).

For every image (resized to 1024, ink < 160):
  - fit center + radius R (fit_center_1024)
  - sample 720 polar rays from 0.30R to 1.70R in 800 steps
  - measure: runs per ray, ink-run radial widths (in R units), gaps between
    consecutive runs, ring coverage (rays with ink overlapping 0.85-1.15R),
    radial zone occupancy (inner 0.55-0.72R, base 0.72-1.04R, outer 1.04-1.50R)

Outputs `statistics_report.json` and prints a summary. Two-sample KS tests
(scipy.stats.ks_2samp) compare canonical vs synthetic-corpus distributions.

Usage:  python statistics_pass.py [--synthetic 40]
"""
import os
import json
import argparse

import numpy as np
from PIL import Image
from scipy import stats

import heptapod_renderer as hr
from extract_canonicals import fit_center_1024

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CANON_DIR = os.path.join(BASE_DIR, "Canonical_Heptapod")
DATASET_DIR = os.path.join(BASE_DIR, "Dataset")
REPORT = os.path.join(BASE_DIR, "statistics_report.json")

RAYS = 720
N_SAMPLES = 800
R_MIN, R_MAX = 0.30, 1.70


def image_geometry(path):
    """Return per-ray run statistics for one image (1024 px analysis grid)."""
    img = Image.open(path).convert("L").resize((1024, 1024), Image.LANCZOS)
    ink = np.array(img) < 160
    cx, cy, R = fit_center_1024(ink)
    rs = R * np.linspace(R_MIN, R_MAX, N_SAMPLES)
    ts = np.linspace(0, 2 * np.pi, RAYS, endpoint=False)
    widths, gaps, runs_per_ray = [], [], []
    ring_hits = 0
    zone_px = {"inner": 0, "base": 0, "outer": 0}
    zone_total = 0
    for t in ts:
        xs_ = np.clip((cx + rs * np.cos(t)).astype(int), 0, 1023)
        ys_ = np.clip((cy + rs * np.sin(t)).astype(int), 0, 1023)
        col = ink[ys_, xs_]
        d = np.diff(np.concatenate(([0], col.view(np.int8), [0])))
        starts = np.where(d == 1)[0]
        ends = np.where(d == -1)[0]
        runs = []
        for a, b in zip(starts, ends):
            r0 = float(rs[a] / R)
            r1 = float(rs[b - 1] / R)
            if r1 - r0 < 0.002:
                continue
            runs.append((r0, r1))
            widths.append(r1 - r0)
        runs_per_ray.append(len(runs))
        for (r0, r1), (r0n, _r1n) in zip(runs[:-1], runs[1:]):
            gaps.append(max(0.0, r0n - r1))
        if any(r1 >= 0.85 and r0 <= 1.15 for r0, r1 in runs):
            ring_hits += 1
        # zone occupancy per ray (fraction of sampled band covered by ink)
        band = rs / R
        col_runs = runs
        for name, lo, hi in (("inner", 0.55, 0.72), ("base", 0.72, 1.04), ("outer", 1.04, 1.50)):
            sel = (band >= lo) & (band <= hi)
            tot = int(sel.sum())
            zone_total += tot
            if col_runs:
                cov = np.zeros(tot, dtype=bool)
                bb = band[sel]
                for r0, r1 in col_runs:
                    cov |= (bb >= r0) & (bb <= r1)
                zone_px[name] += int(cov.sum())
    return {
        "widths": widths,
        "gaps": gaps,
        "runs_per_ray": np.array(runs_per_ray),
        "ring_coverage": ring_hits / RAYS,
        "zone_occ": {k: zone_px[k] / max(1, zone_total) for k in zone_px},
        "R_frac": R / 1024.0,
        "center": (cx / 1024.0, cy / 1024.0),
    }


def summarize(geoms):
    widths = np.concatenate([np.array(g["widths"]) for g in geoms]) if geoms else np.array([])
    gaps = np.concatenate([np.array(g["gaps"]) for g in geoms]) if geoms else np.array([])
    rpr = np.concatenate([g["runs_per_ray"] for g in geoms]) if geoms else np.array([])
    cov = np.array([g["ring_coverage"] for g in geoms])
    z = {k: float(np.mean([g["zone_occ"][k] for g in geoms])) for k in ("inner", "base", "outer")}

    def pct(a, q):
        return float(np.percentile(a, q)) if len(a) else float("nan")

    return {
        "n_images": len(geoms),
        "ring_coverage": {"mean": float(cov.mean()) if len(cov) else float("nan"),
                          "min": float(cov.min()) if len(cov) else float("nan"),
                          "max": float(cov.max()) if len(cov) else float("nan")},
        "runs_per_ray": {"mean": float(rpr.mean()) if len(rpr) else float("nan"),
                         "median": float(np.median(rpr)) if len(rpr) else float("nan")},
        "run_width_R": {"p10": pct(widths, 10), "median": pct(widths, 50),
                        "p90": pct(widths, 90), "mean": float(widths.mean()) if len(widths) else float("nan")},
        "gap_R": {"p10": pct(gaps, 10), "median": pct(gaps, 50), "p90": pct(gaps, 90),
                  "mean": float(gaps.mean()) if len(gaps) else float("nan")},
        "zone_occupancy": z,
        "_widths": widths, "_gaps": gaps, "_rpr": rpr,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", type=int, default=40, help="synthetic images to sample")
    args = ap.parse_args()

    canon_files = sorted(f for f in os.listdir(CANON_DIR) if f.lower().endswith(".jpg"))
    canon_geoms = [image_geometry(os.path.join(CANON_DIR, f)) for f in canon_files]
    s_canon = summarize(canon_geoms)

    # synthetic tier sample from Dataset/pairs.jsonl
    man = os.path.join(DATASET_DIR, "pairs.jsonl")
    synth_geoms = []
    if os.path.exists(man):
        recs = [json.loads(l) for l in open(man, encoding="utf-8")]
        synth = [r for r in recs if r.get("source") == "synthetic"]
        step = max(1, len(synth) // max(1, args.synthetic))
        for r in synth[::step][:args.synthetic]:
            p = os.path.join(DATASET_DIR, r["image"])
            if os.path.exists(p):
                synth_geoms.append(image_geometry(p))
    s_synth = summarize(synth_geoms) if synth_geoms else None

    report = {"canonical": {k: v for k, v in s_canon.items() if not k.startswith("_")}}
    if s_synth:
        report["synthetic"] = {k: v for k, v in s_synth.items() if not k.startswith("_")}
        for key in ("_widths", "_gaps", "_rpr"):
            a, b = s_canon[key], s_synth[key]
            if len(a) > 10 and len(b) > 10:
                ks = stats.ks_2samp(a, b)
                report.setdefault("ks_tests", {})[key] = {
                    "statistic": float(ks.statistic), "pvalue": float(ks.pvalue),
                }
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    for tier in ("canonical", "synthetic"):
        if tier not in report:
            continue
        s = report[tier]
        print(f"\n[{tier}] images={s['n_images']}  ring_coverage mean={s['ring_coverage']['mean']*100:.1f}% "
              f"(min {s['ring_coverage']['min']*100:.1f}%)  runs/ray mean={s['runs_per_ray']['mean']:.2f}")
        print(f"  run width (R): median={s['run_width_R']['median']:.3f} p10={s['run_width_R']['p10']:.3f} "
              f"p90={s['run_width_R']['p90']:.3f}")
        print(f"  gap (R):       median={s['gap_R']['median']:.3f} p10={s['gap_R']['p10']:.3f} "
              f"p90={s['gap_R']['p90']:.3f}")
        print(f"  zone occupancy: inner={s['zone_occupancy']['inner']*100:.2f}% "
              f"base={s['zone_occupancy']['base']*100:.1f}% outer={s['zone_occupancy']['outer']*100:.1f}%")
    if "ks_tests" in report:
        print("\nKS tests (canonical vs synthetic):")
        for k, v in report["ks_tests"].items():
            print(f"  {k}: D={v['statistic']:.3f} p={v['pvalue']:.3g}")
    print(f"\nreport -> {REPORT}")


if __name__ == "__main__":
    main()

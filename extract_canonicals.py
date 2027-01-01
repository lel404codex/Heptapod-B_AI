"""Extrae templates estructurales de los logogramas canonicos.

Para cada imagen de Canonical_Heptapod/ ajusta centro/radio y registra,
en 720 rayos polares, los intervalos radiales con tinta (en unidades de R).
El resultado (canonicals_360.json) permite reproducir la estructura exacta
de un logograma canonico conocido con leves variaciones de estilo, sin
copiar pixeles: el renderizador redibuja el perfil polar con pincel.

Uso:  python extraer_canonicos.py
"""
import os
import re
import json
import math
import numpy as np
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CANON_DIR = os.path.join(BASE_DIR, "Canonical_Heptapod")
OUTPUT = os.path.join(BASE_DIR, "canonicals_360.json")
RAYS = 720

PHRASES = {
    "AbbotIsDead1": ("abbott is dead", ["abbot is dead"]),
    "Abbott1": ("abbott", []),
    "AbbottChoosesSaveLouiseIan1": (
        "abbott chooses save louise ian",
        ["abbott chooses to save louise and ian", "abbott chooses to save louise ian"],
    ),
    "BeforeAndAfter1": ("before and after", []),
    "Costello1": ("costello", []),
    "Earth1": ("earth", []),
    "HepReply1": ("heptapod reply", ["hepreply", "heptapod replies"]),
    "Heptapod1": ("heptapod", []),
    "Human1": ("human", []),
    "Human_1": ("human", []),
    "Humanity1": ("humanity", []),
    "Ian1": ("ian", []),
    "Louise1": ("louise", []),
    "OfferWeapon1": ("offer weapon", []),
    "OfferWeapon_1": ("offer weapon", []),
    "Solve1": ("solve", []),
    "SolveOnYouNow1": ("solve on you now", ["solve on you"]),
    "ThereIsNoLinearTime1": ("there is no linear time", []),
    "Time1": ("time", []),
    "Weapon1": ("weapon", []),
    "WeaponToolDuality1": ("weapon tool duality", []),
    "YouHaveChooseLife1": (
        "you have choose life",
        ["you have to choose life", "you have to choose", "you have chosen life"],
    ),
}


def key(phrase):
    return "".join(c for c in str(phrase).lower() if c.isalnum())


def fit_center_1024(ink):
    ys, xs = np.where(ink)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    mind = min(xs.max() - xs.min(), ys.max() - ys.min())
    R = mind * 0.38
    for _ in range(5):
        pts = []
        for t in np.linspace(0, 2 * np.pi, 720, endpoint=False):
            rs = np.arange(0.55 * R, 1.45 * R, 1.0)
            xs_ = np.clip((cx + rs * np.cos(t)).astype(int), 0, 1023)
            ys_ = np.clip((cy + rs * np.sin(t)).astype(int), 0, 1023)
            col = ink[ys_, xs_]
            d = np.diff(np.concatenate(([0], col.view(np.int8), [0])))
            starts = np.where(d == 1)[0]
            ends = np.where(d == -1)[0]
            if len(starts) == 0:
                continue
            lens = ends - starts
            k = int(np.argmax(lens))
            if lens[k] < 2:
                continue
            rm = rs[starts[k]:ends[k]].mean()
            pts.append((cx + rm * math.cos(t), cy + rm * math.sin(t)))
        pts = np.array(pts)
        if len(pts) < 50:
            break
        for _trim in range(2):
            x, y = pts[:, 0], pts[:, 1]
            A = np.column_stack([2 * x, 2 * y, np.ones(len(x))])
            b = x ** 2 + y ** 2
            sol, *_ = np.linalg.lstsq(A, b, rcond=None)
            cx_n, cy_n, c = sol
            R_n = math.sqrt(max(c + cx_n ** 2 + cy_n ** 2, 1.0))
            resid = np.abs(np.hypot(x - cx_n, y - cy_n) - R_n)
            keep = resid < max(8.0, 2.5 * np.median(resid) * 1.4826)
            if keep.sum() < 50:
                break
            pts = pts[keep]
        if 0.22 * mind < R_n < 0.58 * mind and abs(cx_n - 512) < 220 and abs(cy_n - 512) < 220:
            cx, cy, R = float(cx_n), float(cy_n), float(R_n)
    return cx, cy, R


def extract(path):
    img = Image.open(path).convert("L")
    w, h = img.size
    esc = w / 1024.0
    small = np.array(img.resize((1024, 1024), Image.LANCZOS)) < 128
    cx1024, cy1024, R1024 = fit_center_1024(small)
    cx, cy, R = cx1024 * esc, cy1024 * esc, R1024 * esc

    arr = np.array(img)
    ink = arr < 160
    rs = R * np.linspace(0.55, 1.50, 560)
    profiles = []
    n_runs = 0
    r_min_global = 9.9
    for t in np.linspace(0, 2 * np.pi, RAYS, endpoint=False):
        xs_ = np.clip((cx + rs * np.cos(t)).astype(int), 0, w - 1)
        ys_ = np.clip((cy + rs * np.sin(t)).astype(int), 0, h - 1)
        col = ink[ys_, xs_]
        d = np.diff(np.concatenate(([0], col.view(np.int8), [0])))
        starts = np.where(d == 1)[0]
        ends = np.where(d == -1)[0]
        runs = []
        for a, b in zip(starts, ends):
            r0, r1 = float(rs[a] / R), float(rs[b - 1] / R)
            if r1 - r0 < 0.0012:
                continue
            runs.append([round(r0, 4), round(r1, 4)])
            r_min_global = min(r_min_global, r0)
        n_runs += len(runs)
        profiles.append(runs)
    return {
        "center_rel": [round((cx - w / 2) / w, 5), round((cy - h / 2) / h, 5)],
        "R_frac": round(R / w, 5),
        "rays": RAYS,
        "profiles": profiles,
        "_stats": {"runs": n_runs, "r_min": round(r_min_global, 3)},
    }


def main():
    templates = []
    for nombre in sorted(os.listdir(CANON_DIR)):
        if not nombre.lower().endswith(".jpg"):
            continue
        stem = os.path.splitext(nombre)[0]
        phrase, aliases = PHRASES.get(stem, (stem, []))
        keys = []
        for f in [phrase] + aliases + [re.sub(r"\d+$", "", stem)]:
            k = key(f)
            if k and k not in keys:
                keys.append(k)
        t = extract(os.path.join(CANON_DIR, nombre))
        stats = t.pop("_stats")
        t.update({"file": nombre, "phrase": phrase, "keys": keys})
        templates.append(t)
        print(f"{nombre:36s} phrase={phrase!r:38s} R_frac={t['R_frac']:.4f} "
              f"center_rel={t['center_rel']} runs={stats['runs']} r_min={stats['r_min']}")
    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump(templates, f, separators=(",", ":"))
    print(f"\n{len(templates)} templates -> {OUTPUT} ({os.path.getsize(OUTPUT)//1024} KB)")


if __name__ == "__main__":
    main()

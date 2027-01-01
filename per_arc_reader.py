"""P1: per-arc word reader — lattice glyph detection + slot CNN.

Pipeline (no oracle geometry used for detection):
    image -> fit centre/radius (fit_center_1024)
          -> word-lane slot blobs (polar band 0.725R-0.815R, thresholded runs)
          -> glyph centres = 4-slot lattice matches (fixed pitch 0.17 rad) with
             NMS + least-squares centre refinement; single rule-ink blobs are
             rejected, adjacent glyphs merged into one blob chain are split
          -> for each glyph: polar lane strip (0.72R-0.845R, +-0.36 rad) around
             the detected centre -> SlotCNN -> 4 ternary slots -> word code -> word

Evaluated on the same seed-7 160-image val split as slot_probe.py.
Writes per_arc_reader_report.json.

Usage: python per_arc_reader.py
"""
import os
import sys
import json
import math
import argparse
import random

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import map_coordinates

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_canonicals import fit_center_1024
from word_glyphs import word_code
import slot_probe as sp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(BASE_DIR, "Dataset", "pairs.jsonl")
MODEL_PATH = os.path.join(BASE_DIR, "models", "slot_cnn.pt")
REPORT = os.path.join(BASE_DIR, "per_arc_reader_report.json")
SIZE = 1024
N_BINS = 720
SLOT_MIN_RAD = 0.020   # slot blob minimum angular width (specks dropped)
SLOT_MAX_RAD = 0.26    # wider runs are rule ink crossing/traversing the lane
SLOT_PITCH = 0.17      # fixed pitch between the 4 slots of a concept (rad)
SLOT_OFFSETS = (-0.255, -0.085, 0.085, 0.255)  # (-1.5, -0.5, 0.5, 1.5) * pitch
LATTICE_TOL = 0.045    # per-slot angular tolerance for the lattice match
NMS_RAD = 0.30         # distinct true glyph centres are >= ~0.65 rad apart


def _circ_runs(col):
    """Circular runs of True: list of (start_index, length)."""
    n = len(col)
    if col.all():
        return [(0.0, n)]
    if not col.any():
        return []
    k = int(np.argmin(col))
    c = np.roll(col, -k)
    runs = []
    i = 0
    while i < n:
        if c[i]:
            j = i
            while j < n and c[j]:
                j += 1
            runs.append((((i + k) % n + (j - i - 1) / 2.0), j - i))
            i = j
        else:
            i += 1
    return runs


def _circ_dist(a, b):
    d = (a - b + math.pi) % (2.0 * math.pi) - math.pi
    return abs(d)


def slot_candidates(inv, cx, cy, R):
    """Slot blobs in the word lane (0.725-0.815R): list of (angle, width) rad."""
    bin_rad = 2.0 * math.pi / N_BINS
    angs = np.linspace(0.0, 2.0 * math.pi, N_BINS, endpoint=False)
    rs = np.linspace(0.725 * R, 0.815 * R, 8)
    xs = cx + rs[:, None] * np.cos(angs)[None, :]
    ys = cy + rs[:, None] * np.sin(angs)[None, :]
    vals = map_coordinates(inv, [ys, xs], order=1, mode="constant", cval=0.0)
    col = (vals > 0.45).any(axis=0)
    runs = [(c * bin_rad % (2.0 * math.pi), ln * bin_rad) for c, ln in _circ_runs(col)]
    return sorted([(a, w) for a, w in runs if SLOT_MIN_RAD <= w <= SLOT_MAX_RAD],
                  key=lambda t: t[0])


def detect_glyph_centers(inv, cx, cy, R):
    """Detect concept glyphs as 4-slot lattices in the word lane (0.72-0.82R).

    Each word glyph is 4 marks at fixed offsets (pitch 0.17 rad, offsets
    -0.255/-0.085/+0.085/+0.255). Rule-feature ink occasionally dips into the
    lane edge (0.79-0.82R) as isolated blobs; gap-threshold clustering turned
    those into spurious glyphs and merged neighbouring glyphs. Instead we
    score candidate centres against the 4-slot comb: a centre is accepted when
    all 4 offsets land on slot blobs within LATTICE_TOL; a 3-of-4 candidate is
    added only if well separated from accepted glyphs (one missed mark).
    Returns list of glyph centre angles (radians, sorted clockwise).
    """
    slots = slot_candidates(inv, cx, cy, R)
    if not slots:
        return []
    angs = np.array([a for a, _w in slots])

    def _fit(c):
        """matched count, deviation, residuals, matched slot indices, min gap."""
        matched, dev, res, idxs, miss = 0, 0.0, [], [], 99.0
        for off in SLOT_OFFSETS:
            target = (c + off) % (2.0 * math.pi)
            ds = [((target - a + math.pi) % (2.0 * math.pi)) - math.pi for a in angs]
            j = int(np.argmin(np.abs(ds)))
            if abs(ds[j]) <= LATTICE_TOL:
                matched += 1
                dev += abs(ds[j])
                res.append(-ds[j])   # shift to apply to c to align this slot
                idxs.append(j)
            else:
                miss = min(miss, abs(ds[j]))
        return matched, dev, res, idxs, miss

    scored = []  # (n_matched, -dev, centre, miss, slot indices)
    for a in angs:
        for off in SLOT_OFFSETS:
            c = (a - off) % (2.0 * math.pi)
            matched, dev, _res, idxs, miss = _fit(c)
            if matched >= 3:
                scored.append((matched, -dev, c, miss, frozenset(idxs)))

    # greedy selection: 4-of-4 lattices first, then 3-of-4 recovery
    scored.sort(key=lambda t: (-t[0], -t[1]))
    picked = []
    used = []
    claimed = set()   # slot blobs already explained by an accepted glyph
    for matched, negdev, c, miss, idxs in scored:
        if any(_circ_dist(c, p) < NMS_RAD for p in used):
            continue
        used.append(c)
        if matched == 3:
            # one missed mark: only if the missing position is genuinely empty
            # AND none of the matched blobs already belong to an accepted glyph
            if negdev < -0.05 or miss < 0.07 or (idxs & claimed):
                continue
        claimed.update(idxs)
        m, _d, res, _ix, _miss = _fit(c)
        if res:
            c = (c + sum(res) / len(res)) % (2.0 * math.pi)
        picked.append(c)
    return sorted(c % (2.0 * math.pi) for c in picked)


def lane_strip(inv, cx, cy, R, theta_c):
    rs = np.linspace(sp.R0 * R, sp.R1 * R, sp.N_R)
    angs = np.linspace(theta_c - sp.HALF_ANGLE, theta_c + sp.HALF_ANGLE, sp.N_A)
    xs = cx + rs[:, None] * np.cos(angs)[None, :]
    ys = cy + rs[:, None] * np.sin(angs)[None, :]
    return map_coordinates(inv, [ys, xs], order=1, mode="constant", cval=0.0).astype(np.float32)


def ang_dist(a, b):
    d = (a - b + math.pi) % (2.0 * math.pi) - math.pi
    return abs(d)


def predict_codes(model, strips, tta=True):
    """argmax slot codes for a batch of strips; TTA averages logits over +-1-bin shifts."""
    xb = torch.tensor(strips)[:, None]
    with torch.no_grad():
        logits = model(xb)
        if tta:
            for sh in (-1, 1):
                logits = logits + model(torch.roll(xb, shifts=sh, dims=3))
            for sr in (-1, 1):
                logits = logits + model(torch.roll(xb, shifts=sr, dims=2))
            logits = logits / 5.0
    return logits.argmax(-1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-images", type=int, default=5000)
    ap.add_argument("--eval-images", type=int, default=300)
    ap.add_argument("--no-tta", action="store_true", help="disable shift-averaged TTA")
    args = ap.parse_args()
    recs = [json.loads(l) for l in open(DATASET, encoding="utf-8")]
    synth = [r for r in recs if r["source"] == "synthetic"][:args.max_images]
    rng = random.Random(7)
    idx = list(range(len(synth)))
    rng.shuffle(idx)
    n_val = max(16, int(len(synth) * 0.2))
    val = [synth[i] for i in idx[:n_val]][:args.eval_images]
    print(f"val images: {len(val)} (from {len(synth)} synthetic)", flush=True)

    ck = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model = sp.SlotCNN()
    model.load_state_dict(ck["state_dict"])
    model.eval()

    count_ok = 0
    total_true = total_det = total_matched = 0
    slot_ok = slots_tot = word_ok = words_tot = 0
    img_prec = img_rec = 0.0
    per_word = {}   # word -> [ok, total] over matched arcs

    for r in val:
        img = Image.open(os.path.join(BASE_DIR, "Dataset", r["image"])).convert("L").resize((SIZE, SIZE))
        inv = 1.0 - np.asarray(img, dtype=np.float32) / 255.0
        cx, cy, R = fit_center_1024(inv > 0.5)
        centers = detect_glyph_centers(inv, cx, cy, R)
        true_centers, concepts = sp.glyph_centers(r)
        total_true += len(concepts); total_det += len(centers)
        if len(centers) == len(concepts):
            count_ok += 1
        # match each true concept to nearest detected glyph centre within 0.20 rad
        matched = {}
        for ti, tc in enumerate(true_centers):
            if centers:
                d = [ang_dist(tc, a) for a in centers]
                k = int(np.argmin(d))
                if d[k] <= 0.20 and k not in matched.values():
                    matched[ti] = k
        total_matched += len(matched)
        hit = 0
        if matched:
            items = list(matched.items())
            strips = np.stack([lane_strip(inv, cx, cy, R, centers[k]) for _ti, k in items])
            preds = predict_codes(model, strips, tta=not args.no_tta)   # (M,4)
            for (ti, k), pred_code in zip(items, preds):
                true_code = np.array(word_code(concepts[ti]["root_word"]))
                slots_tot += 4
                slot_ok += int((pred_code == true_code).sum())
                words_tot += 1
                wname = concepts[ti]["root_word"]
                wstat = per_word.setdefault(wname, [0, 0])
                wstat[1] += 1
                if (pred_code == true_code).all():
                    word_ok += 1
                    hit += 1
                    wstat[0] += 1
            img_prec += hit / max(1, len(centers))
            img_rec += hit / max(1, len(concepts))

    n = len(val)
    res = {
        "n_val_images": n,
        "arc_count_accuracy": round(count_ok / n, 3),
        "true_arcs": total_true, "detected_arcs": total_det, "matched_arcs": total_matched,
        "matched_fraction": round(total_matched / max(1, total_true), 3),
        "per_slot_accuracy_on_detected": round(slot_ok / max(1, slots_tot), 3),
        "full_word_accuracy_on_detected": round(word_ok / max(1, words_tot), 3),
        "image_word_precision": round(img_prec / n, 3),
        "image_word_recall": round(img_rec / n, 3),
        "per_word_full_word_accuracy": {w: round(ok / tot, 3)
                                        for w, (ok, tot) in sorted(per_word.items())},
    }
    print(json.dumps(res, indent=2))
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("report ->", REPORT)


if __name__ == "__main__":
    main()

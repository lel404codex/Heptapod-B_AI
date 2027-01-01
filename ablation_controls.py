"""Ablation controls for the per-arc word reader (GLYPH_LEXICON_RESEARCH 7.4 / 7.6).

    A) word-ablated : render the same val records with HEPTAPOD_NO_WORD_GLYPHS=1
       (no word marks). If the reader still scored, it would be exploiting arc
       geometry; expected: no glyph clusters found -> ~0 accuracy.
    B) code-swap    : permute the word<->code mapping (word_glyphs.permute_codebook),
       re-render the same val records, and check that the reader follows the NEW
       codes (i.e. it reads the marks) instead of the original words.
    C) baseline     : the same reader on the on-disk val images (original codebook).

Usage: python ablation_controls.py [--n 80]
Writes: ablation_controls_report.json
"""
import os
import sys
import json
import math
import random
import argparse

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import map_coordinates

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_canonicals import fit_center_1024
import word_glyphs as wg
import heptapod_renderer as hr
import slot_probe as sp
import per_arc_reader as par

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(BASE_DIR, "Dataset", "pairs.jsonl")
MODEL_PATH = os.path.join(BASE_DIR, "models", "slot_cnn.pt")
REPORT = os.path.join(BASE_DIR, "ablation_controls_report.json")


def score_image(img_pil, rec, model, code_fn):
    img = img_pil.convert("L").resize((1024, 1024))
    inv = 1.0 - np.asarray(img, dtype=np.float32) / 255.0
    cx, cy, R = fit_center_1024(inv > 0.5)
    centers = par.detect_glyph_centers(inv, cx, cy, R)
    true_centers, concepts = sp.glyph_centers(rec)
    matched = {}
    for ti, tc in enumerate(true_centers):
        if centers:
            d = [par.ang_dist(tc, a) for a in centers]
            k = int(np.argmin(d))
            if d[k] <= 0.20 and k not in matched.values():
                matched[ti] = k
    out = {"n_true": len(concepts), "n_det": len(centers), "matched": len(matched),
           "slot_ok": 0, "slots": 0, "word_ok": 0, "words": 0}
    if matched:
        items = list(matched.items())
        strips = np.stack([par.lane_strip(inv, cx, cy, R, centers[k]) for _ti, k in items])
        with torch.no_grad():
            preds = model(torch.tensor(strips)[:, None]).argmax(-1).numpy()
        for (ti, _k), pred_code in zip(items, preds):
            tc = np.array(code_fn(concepts[ti]["root_word"]))
            out["slot_ok"] += int((pred_code == tc).sum())
            out["slots"] += 4
            out["words"] += 1
            out["word_ok"] += int((pred_code == tc).all())
    return out


def aggregate(rows):
    n = len(rows)
    return {
        "n_images": n,
        "arc_count_accuracy": round(sum(1 for r in rows if r["n_true"] == r["n_det"]) / n, 3),
        "matched_fraction": round(sum(r["matched"] for r in rows) / max(1, sum(r["n_true"] for r in rows)), 3),
        "per_slot_accuracy": round(sum(r["slot_ok"] for r in rows) / max(1, sum(r["slots"] for r in rows)), 3),
        "full_word_accuracy": round(sum(r["word_ok"] for r in rows) / max(1, sum(r["words"] for r in rows)), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80)
    args = ap.parse_args()
    recs = [json.loads(l) for l in open(DATASET, encoding="utf-8")]
    synth = [r for r in recs if r["source"] == "synthetic"][:5000]
    rng = random.Random(7)
    idx = list(range(len(synth)))
    rng.shuffle(idx)
    n_val = max(16, int(len(synth) * 0.2))
    val = [synth[i] for i in idx[:n_val]][:args.n]

    ck = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model = sp.SlotCNN()
    model.load_state_dict(ck["state_dict"])
    model.eval()

    orig_codes = {w: wg.word_code(w) for w in wg.LEXICON}

    # C) baseline on the on-disk images
    rows_c = []
    for r in val:
        img = Image.open(os.path.join(BASE_DIR, "Dataset", r["image"]))
        rows_c.append(score_image(img, r, model, wg.word_code))
    res_c = aggregate(rows_c)
    print("baseline (original images):", res_c, flush=True)

    # A) word-ablated renders (no word glyphs)
    os.environ["HEPTAPOD_NO_WORD_GLYPHS"] = "1"
    rows_a = []
    for r in val:
        img = hr.render_from_blueprint(r["blueprint"], r["phrase"], size=1024,
                                       variation_seed=r["seed"])
        rows_a.append(score_image(img, r, model, wg.word_code))
    del os.environ["HEPTAPOD_NO_WORD_GLYPHS"]
    res_a = aggregate(rows_a)
    print("word-ablated (no glyphs):", res_a, flush=True)

    # B) code-swap renders (permuted word<->code mapping)
    wg.permute_codebook(seed=123)
    rows_b = []
    rows_b_old = []
    for r in val:
        img = hr.render_from_blueprint(r["blueprint"], r["phrase"], size=1024,
                                       variation_seed=r["seed"])
        rows_b.append(score_image(img, r, model, wg.word_code))
        # how often does the reader still output the ORIGINAL (pre-swap) code?
        rows_b_old.append(score_image(img, r, model, lambda w: orig_codes.get(str(w).lower(), wg.OOV_CODE)))
    res_b = aggregate(rows_b)
    res_b_old = aggregate(rows_b_old)
    print("code-swap (follows NEW codes):", res_b, flush=True)
    print("code-swap (matches OLD codes):", res_b_old, flush=True)

    report = {"n_images": len(val),
              "baseline_original_images": res_c,
              "word_ablated_no_glyphs": res_a,
              "code_swap_follows_new_codes": res_b,
              "code_swap_matches_old_codes": res_b_old}
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("report ->", REPORT)


if __name__ == "__main__":
    main()

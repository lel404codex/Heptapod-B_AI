"""Calibrate per-rule decision thresholds for the fine-tuned CLIP rule head.

The rule head outputs 25 independent sigmoid probabilities; the raw 0.5
threshold under-predicts rare rules. This script sweeps thresholds on the
held-out validation split (same seed-7 80/20 split as finetune_vision.py, over
the 5000-image corpus) and picks, per rule, the threshold maximizing F1
(ties -> higher precision). Writes vision_thresholds.json, used by
model_runtime.vision_analyze().

Usage:  python calibrate_thresholds.py [--max-images 5000]
"""
import os
import sys
import json
import random

import numpy as np
import torch
from PIL import Image
from transformers import CLIPProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import device_utils as du
from finetune_vision import build_model, preprocess, MODEL_OUT as ENC_OUT, DATASET, rule_labels, N_RULES

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE_DIR, "vision_thresholds.json")
# Floor at 0.30: tiny thresholds (0.05) for rules with 1-3 val positives overfit
# and fire on noise probabilities; 0.30 keeps val F1 ~0.97 without noise chips.
GRID = np.round(np.arange(0.30, 0.951, 0.025), 3)


def f1_curve(p, y, grid):
    out = []
    for t in grid:
        pred = (p >= t).astype(int)
        tp = int((pred & y).sum()); fp = int((pred & (1 - y)).sum()); fn = int(((1 - pred) & y).sum())
        pr = tp / max(1, tp + fp); rc = tp / max(1, tp + fn)
        f1 = 2 * pr * rc / max(1e-9, pr + rc)
        out.append((float(f1), float(pr), float(rc), float(t)))
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-images", type=int, default=5000)
    args = ap.parse_args()
    dev = du.get_device("auto")
    print("device:", du.device_label(dev), flush=True)
    recs = [json.loads(l) for l in open(DATASET, encoding="utf-8")]
    synth = [r for r in recs if r["source"] == "synthetic"][:args.max_images]
    Y = rule_labels(synth).astype(int)

    rng = random.Random(7)
    idx = list(range(len(synth)))
    rng.shuffle(idx)
    n_val = max(16, int(len(synth) * 0.2))
    val_idx = np.array(idx[:n_val])

    model, head = build_model(0)
    ck = torch.load(ENC_OUT, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"]); head.load_state_dict(ck["head"])
    model = model.to(dev).eval(); head = head.to(dev).eval()
    import vision_encoder as ve
    proc = ve.load_processor()
    imgs = [Image.open(os.path.join(BASE_DIR, "Dataset", synth[i]["image"])).convert("RGB") for i in val_idx]
    probs = []
    with torch.no_grad():
        for i in range(0, len(imgs), 32):
            pv = proc(images=imgs[i:i + 32], return_tensors="pt")["pixel_values"].to(dev).float()
            f = ve.image_features(model, pv)
            probs.append(torch.sigmoid(head(f)).cpu().numpy())
    P = np.concatenate(probs, 0)
    Yv = Y[val_idx]
    print("val:", P.shape, "positive rate:", round(float(Yv.mean()), 4), flush=True)

    thresholds = []
    per_rule = {}
    for r in range(N_RULES):
        y = Yv[:, r]
        if y.sum() == 0:
            thresholds.append(0.5)
            per_rule[str(r + 1)] = {"support": 0, "threshold": 0.5}
            continue
        curve = f1_curve(P[:, r], y, GRID)
        curve.sort(key=lambda c: (-c[0], -c[1]))
        best = curve[0]
        thresholds.append(best[3])
        per_rule[str(r + 1)] = {"support": int(y.sum()), "threshold": best[3],
                                "f1": round(best[0], 3), "precision": round(best[1], 3), "recall": round(best[2], 3)}

    def metrics(thr_list):
        thr = np.array(thr_list)
        pred = (P >= thr[None, :]).astype(int)
        tp = (pred & Yv).sum(0); fp = (pred & (1 - Yv)).sum(0); fn = ((1 - pred) & Yv).sum(0)
        per = []
        for r in range(N_RULES):
            p = tp[r] / max(1, tp[r] + fp[r]); rc = tp[r] / max(1, tp[r] + fn[r])
            f1 = 2 * p * rc / max(1e-9, p + rc)
            if Yv[:, r].sum() > 0:
                per.append(f1)
        TP, FP, FN = int(tp.sum()), int(fp.sum()), int(fn.sum())
        mp = TP / max(1, TP + FP); mr = TP / max(1, TP + FN)
        mf1 = 2 * mp * mr / max(1e-9, mp + mr)
        return {"precision": round(mp, 3), "recall": round(mr, 3), "f1": round(mf1, 3),
                "macro_f1_supported_rules": round(float(np.mean(per)), 3)}

    at05 = metrics([0.5] * N_RULES)
    atcal = metrics(thresholds)
    print("threshold 0.5   :", at05)
    print("calibrated      :", atcal)
    out = {"rule_thresholds": {str(i + 1): thresholds[i] for i in range(N_RULES)},
           "thresholds_list": thresholds,
           "val_at_0.5": at05, "val_calibrated": atcal, "per_rule": per_rule}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("saved ->", OUT)


if __name__ == "__main__":
    main()

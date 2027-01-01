"""Oracle-lane diagnostic for the synthetic word lexicon (GLYPH_LEXICON_RESEARCH 7.7 step 1).

Given the oracle geometry (concept count/weights -> theta_mid of each arc, ring
center and radius), sample a polar lane strip around every concept arc at the
native 1024-px image and classify the 4 ternary slots (12 classes) with a tiny
CNN.  If this cannot reach high per-slot accuracy the glyph geometry / ink
physics are the bottleneck; if it does, the pooled global embedding probe is the
limitation and the decoder should be per-arc (research section 7.3).

Usage:  python slot_probe.py [--epochs 40]
Writes: slot_probe_report.json
"""
import os
import sys
import json
import math
import time
import random
import hashlib
import argparse

import numpy as np
import torch
from torch import nn
from PIL import Image
from scipy.ndimage import map_coordinates

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from word_glyphs import word_code

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(BASE_DIR, "Dataset", "pairs.jsonl")
REPORT = os.path.join(BASE_DIR, "slot_probe_report.json")

SIZE = 1024
R = 0.348 * SIZE
CX = CY = SIZE / 2.0
HALF_ANGLE = 0.36
R0, R1 = 0.72, 0.845          # word lane at 0.775R, marks span ~0.73-0.82R
N_R, N_A = 32, 96


def glyph_centers(rec):
    """Exact glyph centre per concept, replicating render_from_blueprint's angle
    layout INCLUDING the border-plan insets.

    Border *types* come from rng_estructura (phrase seed), but gap/overlap
    *magnitudes* are drawn from the render-seed RNG (draw_base_ring line ~572),
    so the drawn centres depend on `variation_seed`. The corpus records store it
    in rec["seed"]; when present we replay the exact render-seed draws (amps,
    phases, phase_mod, global_pressure, then per-border gap/overlap magnitudes)
    to get the actual drawn centres. Without `seed` (or with non-neutral tone)
    this falls back to the phrase-only approximation.
    """
    import heptapod_renderer as hr
    concepts = rec["blueprint"]["concepts"]
    h = int(hashlib.sha256(rec["phrase"].encode("utf-8")).hexdigest(), 16)
    global_seed = hr._seed32(h)
    origin = (h % 360) * (math.pi / 180.0)
    total = sum(float(c.get("weight", 1)) for c in concepts)
    starts, dts = [], []
    ang = origin
    for c in concepts:
        dt = (float(c.get("weight", 1)) / total) * 2.0 * math.pi
        starts.append(ang); dts.append(dt); ang += dt
    n_seg = len(concepts)
    has_seed = rec.get("seed") is not None and rec.get("tone", "neutral") == "neutral"
    rng_style = None
    if has_seed:
        render_seed = hr._seed32(global_seed + int(rec["seed"]) * 1013904223)
        rng_style = np.random.default_rng(hr._seed32(render_seed))
        for _k in range(1, 7):          # amps + fases
            rng_style.uniform(0.0, 1.0)
            rng_style.uniform(0.0, 2.0 * math.pi)
        for _ in range(3):              # phase_mod
            rng_style.uniform(0.0, 2.0 * math.pi)
        rng_style.uniform(0.85, 1.45)   # global_pressure
    rng = np.random.default_rng(hr._seed32(global_seed + 999331))
    plans = []
    for _i in range(n_seg):
        u = rng.random()
        if u < 0.40:
            up = rng_style if rng_style is not None else rng
            mag = up.uniform(0.06, 0.30) * (1.5 if up.random() < 0.12 else 1.0)
            mag = min(mag, 0.22 * min(dts[_i - 1], dts[_i]))
            plans.append(("gap", mag))
        elif u < 0.65:
            up = rng_style if rng_style is not None else rng
            plans.append(("overlap", up.uniform(0.02, 0.12)))
        else:
            plans.append(("meet", 0.0))
    centers = []
    for _i in range(n_seg):
        tl, ml = plans[_i]
        tr, mr = plans[(_i + 1) % n_seg]
        inset_l = ml / 2 if tl == "gap" else (-ml if tl == "overlap" else 0.0)
        inset_r = mr / 2 if tr == "gap" else (-mr if tr == "overlap" else 0.0)
        a0, a1 = starts[_i] + inset_l, starts[_i] + dts[_i] - inset_r
        centers.append((a0 + a1) / 2.0)
    return centers, concepts


def lane_strip(gray_inv, theta_mid):
    rs = np.linspace(R0 * R, R1 * R, N_R)
    angs = np.linspace(theta_mid - HALF_ANGLE, theta_mid + HALF_ANGLE, N_A)
    xs = CX + rs[:, None] * np.cos(angs)[None, :]
    ys = CY + rs[:, None] * np.sin(angs)[None, :]
    strip = map_coordinates(gray_inv, [ys, xs], order=1, mode="constant", cval=0.0)
    return strip.astype(np.float32)


def build_samples(recs):
    X, Yslots, groups = [], [], []
    for gi, r in enumerate(recs):
        img = Image.open(os.path.join(BASE_DIR, "Dataset", r["image"])).convert("L").resize((SIZE, SIZE))
        inv = 1.0 - np.asarray(img, dtype=np.float32) / 255.0
        centers, concepts = glyph_centers(r)
        for theta_c, c in zip(centers, concepts):
            code = word_code(c["root_word"])
            X.append(lane_strip(inv, theta_c))
            Yslots.append(code)
            groups.append(gi)
    return np.stack(X)[:, None, :, :], np.array(Yslots, dtype=np.int64), np.array(groups)


class SlotCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # v2: spatially pooled 4x12 grid keeps slot positions (v1 collapsed to 1x1).
        self.features = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(48, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 12)),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 4 * 12, 4 * 3))

    def forward(self, x):
        return self.head(self.features(x)).view(-1, 4, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-images", type=int, default=5000)
    ap.add_argument("--device", choices=["auto", "dml", "cpu"], default="auto")
    ap.add_argument("--shift", type=int, default=2, help="max random angular/radial roll (bins) augmentation")
    ap.add_argument("--resume", action="store_true", help="continue from models/slot_cnn.pt")
    args = ap.parse_args()
    import device_utils as du
    dev = du.get_device(args.device)
    print("device:", du.device_label(dev), flush=True)
    recs = [json.loads(l) for l in open(DATASET, encoding="utf-8")]
    synth = [r for r in recs if r["source"] == "synthetic"][:args.max_images]
    t0 = time.time()
    X, Y, G = build_samples(synth)
    print(f"strips: {X.shape} in {time.time()-t0:.0f}s (avg concepts/image {len(Y)/len(synth):.2f})", flush=True)

    rng = random.Random(7)
    idx = list(range(len(synth)))
    rng.shuffle(idx)
    n_val = max(16, int(len(synth) * 0.2))
    val_groups = set(idx[:n_val])
    tr = np.array([i for i in range(len(Y)) if G[i] not in val_groups])
    va = np.array([i for i in range(len(Y)) if G[i] in val_groups])

    torch.manual_seed(0)
    model = SlotCNN().to(dev)
    slot_ckpt = os.path.join(BASE_DIR, "models", "slot_cnn.pt")
    if args.resume and os.path.exists(slot_ckpt):
        ck = torch.load(slot_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        print("resumed from", slot_ckpt, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    lossf = nn.CrossEntropyLoss()
    Xtr = torch.tensor(X[tr]).to(dev); Ytr = torch.tensor(Y[tr]).to(dev)
    Xva = torch.tensor(X[va]).to(dev); Yva = Y[va]
    n = len(tr)
    slot_acc = word_acc = 0.0
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n).to(dev)
        tot = 0.0
        for i in range(0, n, args.batch_size):
            sel = perm[i:i + args.batch_size]
            xb = Xtr[sel]
            if args.shift > 0:
                sh = int(torch.randint(-args.shift, args.shift + 1, (1,)).item())
                sr = int(torch.randint(-1, 2, (1,)).item())
                if sh:
                    xb = torch.roll(xb, shifts=sh, dims=3)
                if sr:
                    xb = torch.roll(xb, shifts=sr, dims=2)
            logits = model(xb)                          # (B,4,3)
            loss = sum(lossf(logits[:, k, :], Ytr[sel, k]) for k in range(4)) / 4.0
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach())
        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            model.eval()
            with torch.no_grad():
                preds = []
                for i in range(0, len(Xva), 128):
                    preds.append(model(Xva[i:i + 128]).argmax(-1).cpu().numpy())
                pred = np.concatenate(preds, 0)         # (N,4)
            slot_acc = float((pred == Yva).mean())
            word_acc = float((pred == Yva).all(axis=1).mean())
            print(f"epoch {ep:2d}/{args.epochs} loss={tot/max(1,(n//args.batch_size)):.4f} "
                  f"per-slot_acc={slot_acc*100:.1f}% full-word_acc={word_acc*100:.1f}%", flush=True)
    res = {"n_train_strips": int(len(tr)), "n_val_strips": int(len(va)),
           "n_images": int(len(synth)),
           "per_slot_accuracy": round(slot_acc, 4), "full_word_accuracy": round(word_acc, 4),
           "epochs": args.epochs, "device": du.device_label(dev),
           "geometry": {"lane_R": 0.775, "half_angle": HALF_ANGLE, "strip": [N_R, N_A],
                        "strip_radii": [R0, R1],
                        "mark_scale": "dot r=0.042R, radial tick L=0.084R W=0.027R, tangential bar L=0.084R W=0.027R"}}
    os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "geometry": res["geometry"]},
               os.path.join(BASE_DIR, "models", "slot_cnn.pt"))
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("report ->", REPORT)


if __name__ == "__main__":
    main()

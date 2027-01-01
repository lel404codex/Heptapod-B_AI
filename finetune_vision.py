"""Phase 4: fine-tune the CLIP vision encoder on the RX 7900 XT (DirectML).

Frozen-encoder probes topped out at micro-F1 0.61 for rule decoding and the
GRU blueprint decoder could not generalise — the encoder was the bottleneck.
This script unfreezes the last K CLIP ViT-B/32 vision blocks + post-layernorm
+ visual projection, adds a 25-rule linear head, and trains end-to-end on the
synthetic images (same 640/160 split as vision_probe.py).

DirectML verified before this script: CLIP forward loss is identical to CPU
(0.73958367 vs 0.73958355) and 190/202 gradient tensors match with rel<0.01
(the 12 outliers are k_proj.bias with ~1e-10 mathematically-zero gradients).

Usage:
    python finetune_vision.py                       # default: 6 epochs, bs 16, DML
    python finetune_vision.py --epochs 8 --unfreeze-blocks 4
    python finetune_vision.py --device cpu --epochs 1   # sanity
"""
import os
import sys
import json
import time
import random
import argparse

import numpy as np
import torch
from torch import nn
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import device_utils as du
import vision_encoder as ve

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(BASE_DIR, "Dataset", "pairs.jsonl")
MODEL_NAME = ve.MODEL_NAME
REPORT = os.path.join(BASE_DIR, "finetune_vision_report.json")
MODEL_OUT = os.path.join(BASE_DIR, "models", "vision_encoder_finetuned.pt")
N_RULES = 25


def load_synth(max_images=800):
    recs = [json.loads(l) for l in open(DATASET, encoding="utf-8")]
    return [r for r in recs if r["source"] == "synthetic"][:max_images]


def rule_labels(recs):
    Y = np.zeros((len(recs), N_RULES), dtype=np.float32)
    for i, r in enumerate(recs):
        for c in r["blueprint"]["concepts"]:
            for rid in c.get("rule_ids", []) or []:
                if 1 <= int(rid) <= N_RULES:
                    Y[i, int(rid) - 1] = 1.0
    return Y


def preprocess(processor, recs):
    """Return float16 tensor (N,3,IMAGE_SIZE,IMAGE_SIZE) of encoder-normalized pixel values."""
    t0 = time.time()
    out = []
    for r in recs:
        img = Image.open(os.path.join(BASE_DIR, "Dataset", r["image"])).convert("RGB")
        pv = processor(images=img, return_tensors="pt")["pixel_values"][0]
        out.append(pv.half())
    X = torch.stack(out)
    print(f"preprocessed {len(recs)} images in {time.time()-t0:.1f}s -> {tuple(X.shape)}", flush=True)
    return X


def micro_macro(pred, Y):
    tp = (pred & Y).sum(0)
    fp = (pred & (1 - Y)).sum(0)
    fn = ((1 - pred) & Y).sum(0)
    per = []
    for r in range(N_RULES):
        p = tp[r] / max(1, tp[r] + fp[r])
        rc = tp[r] / max(1, tp[r] + fn[r])
        f1 = 2 * p * rc / max(1e-9, p + rc)
        if Y[:, r].sum() > 0:
            per.append(f1)
    TP, FP, FN = int(tp.sum()), int(fp.sum()), int(fn.sum())
    mp = TP / max(1, TP + FP)
    mr = TP / max(1, TP + FN)
    mf1 = 2 * mp * mr / max(1e-9, mp + mr)
    return {"precision": round(mp, 3), "recall": round(mr, 3), "f1": round(mf1, 3),
            "macro_f1_supported_rules": round(float(np.mean(per)) if per else 0.0, 3)}


@torch.no_grad()
def evaluate(model, head, X, Y, dev, batch=16):
    model.eval(); head.eval()
    preds = []
    for i in range(0, len(X), batch):
        xb = X[i:i + batch].to(dev).float()
        feats = ve.image_features(model, xb)
        logits = head(feats)
        preds.append((logits > 0).int().cpu().numpy())
    pred = np.concatenate(preds, axis=0)
    return micro_macro(pred, Y.astype(int))


def build_model(unfreeze_blocks):
    """SiglipVisionModel + 25-rule linear head (see vision_encoder.py)."""
    return ve.build_model(unfreeze_blocks, head_out=N_RULES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr-encoder", type=float, default=1e-5)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--unfreeze-blocks", type=int, default=4)
    ap.add_argument("--max-images", type=int, default=800)
    ap.add_argument("--device", choices=["auto", "dml", "cpu"], default="auto")
    args = ap.parse_args()

    dev = du.get_device(args.device)
    print("device:", du.device_label(dev), flush=True)

    recs = load_synth(args.max_images)
    Y = rule_labels(recs)

    # same split as vision_probe.py (seed 7, 20% val)
    rng = random.Random(7)
    idx = list(range(len(recs)))
    rng.shuffle(idx)
    n_val = max(16, int(len(recs) * 0.2))
    val_idx = np.array(idx[:n_val])
    tr_idx = np.array(idx[n_val:])

    processor = ve.load_processor()
    X = preprocess(processor, recs)
    Xtr, Ytr = X[tr_idx], torch.tensor(Y[tr_idx])
    Xva, Yva = X[val_idx], Y[val_idx]
    print(f"train {len(tr_idx)} / val {len(val_idx)}", flush=True)

    torch.manual_seed(0)
    model, head = build_model(args.unfreeze_blocks)
    model = model.to(dev)
    head = head.to(dev)
    enc_params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable encoder params: {sum(p.numel() for p in enc_params):,} | blocks unfrozen: {args.unfreeze_blocks}", flush=True)

    opt = torch.optim.AdamW([
        {"params": enc_params, "lr": args.lr_encoder},
        {"params": head.parameters(), "lr": args.lr_head},
    ], weight_decay=1e-2)

    pos = Ytr.sum(0)
    neg = len(Ytr) - pos
    pw = (neg / pos.clamp(min=1.0)).clamp(1.0, 30.0).to(dev)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)

    history = []
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train(); head.train()
        t0 = time.time()
        perm = torch.randperm(len(Xtr))
        tot = 0.0
        nb = 0
        for i in range(0, len(Xtr), args.batch_size):
            sel = perm[i:i + args.batch_size]
            xb = Xtr[sel].to(dev).float()
            yb = Ytr[sel].to(dev)
            feats = ve.image_features(model, xb)
            logits = head(feats)
            loss = lossf(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        tr_loss = tot / max(1, nb)
        ev = evaluate(model, head, Xva, Yva, dev)
        print(f"epoch {epoch:2d}/{args.epochs} loss={tr_loss:.4f} val_F1={ev['f1']:.3f} "
              f"val_P={ev['precision']:.3f} val_R={ev['recall']:.3f} "
              f"macro={ev['macro_f1_supported_rules']:.3f} ({time.time()-t0:.0f}s)", flush=True)
        history.append({"epoch": epoch, "train_loss": round(tr_loss, 4), **ev})
        if best is None or ev["f1"] > best["f1"]:
            best = ev
            torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "head": {k: v.detach().cpu() for k, v in head.state_dict().items()},
                        "unfreeze_blocks": args.unfreeze_blocks, "val": ev}, MODEL_OUT)

    report = {
        "model": MODEL_NAME, "device": du.device_label(dev),
        "trainable_encoder_params": int(sum(p.numel() for p in enc_params)),
        "unfreeze_blocks": args.unfreeze_blocks,
        "epochs": args.epochs, "batch_size": args.batch_size,
        "history": history, "best_val": best,
        "frozen_reference": {"linear_probe_f1": 0.61, "macro": 0.61},
    }
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("best val:", best)
    print("report ->", REPORT, "| model ->", MODEL_OUT)


if __name__ == "__main__":
    main()

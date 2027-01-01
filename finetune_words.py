"""Phase 4: fine-tune the SigLIP vision encoder on the word-lexicon task.

So far the encoder was fine-tuned only for the 25 rule features; the pooled
word probe (F1 0.198) used that rule-tuned embedding with a *frozen* encoder.
Here the encoder learns the 49-word multi-label task directly:

    image -> 49-word BCE (is word w a concept root in this logogram?)

Same seed-7 640/160 split, same SigLIP base/16 @384 encoder (vision_encoder.py).
Saves models/vision_encoder_words.pt + finetune_words_report.json.

Usage: python finetune_words.py [--epochs 8] [--unfreeze-blocks 8]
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import device_utils as du
import vision_encoder as ve
from finetune_vision import load_synth, preprocess
from word_glyphs import LEXICON

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_OUT = os.path.join(BASE_DIR, "models", "vision_encoder_words.pt")
REPORT = os.path.join(BASE_DIR, "finetune_words_report.json")
N_WORDS = len(LEXICON)
WINDEX = {w: i for i, w in enumerate(LEXICON)}


def word_labels(recs):
    Y = np.zeros((len(recs), N_WORDS), dtype=np.float32)
    for i, r in enumerate(recs):
        for c in r["blueprint"]["concepts"]:
            w = str(c.get("root_word", "")).lower()
            j = WINDEX.get(w)
            if j is None and w.endswith("s"):
                j = WINDEX.get(w[:-1])
            if j is not None:
                Y[i, j] = 1.0
    return Y


def eval_metrics(pred, Y):
    Y = Y.astype(int)
    tp = (pred & Y).sum(0); fp = (pred & (1 - Y)).sum(0); fn = ((1 - pred) & Y).sum(0)
    per = []
    for j in range(N_WORDS):
        if Y[:, j].sum() > 0:
            p = tp[j] / max(1, tp[j] + fp[j]); rc = tp[j] / max(1, tp[j] + fn[j])
            per.append(2 * p * rc / max(1e-9, p + rc))
    TP, FP, FN = int(tp.sum()), int(fp.sum()), int(fn.sum())
    mp = TP / max(1, TP + FP); mr = TP / max(1, TP + FN)
    mf1 = 2 * mp * mr / max(1e-9, mp + mr)
    return {"micro_f1": round(mf1, 3), "precision": round(mp, 3), "recall": round(mr, 3),
            "macro_f1": round(float(np.mean(per)) if per else 0.0, 3),
            "exact_word_set_acc": round(float((pred == Y).all(axis=1).mean()), 3)}


@torch.no_grad()
def evaluate(model, head, X, Y, dev, batch=32):
    model.eval(); head.eval()
    preds = []
    for i in range(0, len(X), batch):
        xb = X[i:i + batch].to(dev).float()
        logits = head(ve.image_features(model, xb))
        preds.append((logits > 0).int().cpu().numpy())
    return eval_metrics(np.concatenate(preds, 0), Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--unfreeze-blocks", type=int, default=8)
    ap.add_argument("--lr-encoder", type=float, default=1e-5)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--max-images", type=int, default=800)
    ap.add_argument("--device", choices=["auto", "dml", "cpu"], default="auto")
    ap.add_argument("--resume", action="store_true",
                    help="continue from models/vision_encoder_words.pt (for more epochs)")
    args = ap.parse_args()

    dev = du.get_device(args.device)
    print("device:", du.device_label(dev), flush=True)
    recs = load_synth(args.max_images)
    Y = word_labels(recs)
    rng = random.Random(7)
    idx = list(range(len(recs)))
    rng.shuffle(idx)
    n_val = max(16, int(len(recs) * 0.2))
    val_idx = np.array(idx[:n_val]); tr_idx = np.array(idx[n_val:])

    processor = ve.load_processor()
    X = preprocess(processor, recs)
    Xtr, Ytr = X[tr_idx], torch.tensor(Y[tr_idx])
    Xva, Yva = X[val_idx], Y[val_idx]
    print(f"train {len(tr_idx)} / val {len(val_idx)} | lexicon {N_WORDS} words", flush=True)

    torch.manual_seed(0)
    model, head = ve.build_model(args.unfreeze_blocks, head_out=N_WORDS)
    model = model.to(dev); head = head.to(dev)
    if args.resume and os.path.exists(MODEL_OUT):
        ck = torch.load(MODEL_OUT, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        head.load_state_dict(ck["head"])
        print("resumed from", MODEL_OUT, "| previous best:", ck.get("val"), flush=True)
    enc_params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable encoder params: {sum(p.numel() for p in enc_params):,} | blocks {args.unfreeze_blocks}", flush=True)
    opt = torch.optim.AdamW([
        {"params": enc_params, "lr": args.lr_encoder},
        {"params": head.parameters(), "lr": args.lr_head},
    ], weight_decay=1e-2)
    pos = Ytr.sum(0); neg = len(Ytr) - pos
    pw = (neg / pos.clamp(min=1.0)).clamp(1.0, 30.0).to(dev)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)

    history, best = [], None
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); head.train()
        perm = torch.randperm(len(Xtr))
        tot = 0.0; nb = 0
        for i in range(0, len(Xtr), args.batch_size):
            sel = perm[i:i + args.batch_size]
            xb = Xtr[sel].to(dev).float()
            yb = Ytr[sel].to(dev)
            logits = head(ve.image_features(model, xb))
            loss = lossf(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()); nb += 1
        ev = evaluate(model, head, Xva, Yva, dev)
        print(f"epoch {ep:2d}/{args.epochs} loss={tot/max(1,nb):.4f} microF1={ev['micro_f1']:.3f} "
              f"P={ev['precision']:.3f} R={ev['recall']:.3f} macro={ev['macro_f1']:.3f} "
              f"exact={ev['exact_word_set_acc']:.3f} ({time.time()-t0:.0f}s)", flush=True)
        history.append({"epoch": ep, "train_loss": round(tot / max(1, nb), 4), **ev})
        if best is None or ev["micro_f1"] > best["micro_f1"]:
            best = ev
            torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "head": {k: v.detach().cpu() for k, v in head.state_dict().items()},
                        "unfreeze_blocks": args.unfreeze_blocks, "val": ev}, MODEL_OUT)

    out = {"task": "49-word multi-label lexicon", "encoder": ve.MODEL_NAME,
           "device": du.device_label(dev), "epochs": args.epochs,
           "unfreeze_blocks": args.unfreeze_blocks, "history": history, "best": best}
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("best:", best)
    print("report ->", REPORT, "| model ->", MODEL_OUT)


if __name__ == "__main__":
    main()

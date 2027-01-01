"""Phase 4: synthetic-lexicon probe — can a vision encoder read the word glyphs?

The renderer now draws a 4-slot ternary word glyph (dot / radial tick /
crescent) in the inner lane of every concept arc (see word_glyphs.py). This
script tests whether a probe on the fine-tuned CLIP image embedding can recover
the concept words of a logogram:

    embedding (512) -> 49-word multi-label linear probe (is word w a root word?)

Same seed-7 640/160 split over the first 800 synthetic images as the other
probes. Metrics: micro/macro F1, exact word-set accuracy (every concept word
correct), plus the no-glyph reference (before the lexicon the only word signal
was a hash-width -> effectively chance).

Usage:  python word_probe.py [--epochs 600]
"""
import os
import sys
import json
import random
import argparse

import numpy as np
import torch
from torch import nn
from PIL import Image
from transformers import CLIPProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import device_utils as du
from finetune_vision import build_model, preprocess, MODEL_OUT as ENC_OUT
from word_glyphs import LEXICON

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(BASE_DIR, "Dataset", "pairs.jsonl")
CACHE = os.path.join(BASE_DIR, "vision_embed_cache_800_finetuned.npz")
REPORT = os.path.join(BASE_DIR, "word_probe_report.json")
N_WORDS = len(LEXICON)
_windex = {w: i for i, w in enumerate(LEXICON)}


def load_synth(max_images=800):
    recs = [json.loads(l) for l in open(DATASET, encoding="utf-8")]
    return [r for r in recs if r["source"] == "synthetic"][:max_images]


def embed(synth, dev):
    if os.path.exists(CACHE):
        return np.load(CACHE)["E_syn"]
    import vision_encoder as ve
    proc = ve.load_processor()
    X = preprocess(proc, synth)
    model, _ = build_model(12)
    ck = torch.load(ENC_OUT, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"])
    model = model.to(dev).eval()
    feats = []
    with torch.no_grad():
        for i in range(0, len(X), 32):
            pv = X[i:i + 32].to(dev).float()
            f = ve.image_features(model, pv)
            f = f / f.norm(dim=-1, keepdim=True)
            feats.append(f.cpu().numpy())
    E = np.concatenate(feats, 0).astype(np.float32)
    np.savez(CACHE, E_syn=E)
    return E


def word_labels(synth):
    Y = np.zeros((len(synth), N_WORDS), dtype=np.float32)
    for i, r in enumerate(synth):
        for c in r["blueprint"]["concepts"]:
            w = str(c.get("root_word", "")).lower()
            j = _windex.get(w)
            if j is None and w.endswith("s"):
                j = _windex.get(w[:-1])
            if j is not None:
                Y[i, j] = 1.0
    return Y


def train_probe(Etr, Ytr, Eva, Yva, epochs=600, lr=0.02, wd=0.01, seed=0):
    torch.manual_seed(seed)
    Xtr = torch.tensor(Etr, dtype=torch.float32)
    Ttr = torch.tensor(Ytr, dtype=torch.float32)
    Xva = torch.tensor(Eva, dtype=torch.float32)
    pos = Ttr.sum(0)
    neg = len(Ttr) - pos
    pw = (neg / pos.clamp(min=1.0)).clamp(1.0, 30.0)
    head = nn.Linear(Etr.shape[1], N_WORDS)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    head.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = lossf(head(Xtr), Ttr)
        loss.backward()
        opt.step()
    head.eval()
    with torch.no_grad():
        pred = (head(Xva) > 0).int().numpy()
    Yv = Yva.astype(int)
    tp = (pred & Yv).sum(0)
    fp = (pred & (1 - Yv)).sum(0)
    fn = ((1 - pred) & Yv).sum(0)
    per = []
    for j in range(N_WORDS):
        if Yv[:, j].sum() > 0:
            p = tp[j] / max(1, tp[j] + fp[j]); rc = tp[j] / max(1, tp[j] + fn[j])
            per.append(2 * p * rc / max(1e-9, p + rc))
    TP, FP, FN = int(tp.sum()), int(fp.sum()), int(fn.sum())
    mp = TP / max(1, TP + FP); mr = TP / max(1, TP + FN)
    mf1 = 2 * mp * mr / max(1e-9, mp + mr)
    exact_sets = int((pred == Yv).all(axis=1).sum())
    return {
        "micro": {"precision": round(mp, 3), "recall": round(mr, 3), "f1": round(mf1, 3)},
        "macro_f1_supported_words": round(float(np.mean(per)) if per else 0.0, 3),
        "exact_word_set_accuracy": round(exact_sets / max(1, len(Yv)), 3),
        "n_val": int(len(Yv)), "n_words_with_support": int((Yv.sum(0) > 0).sum()),
    }, float(loss.detach())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=600)
    args = ap.parse_args()
    dev = du.get_device("auto")
    print("device:", du.device_label(dev), flush=True)
    synth = load_synth(800)
    E = embed(synth, dev)
    Y = word_labels(synth)
    rng = random.Random(7)
    idx = list(range(len(synth)))
    rng.shuffle(idx)
    n_val = max(16, int(len(synth) * 0.2))
    val_idx = np.array(idx[:n_val]); tr_idx = np.array(idx[n_val:])
    res, loss = train_probe(E[tr_idx], Y[tr_idx], E[val_idx], Y[val_idx], epochs=args.epochs)
    avg_words = float(Y[val_idx].sum(axis=1).mean())
    print(f"word probe: {json.dumps(res)}  (avg words/image: {avg_words:.2f}, final loss {loss:.4f})")
    out = {"encoder": "fine-tuned CLIP ViT-B/32 vision tower",
           "dataset": "1000 synthetic images with word-glyph lexicon (word_glyphs.py)",
           "lexicon_size": N_WORDS, "avg_words_per_image": round(avg_words, 2),
           "result": res, "train_loss_final": round(loss, 4),
           "reference_before_lexicon": "words were only a hash-width; decoders reached 0% exact blueprint; "
                                       "multi-label word F1 was not meaningful (no visible code)"}
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("report ->", REPORT)


if __name__ == "__main__":
    main()
